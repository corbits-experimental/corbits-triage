//! Bounded `git` subprocess wrappers and path-safe source excerpt readers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read as _};
use std::path::{Component, Path};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;

use crate::diff::{DiffFile, FileStatus, ParsedDiff, parse_unified_diff};
use crate::domain::CodeAnchor;

/// Default upper bound on captured `git` stdout or source file reads (8 MiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 64 * 1024;

/// Error returned by bounded `git` invocations and path-safe file reads.
#[derive(Debug, thiserror::Error)]
pub enum GitError {
    #[error("invalid git ref '{value}': {reason}")]
    InvalidRef { value: String, reason: &'static str },
    #[error("rejected unsafe path '{path}': {reason}")]
    PathTraversal { path: String, reason: &'static str },
    #[error("invalid line range {start_line}..={end_line} (must be 1-based with start <= end)")]
    InvalidLineRange { start_line: u32, end_line: u32 },
    #[error("output exceeded safety limit of {limit} bytes")]
    OutputLimitExceeded { limit: usize },
    #[error("git command '{command}' failed (exit {exit_code:?}): {stderr}")]
    CommandFailed {
        command: String,
        exit_code: Option<i32>,
        stderr: String,
    },
    #[error("git output or file content is not valid UTF-8")]
    InvalidUtf8,
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: io::Error,
    },
}

impl GitError {
    fn invalid_ref(value: &str, reason: &'static str) -> Self {
        Self::InvalidRef {
            value: value.to_owned(),
            reason,
        }
    }

    fn path_traversal(path: &str, reason: &'static str) -> Self {
        Self::PathTraversal {
            path: path.to_owned(),
            reason,
        }
    }

    fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn kill_now(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
        }
    }

    fn wait(&mut self) -> io::Result<ExitStatus> {
        let Some(child) = self.0.as_mut() else {
            return Err(io::Error::other("child process already reaped"));
        };
        let status = child.wait()?;
        self.0 = None;
        Ok(status)
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[derive(Clone, Copy)]
struct GitRunOptions {
    max_bytes: usize,
    allow_exit_one: bool,
    truncate_on_limit: bool,
    lossy_utf8: bool,
}

impl GitRunOptions {
    const fn strict(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            allow_exit_one: false,
            truncate_on_limit: false,
            lossy_utf8: false,
        }
    }
}

fn validate_git_ref(rev: &str) -> Result<(), GitError> {
    let reason = if rev.is_empty() {
        Some("ref must not be empty")
    } else if rev.starts_with('-') {
        Some("ref must not start with '-'")
    } else if rev.starts_with('.') || rev.ends_with('.') {
        Some("ref must not start or end with '.'")
    } else if rev.contains(':') {
        Some("ref must not contain ':'")
    } else if rev.contains("..") {
        Some("single ref must not contain '..'")
    } else if rev.chars().any(|c| c.is_control() || c.is_whitespace()) {
        Some("ref must not contain whitespace or control characters")
    } else {
        None
    };
    reason.map_or(Ok(()), |r| Err(GitError::invalid_ref(rev, r)))
}

fn validate_relative_path(path: &str) -> Result<(), GitError> {
    if path.is_empty() {
        return Err(GitError::path_traversal(path, "path must not be empty"));
    }
    if path.contains('\0') {
        return Err(GitError::path_traversal(
            path,
            "path must not contain NUL bytes",
        ));
    }
    if path.starts_with('/') || path.starts_with('\\') || Path::new(path).is_absolute() {
        return Err(GitError::path_traversal(
            path,
            "absolute paths are forbidden",
        ));
    }
    if path.split(['/', '\\']).any(|s| s == ".") {
        return Err(GitError::path_traversal(
            path,
            "current directory component ('.') is forbidden",
        ));
    }
    for component in Path::new(path).components() {
        match component {
            Component::ParentDir => {
                return Err(GitError::path_traversal(
                    path,
                    "parent directory traversal ('..') is forbidden",
                ));
            }
            Component::CurDir => {
                return Err(GitError::path_traversal(
                    path,
                    "current directory component ('.') is forbidden",
                ));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(GitError::path_traversal(
                    path,
                    "root or drive prefix is forbidden",
                ));
            }
            Component::Normal(_) => {}
        }
    }
    Ok(())
}

fn read_bounded<R: io::Read>(reader: R, limit: usize) -> io::Result<(Vec<u8>, bool)> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut buf = Vec::new();
    reader.take(cap).read_to_end(&mut buf)?;
    let exceeded = buf.len() > limit;
    Ok((buf, exceeded))
}

fn read_capped_and_drain<R: io::Read>(mut reader: R, limit: usize) -> io::Result<Vec<u8>> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX);
    let mut buf = Vec::new();
    reader.by_ref().take(cap).read_to_end(&mut buf)?;
    let _ = io::copy(&mut reader, &mut io::sink());
    Ok(buf)
}

fn run_git_bounded(
    repo_root: &Path,
    args: &[&str],
    opts: GitRunOptions,
) -> Result<String, GitError> {
    let spawned = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| GitError::io(format!("failed to spawn git {args:?}"), err))?;
    let mut child = ChildGuard(Some(spawned));

    let stdout_pipe = child
        .0
        .as_mut()
        .and_then(|c| c.stdout.take())
        .ok_or_else(|| GitError::io("missing git stdout pipe", io::Error::other("no stdout")))?;
    let stderr_pipe = child
        .0
        .as_mut()
        .and_then(|c| c.stderr.take())
        .ok_or_else(|| GitError::io("missing git stderr pipe", io::Error::other("no stderr")))?;

    let (stdout_res, stderr_bytes) = thread::scope(|scope| {
        let stderr_handle = scope.spawn(move || {
            read_capped_and_drain(stderr_pipe, MAX_STDERR_BYTES).unwrap_or_default()
        });
        let stdout_res = read_bounded(stdout_pipe, opts.max_bytes);
        if matches!(&stdout_res, Ok((_, true)) | Err(_)) {
            child.kill_now();
        }
        (stdout_res, stderr_handle.join().unwrap_or_default())
    });

    let (mut stdout_bytes, exceeded) =
        stdout_res.map_err(|err| GitError::io("failed reading git stdout", err))?;
    if exceeded {
        if !opts.truncate_on_limit {
            return Err(GitError::OutputLimitExceeded {
                limit: opts.max_bytes,
            });
        }
        stdout_bytes.truncate(opts.max_bytes);
        if let Some(pos) = stdout_bytes.iter().rposition(|&b| b == b'\n' || b == b'\0') {
            stdout_bytes.truncate(pos);
        }
        return Ok(String::from_utf8_lossy(&stdout_bytes).into_owned());
    }

    let status = child
        .wait()
        .map_err(|err| GitError::io("failed waiting for git process", err))?;
    if !status.success() {
        if opts.allow_exit_one && status.code() == Some(1) {
            return Ok(String::new());
        }
        return Err(GitError::CommandFailed {
            command: args.join(" "),
            exit_code: status.code(),
            stderr: String::from_utf8_lossy(&stderr_bytes).trim().to_owned(),
        });
    }
    if opts.lossy_utf8 {
        Ok(String::from_utf8_lossy(&stdout_bytes).into_owned())
    } else {
        String::from_utf8(stdout_bytes).map_err(|_| GitError::InvalidUtf8)
    }
}

/// Runs `git diff --unified=3 <base_ref> <head_ref> --` with the default output cap.
///
/// # Errors
///
/// Returns [`GitError`] on invalid refs, git command failure, limit overflow, or non-UTF-8 output.
pub fn git_diff(repo_root: &Path, base_ref: &str, head_ref: &str) -> Result<String, GitError> {
    git_diff_bounded(repo_root, base_ref, head_ref, DEFAULT_MAX_OUTPUT_BYTES)
}

/// Runs `git diff --unified=3 <base_ref> <head_ref> --` capped at `max_bytes`.
///
/// # Errors
///
/// Returns [`GitError`] on invalid refs, git command failure, limit overflow, or non-UTF-8 output.
pub fn git_diff_bounded(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    max_bytes: usize,
) -> Result<String, GitError> {
    git_diff_bounded_with_context(repo_root, base_ref, head_ref, 3, max_bytes)
}

/// Runs `git diff --unified=<context_lines> <base_ref> <head_ref> --` capped at `max_bytes`.
///
/// # Errors
///
/// Returns [`GitError`] on invalid refs, git command failure, limit overflow, or non-UTF-8 output.
pub fn git_diff_bounded_with_context(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    context_lines: u32,
    max_bytes: usize,
) -> Result<String, GitError> {
    git_diff_bounded_paths_with_context(
        repo_root,
        base_ref,
        head_ref,
        &[],
        context_lines,
        max_bytes,
    )
}

/// Runs `git diff --unified=3 <base_ref> <head_ref> -- <pathspecs...>` capped at `max_bytes`.
///
/// # Errors
///
/// Returns [`GitError`] on invalid refs, git command failure, limit overflow, or non-UTF-8 output.
pub fn git_diff_bounded_paths(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    pathspecs: &[&str],
    max_bytes: usize,
) -> Result<String, GitError> {
    git_diff_bounded_paths_with_context(repo_root, base_ref, head_ref, pathspecs, 3, max_bytes)
}

fn git_diff_bounded_paths_with_context(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    pathspecs: &[&str],
    context_lines: u32,
    max_bytes: usize,
) -> Result<String, GitError> {
    validate_git_ref(base_ref)?;
    validate_git_ref(head_ref)?;
    let unified_arg = format!("--unified={context_lines}");
    let mut args = vec![
        "-c",
        "core.quotePath=false",
        "-c",
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        unified_arg.as_str(),
        base_ref,
        head_ref,
        "--",
    ];
    args.extend_from_slice(pathspecs);
    run_git_bounded(
        repo_root,
        &args,
        GitRunOptions {
            max_bytes,
            allow_exit_one: false,
            truncate_on_limit: false,
            lossy_utf8: true,
        },
    )
}

fn run_git_numstat_z(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    max_bytes: usize,
) -> Result<String, GitError> {
    run_git_bounded(
        repo_root,
        &[
            "-c",
            "core.quotePath=false",
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--numstat",
            "-z",
            base_ref,
            head_ref,
            "--",
        ],
        GitRunOptions {
            max_bytes,
            allow_exit_one: false,
            truncate_on_limit: true,
            lossy_utf8: true,
        },
    )
}

/// Builds a hunk-less [`ParsedDiff`] from `git diff --name-status -z` and
/// `git diff --numstat -z` so oversized diffs degrade gracefully without losing
/// file status, rename paths, or line-count stats.
///
/// # Errors
///
/// Returns [`GitError`] on invalid refs or git command failure.
pub fn git_diff_summary_parsed(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    max_bytes: usize,
) -> Result<ParsedDiff, GitError> {
    validate_git_ref(base_ref)?;
    validate_git_ref(head_ref)?;
    let opts = GitRunOptions {
        max_bytes,
        allow_exit_one: false,
        truncate_on_limit: true,
        lossy_utf8: true,
    };
    let name_status_raw = run_git_bounded(
        repo_root,
        &[
            "-c",
            "core.quotePath=false",
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--name-status",
            "-z",
            base_ref,
            head_ref,
            "--",
        ],
        opts,
    )?;
    let numstat_raw = run_git_numstat_z(repo_root, base_ref, head_ref, max_bytes)?;
    Ok(parse_summary_diff_z(&name_status_raw, &numstat_raw))
}

/// Returns per-file churn (`additions + deletions`) across `base_ref`..`head_ref`
/// via `git diff --numstat -z`, keyed by the head/display path.
///
/// # Errors
///
/// Returns [`GitError`] on invalid refs or git command failure.
pub fn git_diff_numstat_churn(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    max_bytes: usize,
) -> Result<BTreeMap<String, u64>, GitError> {
    validate_git_ref(base_ref)?;
    validate_git_ref(head_ref)?;
    let raw = run_git_numstat_z(repo_root, base_ref, head_ref, max_bytes)?;
    Ok(parse_numstat_z(&raw)
        .into_iter()
        .map(|(path, (adds, dels))| (path, u64::from(adds).saturating_add(u64::from(dels))))
        .collect())
}

fn parse_numstat_z(raw: &str) -> BTreeMap<String, (u32, u32)> {
    let mut stats = BTreeMap::new();
    let mut tokens = raw.split('\0');
    while let Some(header) = tokens.next() {
        if header.is_empty() {
            continue;
        }
        let Some((add_raw, rest)) = header.split_once('\t') else {
            continue;
        };
        let Some((del_raw, path_rest)) = rest.split_once('\t') else {
            continue;
        };
        let additions = add_raw.parse::<u32>().unwrap_or(0);
        let deletions = del_raw.parse::<u32>().unwrap_or(0);
        let path = if path_rest.is_empty() {
            let Some(_old_path) = tokens.next() else {
                break;
            };
            let Some(new_path) = tokens.next() else {
                break;
            };
            new_path
        } else {
            path_rest
        };
        if !path.is_empty() {
            stats.insert(path.to_owned(), (additions, deletions));
        }
    }
    stats
}

fn parse_summary_diff_z(name_status_raw: &str, numstat_raw: &str) -> ParsedDiff {
    let line_counts = parse_numstat_z(numstat_raw);
    let mut files = Vec::new();
    let mut tokens = name_status_raw.split('\0');
    while let Some(code) = tokens.next() {
        if code.is_empty() {
            continue;
        }
        let first = code.as_bytes().first().copied().unwrap_or(b'M');
        let (status, old_path, new_path) = if matches!(first, b'R' | b'C') {
            let Some(old) = tokens.next() else {
                break;
            };
            let Some(new) = tokens.next() else {
                break;
            };
            let file_status = if first == b'R' {
                FileStatus::Renamed
            } else {
                FileStatus::Added
            };
            (file_status, Some(old.to_owned()), Some(new.to_owned()))
        } else {
            let Some(path) = tokens.next() else {
                break;
            };
            match first {
                b'A' => (FileStatus::Added, None, Some(path.to_owned())),
                b'D' => (FileStatus::Deleted, Some(path.to_owned()), None),
                _ => (
                    FileStatus::Modified,
                    Some(path.to_owned()),
                    Some(path.to_owned()),
                ),
            }
        };
        let lookup_key = new_path.as_deref().or(old_path.as_deref()).unwrap_or("");
        let (additions, deletions) = line_counts.get(lookup_key).copied().unwrap_or((0, 0));
        files.push(DiffFile {
            old_path,
            new_path,
            status,
            hunks: Vec::new(),
            additions,
            deletions,
        });
    }
    ParsedDiff { files }
}

/// Runs `git diff --name-only --diff-filter=ACMR <base_ref> <head_ref> --` capped at `max_bytes`.
///
/// # Errors
///
/// Returns [`GitError`] on invalid refs, git command failure, limit overflow, or non-UTF-8 output.
pub fn git_diff_name_only(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
    max_bytes: usize,
) -> Result<Vec<String>, GitError> {
    validate_git_ref(base_ref)?;
    validate_git_ref(head_ref)?;
    let out = run_git_bounded(
        repo_root,
        &[
            "-c",
            "core.quotePath=false",
            "diff",
            "--name-only",
            "--diff-filter=ACMR",
            base_ref,
            head_ref,
            "--",
        ],
        GitRunOptions::strict(max_bytes),
    )?;
    Ok(out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect())
}

/// Runs bounded `git grep -n -I -F -w [-m <max_matches_per_file>] -e <pattern> <rev> -- <pathspecs...>`.
///
/// # Errors
///
/// Returns [`GitError`] if `rev` is invalid, spawning fails, or `git grep` exits with code > 1.
pub fn git_grep_bounded(
    repo_root: &Path,
    rev: &str,
    pattern: &str,
    max_matches_per_file: Option<usize>,
    pathspecs: &[&str],
    max_bytes: usize,
) -> Result<String, GitError> {
    validate_git_ref(rev)?;
    if max_matches_per_file == Some(0) {
        return Ok(String::new());
    }
    let max_count_str = max_matches_per_file.map(|n| n.to_string());
    let mut args = vec!["-c", "core.quotePath=false", "grep", "-n", "-I", "-F", "-w"];
    if let Some(limit) = max_count_str.as_deref() {
        args.extend_from_slice(&["-m", limit]);
    }
    args.extend_from_slice(&["-e", pattern, rev, "--"]);
    args.extend_from_slice(pathspecs);
    run_git_bounded(
        repo_root,
        &args,
        GitRunOptions {
            max_bytes,
            allow_exit_one: true,
            truncate_on_limit: true,
            lossy_utf8: true,
        },
    )
}

/// Runs bounded `git ls-tree -z <rev> [-- <dir>/]` and returns direct blob (file) paths
/// relative to repository root. Pass an empty `dir` to list repository root files.
///
/// # Errors
///
/// Returns [`GitError`] if `rev` or `dir` is invalid or `git ls-tree` fails.
pub fn git_ls_tree_files(
    repo_root: &Path,
    rev: &str,
    dir: &str,
    max_bytes: usize,
) -> Result<Vec<String>, GitError> {
    validate_git_ref(rev)?;
    let trimmed = dir.trim_end_matches('/');
    let dir_arg = if trimmed.is_empty() {
        None
    } else {
        validate_relative_path(trimmed)?;
        Some(format!("{trimmed}/"))
    };
    let mut args = vec!["-c", "core.quotePath=false", "ls-tree", "-z", rev];
    if let Some(path) = dir_arg.as_deref() {
        args.extend_from_slice(&["--", path]);
    }
    let raw = run_git_bounded(
        repo_root,
        &args,
        GitRunOptions {
            max_bytes,
            allow_exit_one: false,
            truncate_on_limit: true,
            lossy_utf8: true,
        },
    )?;
    let mut files = Vec::new();
    for record in raw.split('\0') {
        let Some((meta, path)) = record.split_once('\t') else {
            continue;
        };
        if meta.split_whitespace().nth(1) == Some("blob") && !path.is_empty() {
            files.push(path.to_owned());
        }
    }
    Ok(files)
}

/// Runs [`git_diff`] and parses the unified diff into a [`ParsedDiff`].
///
/// # Errors
///
/// Returns any [`GitError`] produced by [`git_diff`].
pub fn git_diff_parsed(
    repo_root: &Path,
    base_ref: &str,
    head_ref: &str,
) -> Result<ParsedDiff, GitError> {
    Ok(parse_unified_diff(&git_diff(
        repo_root, base_ref, head_ref,
    )?))
}

/// Runs `git cat-file blob <rev>:<rel_path>` with the default output cap.
///
/// # Errors
///
/// Returns [`GitError`] on invalid ref/path, command failure, limit overflow, or non-UTF-8 output.
pub fn git_show(repo_root: &Path, rev: &str, rel_path: &str) -> Result<String, GitError> {
    git_show_bounded(repo_root, rev, rel_path, DEFAULT_MAX_OUTPUT_BYTES)
}

/// Runs `git cat-file blob <rev>:<rel_path>` capped at `max_bytes`.
///
/// # Errors
///
/// Returns [`GitError`] on invalid ref/path, command failure, limit overflow, or non-UTF-8 output.
pub fn git_show_bounded(
    repo_root: &Path,
    rev: &str,
    rel_path: &str,
    max_bytes: usize,
) -> Result<String, GitError> {
    validate_git_ref(rev)?;
    validate_relative_path(rel_path)?;
    let spec = format!("{rev}:{rel_path}");
    run_git_bounded(
        repo_root,
        &["cat-file", "blob", &spec],
        GitRunOptions::strict(max_bytes),
    )
}

/// Resolves `rev` via `git rev-parse --verify <rev>` and returns the trimmed object ID.
///
/// # Errors
///
/// Returns [`GitError`] if `rev` fails validation or `git rev-parse` fails.
pub fn git_rev_parse(repo_root: &Path, rev: &str) -> Result<String, GitError> {
    validate_git_ref(rev)?;
    let out = run_git_bounded(
        repo_root,
        &["rev-parse", "--verify", "--end-of-options", rev],
        GitRunOptions::strict(4096),
    )?;
    Ok(out.trim().to_owned())
}

/// Resolves the common ancestor of `rev_a` and `rev_b` via `git merge-base`.
///
/// # Errors
///
/// Returns [`GitError`] if either ref fails validation or no merge base exists.
pub fn git_merge_base(repo_root: &Path, rev_a: &str, rev_b: &str) -> Result<String, GitError> {
    validate_git_ref(rev_a)?;
    validate_git_ref(rev_b)?;
    let out = run_git_bounded(
        repo_root,
        &["merge-base", "--end-of-options", rev_a, rev_b],
        GitRunOptions::strict(4096),
    )?;
    Ok(out.trim().to_owned())
}

/// Resolves the merge-base of `base_ref` and `head_ref`, falling back to `base_ref`
/// when no common ancestor exists.
#[must_use]
pub fn git_resolve_diff_base(repo_root: &Path, base_ref: &str, head_ref: &str) -> String {
    git_merge_base(repo_root, base_ref, head_ref)
        .ok()
        .filter(|sha| !sha.is_empty())
        .unwrap_or_else(|| base_ref.to_owned())
}

/// Counts commits reachable from `to_ref` and not from `from_ref`.
///
/// # Errors
///
/// Returns [`GitError`] if either ref fails validation, git fails, or output is not a count.
pub fn git_rev_list_count(
    repo_root: &Path,
    from_ref: &str,
    to_ref: &str,
) -> Result<usize, GitError> {
    validate_git_ref(from_ref)?;
    validate_git_ref(to_ref)?;
    let range = format!("{from_ref}..{to_ref}");
    let out = run_git_bounded(
        repo_root,
        &["rev-list", "--count", "--end-of-options", &range, "--"],
        GitRunOptions::strict(4096),
    )?;
    out.trim()
        .parse::<usize>()
        .map_err(|_| GitError::CommandFailed {
            command: format!("rev-list --count {range}"),
            exit_code: Some(0),
            stderr: format!("invalid commit count '{}'", out.trim()),
        })
}

/// Lists up to `max_count` commits in `from_ref..to_ref` as `(short_sha, subject)` pairs.
///
/// # Errors
///
/// Returns [`GitError`] if either ref fails validation or `git log` fails.
pub fn git_log_oneline(
    repo_root: &Path,
    from_ref: &str,
    to_ref: &str,
    max_count: usize,
) -> Result<Vec<(String, String)>, GitError> {
    validate_git_ref(from_ref)?;
    validate_git_ref(to_ref)?;
    if max_count == 0 {
        return Ok(Vec::new());
    }
    let max_arg = format!("--max-count={max_count}");
    let range = format!("{from_ref}..{to_ref}");
    let out = run_git_bounded(
        repo_root,
        &[
            "log",
            "--format=%h%x09%s",
            &max_arg,
            "--end-of-options",
            &range,
            "--",
        ],
        GitRunOptions::strict(256 * 1024),
    )?;
    Ok(out
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.split_once('\t').map_or_else(
                || (line.trim().to_owned(), String::new()),
                |(sha, subject)| (sha.trim().to_owned(), subject.trim().to_owned()),
            )
        })
        .collect())
}

/// Lists sorted changed file paths across `from_ref..to_ref` capped at `max_bytes`.
///
/// # Errors
///
/// Returns [`GitError`] if either ref fails validation, git fails, or output exceeds `max_bytes`.
pub fn git_diff_range_name_only(
    repo_root: &Path,
    from_ref: &str,
    to_ref: &str,
    max_bytes: usize,
) -> Result<Vec<String>, GitError> {
    validate_git_ref(from_ref)?;
    validate_git_ref(to_ref)?;
    let range = format!("{from_ref}..{to_ref}");
    let out = run_git_bounded(
        repo_root,
        &[
            "-c",
            "core.quotePath=false",
            "diff",
            "--name-only",
            "--end-of-options",
            &range,
            "--",
        ],
        GitRunOptions::strict(max_bytes),
    )?;
    Ok(out
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect())
}

/// Detects the repository's default branch locally without network calls.
///
/// Returns `(display_name, resolvable_ref)`, checking `refs/remotes/origin/HEAD`'s
/// target ref (such as `origin/main`) before local `short` so a stale local branch
/// does not mask remote history, then falling back to local `main` and `master`.
#[must_use]
pub fn git_detect_default_branch(repo_root: &Path) -> Option<(String, String)> {
    if let Ok(sym) = run_git_bounded(
        repo_root,
        &["symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
        GitRunOptions::strict(4096),
    ) {
        let sym = sym.trim();
        let short = sym.strip_prefix("origin/").unwrap_or(sym);
        if !short.is_empty() {
            if git_rev_parse(repo_root, sym).is_ok() {
                return Some((short.to_owned(), sym.to_owned()));
            }
            if sym != short && git_rev_parse(repo_root, short).is_ok() {
                return Some((short.to_owned(), short.to_owned()));
            }
        }
    }
    for candidate in ["main", "master"] {
        if git_rev_parse(repo_root, candidate).is_ok() {
            return Some((candidate.to_owned(), candidate.to_owned()));
        }
    }
    None
}

/// One version of a file on a first-parent history: the commit, its subject and body, and the
/// file's blob id after that commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileVersion {
    pub sha: String,
    pub subject: String,
    pub body: String,
    pub blob: String,
}

/// Lists the versions of `rel_path` on the first-parent history of `rev`, newest first, at most
/// `max_count`. The first entry is the version `rev` holds.
///
/// # Errors
///
/// Returns [`GitError`] if `rev` or `rel_path` fails validation or git fails.
pub fn git_file_versions(
    repo_root: &Path,
    rev: &str,
    rel_path: &str,
    max_count: usize,
) -> Result<Vec<FileVersion>, GitError> {
    validate_git_ref(rev)?;
    validate_relative_path(rel_path)?;
    if max_count == 0 {
        return Ok(Vec::new());
    }
    let max_arg = format!("--max-count={max_count}");
    let out = run_git_bounded(
        repo_root,
        &[
            "log",
            "--first-parent",
            "--raw",
            "--no-abbrev",
            "--no-renames",
            "--format=%x1e%H%x1f%s%x1f%b%x1f",
            &max_arg,
            "--end-of-options",
            rev,
            "--",
            rel_path,
        ],
        GitRunOptions {
            lossy_utf8: true,
            truncate_on_limit: true,
            ..GitRunOptions::strict(512 * 1024)
        },
    )?;
    Ok(out
        .split('\u{1e}')
        .filter_map(|record| {
            let mut fields = record.splitn(4, '\u{1f}');
            let sha = fields.next()?.trim().to_owned();
            let subject = fields.next()?.trim().to_owned();
            let body = fields.next()?.trim().to_owned();
            // `:<old mode> <new mode> <old blob> <new blob> <status>\t<path>`
            let blob = fields
                .next()?
                .lines()
                .find(|l| l.starts_with(':'))?
                .split_whitespace()
                .nth(3)?
                .to_owned();
            (!sha.is_empty()).then_some(FileVersion {
                sha,
                subject,
                body,
                blob,
            })
        })
        .collect())
}

/// Resolves the blob id of `rel_path` at `rev`.
///
/// # Errors
///
/// Returns [`GitError`] if `rev` or `rel_path` fails validation, or the path is not in `rev`.
pub fn git_blob_id(repo_root: &Path, rev: &str, rel_path: &str) -> Result<String, GitError> {
    validate_git_ref(rev)?;
    validate_relative_path(rel_path)?;
    let spec = format!("{rev}:{rel_path}");
    let out = run_git_bounded(
        repo_root,
        &["rev-parse", "--verify", "--end-of-options", &spec],
        GitRunOptions::strict(4096),
    )?;
    Ok(out.trim().to_owned())
}

/// Resolves `rev` to its canonical full branch ref (`refs/heads/...` or `refs/remotes/...`)
/// if and only if `rev` names an actual local or remote-tracking branch.
///
/// Returns `None` for raw commit SHAs, relative revisions (`HEAD~1`, `main^`), tags, or `HEAD`.
#[must_use]
pub fn git_resolve_branch_ref(repo_root: &Path, rev: &str) -> Option<String> {
    if validate_git_ref(rev).is_err() || rev == "HEAD" || rev.contains(['~', '^', '@']) {
        return None;
    }
    let candidates: Vec<String> =
        if rev.starts_with("refs/heads/") || rev.starts_with("refs/remotes/") {
            vec![rev.to_owned()]
        } else {
            vec![format!("refs/heads/{rev}"), format!("refs/remotes/{rev}")]
        };
    candidates.into_iter().find(|full_ref| {
        run_git_bounded(
            repo_root,
            &["show-ref", "--verify", "--quiet", full_ref],
            GitRunOptions::strict(1024),
        )
        .is_ok()
    })
}

/// Formats a 1-based line-numbered excerpt covering `anchor.start_line - radius` through
/// `anchor.end_line + radius` from `content`.
///
/// # Errors
///
/// Returns [`GitError::InvalidLineRange`] if `anchor.start_line == 0` or
/// `anchor.end_line < anchor.start_line`.
pub fn extract_line_window(
    content: &str,
    anchor: &CodeAnchor,
    radius: u32,
) -> Result<String, GitError> {
    if anchor.start_line == 0 || anchor.end_line < anchor.start_line {
        return Err(GitError::InvalidLineRange {
            start_line: anchor.start_line,
            end_line: anchor.end_line,
        });
    }
    let win_start = anchor.start_line.saturating_sub(radius).max(1);
    let win_end = anchor.end_line.saturating_add(radius);
    let excerpt: Vec<String> = content
        .lines()
        .enumerate()
        .map(|(idx, line)| {
            (
                u32::try_from(idx).unwrap_or(u32::MAX).saturating_add(1),
                line,
            )
        })
        .take_while(|(line_no, _)| *line_no <= win_end)
        .filter(|(line_no, _)| *line_no >= win_start)
        .map(|(line_no, line)| format!("{line_no}: {line}"))
        .collect();
    Ok(excerpt.join("\n"))
}

/// Reports whether tracked files in `repo_root` differ from `HEAD`. Untracked files are ignored.
///
/// # Errors
///
/// Returns [`GitError`] if `git status` fails or its output exceeds the default cap.
pub fn git_has_tracked_changes(repo_root: &Path) -> Result<bool, GitError> {
    let out = run_git_bounded(
        repo_root,
        &[
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=no",
        ],
        GitRunOptions::strict(DEFAULT_MAX_OUTPUT_BYTES),
    )?;
    Ok(!out.is_empty())
}

/// Reads a 1-based line-numbered excerpt covering `anchor.start_line - radius` through
/// `anchor.end_line + radius` from `repo_root`.
///
/// # Errors
///
/// Returns [`GitError`] on path traversal, invalid line range, size limit overflow, or I/O failure.
pub fn read_line_window(
    repo_root: &Path,
    anchor: &CodeAnchor,
    radius: u32,
) -> Result<String, GitError> {
    read_line_window_bounded(repo_root, anchor, radius, DEFAULT_MAX_OUTPUT_BYTES)
}

/// Bounded variant of [`read_line_window`] capping file reads at `max_file_bytes`.
///
/// # Errors
///
/// Returns the same [`GitError`] variants as [`read_line_window`].
pub fn read_line_window_bounded(
    repo_root: &Path,
    anchor: &CodeAnchor,
    radius: u32,
    max_file_bytes: usize,
) -> Result<String, GitError> {
    validate_relative_path(&anchor.path)?;
    if anchor.start_line == 0 || anchor.end_line < anchor.start_line {
        return Err(GitError::InvalidLineRange {
            start_line: anchor.start_line,
            end_line: anchor.end_line,
        });
    }

    let canonical_root = fs::canonicalize(repo_root).map_err(|err| {
        GitError::io(
            format!("failed to canonicalize repo_root '{}'", repo_root.display()),
            err,
        )
    })?;
    let canonical_target = fs::canonicalize(canonical_root.join(&anchor.path))
        .map_err(|err| GitError::io(format!("failed to resolve '{}'", anchor.path), err))?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err(GitError::path_traversal(
            &anchor.path,
            "resolved path escapes repo_root",
        ));
    }

    let pre_meta = fs::symlink_metadata(&canonical_target)
        .map_err(|err| GitError::io(format!("failed to stat '{}'", anchor.path), err))?;
    #[expect(
        clippy::filetype_is_file,
        reason = "only regular files may be read; symlinks and devices are rejected"
    )]
    if !pre_meta.file_type().is_file() {
        return Err(GitError::path_traversal(
            &anchor.path,
            "target is not a regular file",
        ));
    }

    let file = File::open(&canonical_target)
        .map_err(|err| GitError::io(format!("failed to open '{}'", anchor.path), err))?;
    let meta = file
        .metadata()
        .map_err(|err| GitError::io(format!("failed to stat '{}'", anchor.path), err))?;
    if !meta.is_file() {
        return Err(GitError::path_traversal(
            &anchor.path,
            "target is not a regular file",
        ));
    }

    let (bytes, exceeded) = read_bounded(file, max_file_bytes)
        .map_err(|err| GitError::io(format!("failed reading '{}'", anchor.path), err))?;
    if exceeded {
        return Err(GitError::OutputLimitExceeded {
            limit: max_file_bytes,
        });
    }

    let content = String::from_utf8(bytes).map_err(|_| GitError::InvalidUtf8)?;
    extract_line_window(&content, anchor, radius)
}
