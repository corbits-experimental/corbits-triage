//! Git reads that the decision sections need and `triage_git::git` does not have yet: commits
//! with their author, day and changed files, and the file list of a revision.
//!
//! Their home is beside the other bounded wrappers in `triage_git::git`. They are here because
//! the change that added them was kept inside this crate.

use std::path::Path;
use std::process::{Command, Stdio};

use crate::history::parse_pr_commit;

const RECORD: char = '\u{1e}';
const FIELD: char = '\u{1f}';
const LOG_FORMAT: &str = "--format=%x1e%h%x1f%aN%x1f%aE%x1f%as%x1f%s%x1f%b%x1f";

/// One file of a commit, with the lines the commit added and removed in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileLines {
    pub(crate) path: String,
    pub(crate) lines: u64,
}

/// One commit. A merge commit carries the title of its pull request and all files it brought in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Commit {
    pub(crate) sha: String,
    pub(crate) author: String,
    /// The author's address in lower case: one person under two names is one author.
    pub(crate) author_id: String,
    /// The author date as `YYYY-MM-DD`.
    pub(crate) day: String,
    pub(crate) title: String,
    pub(crate) files: Vec<FileLines>,
}

fn git(repo_root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["-c", "core.quotePath=false"])
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn parse_numstat(stats: &str) -> Vec<FileLines> {
    stats
        .lines()
        .filter_map(|line| {
            let mut parts = line.splitn(3, '\t');
            let added = parts.next()?.parse::<u64>().unwrap_or(0);
            let deleted = parts.next()?.parse::<u64>().unwrap_or(0);
            let path = parts.next().filter(|p| !p.is_empty())?;
            Some(FileLines {
                path: path.to_owned(),
                lines: added.saturating_add(deleted),
            })
        })
        .collect()
}

/// Reads the commits from `git log` output in [`LOG_FORMAT`] with `--numstat`.
pub(crate) fn parse_log(raw: &str) -> Vec<Commit> {
    raw.split(RECORD)
        .filter_map(|record| {
            let mut fields = record.splitn(7, FIELD);
            let sha = fields.next()?.trim();
            let author = fields.next()?.trim();
            let email = fields.next()?.trim();
            let day = fields.next()?.trim();
            let subject = fields.next()?.trim();
            let body = fields.next()?;
            let stats = fields.next()?;
            Some(Commit {
                sha: sha.to_owned(),
                author: author.to_owned(),
                author_id: email.to_ascii_lowercase(),
                day: day.to_owned(),
                title: parse_pr_commit(subject, body).1,
                files: parse_numstat(stats),
            })
        })
        .collect()
}

/// Runs `git log` with files and line counts. A commit without a parent is left out: the first
/// commit of a repository, or the last one of a shallow clone, lists every file as new.
fn log(
    repo_root: &Path,
    flags: &[&str],
    max: usize,
    revs: &str,
    paths: &[&str],
) -> Option<Vec<Commit>> {
    let max_arg = format!("--max-count={max}");
    let mut args = vec![
        "log",
        LOG_FORMAT,
        "--numstat",
        "--no-renames",
        "--min-parents=1",
        &max_arg,
    ];
    args.extend_from_slice(flags);
    args.extend_from_slice(&["--end-of-options", revs, "--"]);
    args.extend_from_slice(paths);
    git(repo_root, &args).map(|raw| parse_log(&raw))
}

/// The last `max` changes merged on `rev`: its first-parent commits, newest first. `None` when
/// git fails.
pub(crate) fn merged_changes(repo_root: &Path, rev: &str, max: usize) -> Option<Vec<Commit>> {
    log(repo_root, &["--first-parent", "-m"], max, rev, &[])
}

/// The last `max` commits on `rev` that changed one of `paths`, newest first, each with every
/// file it changed. Merge commits are left out: they repeat the commits they bring in.
pub(crate) fn commits_touching(
    repo_root: &Path,
    rev: &str,
    paths: &[&str],
    max: usize,
) -> Option<Vec<Commit>> {
    if paths.is_empty() {
        return Some(Vec::new());
    }
    log(repo_root, &["--no-merges", "--full-diff"], max, rev, paths)
}

/// The commits of `base..head`, newest first, merge commits left out.
pub(crate) fn commits_between(
    repo_root: &Path,
    base: &str,
    head: &str,
    max: usize,
) -> Option<Vec<Commit>> {
    log(
        repo_root,
        &["--no-merges"],
        max,
        &format!("{base}..{head}"),
        &[],
    )
}

/// Every file path in the tree of `rev`. `None` when git fails.
pub(crate) fn files_at(repo_root: &Path, rev: &str) -> Option<Vec<String>> {
    git(
        repo_root,
        &["ls-tree", "-r", "--name-only", "--end-of-options", rev],
    )
    .map(|raw| raw.lines().map(str::to_owned).collect())
}

/// The kind a title names before its colon, as `fix` in `fix(web): keep tabs` or `feat` in
/// `feat!: new export`. `None` when the title has no such prefix.
pub(crate) fn title_kind(title: &str) -> Option<String> {
    let (head, _) = title.split_once(':')?;
    let head = head.strip_suffix('!').unwrap_or(head);
    let word = match head.split_once('(') {
        Some((word, scope)) if scope.ends_with(')') => word,
        Some(_) => return None,
        None => head,
    };
    let is_kind = (2..=12).contains(&word.len()) && word.chars().all(|c| c.is_ascii_alphabetic());
    is_kind.then(|| word.to_ascii_lowercase())
}

/// The scope words of a title such as `feat(desktop,web): …`, in lower case. Empty when the
/// title names no scope.
pub(crate) fn title_scopes(title: &str) -> Vec<String> {
    title
        .split_once(':')
        .and_then(|(head, _)| head.trim_end_matches('!').split_once('('))
        .map(|(_, scope)| {
            scope
                .trim_end_matches(')')
                .split([',', '/', ' '])
                .filter(|word| !word.is_empty())
                .map(str::to_ascii_lowercase)
                .collect()
        })
        .unwrap_or_default()
}

/// True when a title says the commit repairs or undoes earlier work.
pub(crate) fn is_fix_title(title: &str) -> bool {
    let lower = title.to_ascii_lowercase();
    ["fix", "hotfix", "bugfix", "revert"]
        .iter()
        .any(|word| lower.starts_with(word))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_commits_with_their_files_and_the_pull_request_title_of_a_merge() {
        let raw = "\u{1e}a1\u{1f}Ada\u{1f}Ada@Example.com\u{1f}2026-01-02\u{1f}Merge pull request #7 from o/b\u{1f}fix(web): keep tabs\n\u{1f}\n3\t1\tsrc/a.ts\n-\t-\tlogo.png\n\
                   \u{1e}b2\u{1f}Ada L\u{1f}ada@example.com\u{1f}2026-01-01\u{1f}feat: add b\u{1f}\u{1f}\n10\t0\tsrc/b.ts\n";
        let commits = parse_log(raw);
        assert_eq!(commits.len(), 2);
        let titles: Vec<&str> = commits.iter().map(|c| c.title.as_str()).collect();
        assert_eq!(titles, ["fix(web): keep tabs", "feat: add b"]);
        assert!(commits.iter().all(|c| c.author_id == "ada@example.com"));
        let lines: Vec<u64> = commits
            .iter()
            .map(|c| c.files.iter().map(|f| f.lines).sum())
            .collect();
        assert_eq!(lines, [4, 10]);
        assert_eq!(commits.first().map(|c| c.files.len()), Some(2));
    }

    #[test]
    fn reads_the_kind_of_a_title_and_knows_a_fix() {
        assert_eq!(title_kind("fix(web): keep tabs").as_deref(), Some("fix"));
        assert_eq!(title_kind("Feat!: new export").as_deref(), Some("feat"));
        assert_eq!(title_kind("Update the readme"), None);
        assert_eq!(title_kind("see https://example.com: it works"), None);
        assert!(is_fix_title("Revert \"feat: add b\""));
        assert!(is_fix_title("fix(web): keep tabs"));
        assert!(!is_fix_title("feat: add a prefix"));
    }
}
