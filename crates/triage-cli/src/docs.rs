//! Bounded local document loading, symlink containment, and repository slug formatting.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use triage_git::domain::LinkedDoc;

use crate::runner::CliError;

const MAX_DOC_FILE_BYTES: usize = 2 * 1024 * 1024;
const MAX_DOC_FILES: usize = 64;
const MAX_DOCS_TOTAL_BYTES: usize = 8 * 1024 * 1024;

fn read_file_bytes_capped(
    path: &Path,
    label: &str,
    max_bytes: usize,
) -> Result<(Vec<u8>, bool), CliError> {
    let file = fs::File::open(path).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })?;
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })?;
    let exceeded = bytes.len() > max_bytes;
    Ok((bytes, exceeded))
}

pub(crate) fn read_bounded_utf8_file(path: &Path, label: &str) -> Result<String, CliError> {
    read_bounded_utf8_file_with_cap(path, label, MAX_DOC_FILE_BYTES)
}

fn read_bounded_utf8_file_with_cap(
    path: &Path,
    label: &str,
    max_bytes: usize,
) -> Result<String, CliError> {
    let (bytes, exceeded) = read_file_bytes_capped(path, label, max_bytes)?;
    if exceeded {
        return Err(CliError::Runtime(format!(
            "{label} '{}' exceeds {max_bytes} byte limit",
            path.display()
        )));
    }
    String::from_utf8(bytes).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })
}

fn read_truncated_utf8_file(
    path: &Path,
    label: &str,
    max_bytes: usize,
) -> Result<(String, bool), CliError> {
    let (mut bytes, truncated) = read_file_bytes_capped(path, label, max_bytes)?;
    if truncated {
        bytes.truncate(max_bytes);
    }
    let text = match String::from_utf8(bytes) {
        Ok(valid) => valid,
        Err(err) if truncated && err.utf8_error().error_len().is_none() => {
            let valid_up_to = err.utf8_error().valid_up_to();
            let raw = err.into_bytes();
            String::from_utf8_lossy(raw.get(..valid_up_to).unwrap_or(&raw)).into_owned()
        }
        Err(err) => {
            return Err(CliError::Runtime(format!(
                "failed to read {label} '{}': {err}",
                path.display()
            )));
        }
    };
    Ok((text, truncated))
}

fn collect_docs_dir_entries(
    docs_dir: &Path,
    canonical_dir: &Path,
) -> Result<Vec<(PathBuf, PathBuf)>, CliError> {
    let read_dir = fs::read_dir(canonical_dir).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read --docs-dir '{}': {err}",
            docs_dir.display()
        ))
    })?;
    let mut raw_entries = Vec::new();
    for entry_res in read_dir {
        let path = entry_res
            .map_err(|err| CliError::Runtime(format!("failed iterating --docs-dir: {err}")))?
            .path();
        let is_doc_ext = path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("txt"));
        if !is_doc_ext {
            continue;
        }
        let canonical_path = match fs::canonicalize(&path) {
            Ok(resolved) => resolved,
            Err(err) => {
                eprintln!(
                    "warning: skipping unreadable doc entry '{}': {err}",
                    path.display()
                );
                continue;
            }
        };
        if !canonical_path.starts_with(canonical_dir) {
            eprintln!(
                "warning: skipping doc entry '{}' that resolves outside --docs-dir",
                path.display()
            );
            continue;
        }
        if fs::metadata(&canonical_path).is_ok_and(|meta| meta.is_file()) {
            raw_entries.push((path, canonical_path));
        }
    }
    raw_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut seen_targets = BTreeSet::new();
    let mut entries = Vec::with_capacity(raw_entries.len());
    for (entry_path, canonical_path) in raw_entries {
        if seen_targets.insert(canonical_path.clone()) {
            entries.push((entry_path, canonical_path));
        }
    }
    Ok(entries)
}

pub(crate) fn load_docs_dir(dir: Option<&Path>) -> Result<Vec<LinkedDoc>, CliError> {
    let Some(docs_dir) = dir else {
        return Ok(Vec::new());
    };
    let canonical_dir = fs::canonicalize(docs_dir).map_err(|err| {
        CliError::Runtime(format!(
            "failed to resolve --docs-dir '{}': {err}",
            docs_dir.display()
        ))
    })?;
    let mut entries = collect_docs_dir_entries(docs_dir, &canonical_dir)?;

    if entries.len() > MAX_DOC_FILES {
        eprintln!(
            "warning: --docs-dir '{}' contains {} doc files; loading first {MAX_DOC_FILES}",
            docs_dir.display(),
            entries.len()
        );
        entries.truncate(MAX_DOC_FILES);
    }

    let mut total_bytes: usize = 0;
    let mut docs = Vec::with_capacity(entries.len());
    for (entry_path, canonical_path) in entries {
        if total_bytes >= MAX_DOCS_TOTAL_BYTES {
            eprintln!(
                "warning: --docs-dir '{}' reached total {MAX_DOCS_TOTAL_BYTES} byte limit; skipping remaining doc files",
                docs_dir.display()
            );
            break;
        }
        let remaining = MAX_DOCS_TOTAL_BYTES.saturating_sub(total_bytes);
        let limit = MAX_DOC_FILE_BYTES.min(remaining);
        let (content, truncated) = read_truncated_utf8_file(&canonical_path, "doc file", limit)?;
        if truncated {
            eprintln!(
                "warning: truncated doc file '{}' to {} bytes",
                entry_path.display(),
                content.len()
            );
        }
        total_bytes = total_bytes.saturating_add(content.len());
        let stem = entry_path
            .file_stem()
            .and_then(OsStr::to_str)
            .unwrap_or("doc")
            .to_owned();
        let source = entry_path
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or("doc.md")
            .to_owned();
        docs.push(LinkedDoc {
            id: stem.clone(),
            title: stem,
            source,
            content,
        });
    }
    Ok(docs)
}

pub(crate) fn format_local_repo_slug(repo_root: &Path) -> String {
    let raw = repo_root
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("repo");
    let mut name: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch
            } else {
                '-'
            }
        })
        .collect();
    if name.is_empty() || name == "." || name == ".." {
        "repo".clone_into(&mut name);
    }
    format!("local/{name}")
}

#[cfg(test)]
mod tests {
    use std::env;

    use super::*;

    #[test]
    fn read_bounded_utf8_file_and_load_docs_dir_handle_large_files_gracefully()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = env::temp_dir().join(format!("triage-cli-body-limit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let ok_path = dir.join("ok.md");
        let big_path = dir.join("oversized.md");
        fs::write(&ok_path, "valid body")?;
        fs::write(&big_path, vec![b'a'; MAX_DOC_FILE_BYTES + 1])?;

        let ok_res = read_bounded_utf8_file(&ok_path, "--pr-body-file");
        let big_res = read_bounded_utf8_file(&big_path, "--pr-body-file");
        let docs = load_docs_dir(Some(&dir))?;

        // Invalid UTF-8 bytes earlier in an oversized file must still error instead of truncating.
        let mut corrupt_bytes = vec![b'a', b'a', b'a', b'a', 0xFF];
        corrupt_bytes.resize(MAX_DOC_FILE_BYTES + 16, b'a');
        let corrupt_path = dir.join("corrupt.md");
        fs::write(&corrupt_path, &corrupt_bytes)?;
        let corrupt_res = read_truncated_utf8_file(&corrupt_path, "doc file", MAX_DOC_FILE_BYTES);

        // Truncating mid-codepoint at the boundary must still succeed cleanly.
        let mut split_utf8 = vec![b'a'; MAX_DOC_FILE_BYTES - 1];
        split_utf8.extend_from_slice("é".as_bytes());
        let split_path = dir.join("split-utf8.md");
        fs::write(&split_path, &split_utf8)?;
        let (split_text, split_truncated) =
            read_truncated_utf8_file(&split_path, "doc file", MAX_DOC_FILE_BYTES)?;
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(ok_res?, "valid body");
        assert!(matches!(big_res, Err(CliError::Runtime(msg)) if msg.contains("exceeds")));
        assert!(corrupt_res.is_err());
        assert!(split_truncated);
        assert_eq!(split_text.len(), MAX_DOC_FILE_BYTES - 1);
        assert_eq!(docs.len(), 2);
        let oversized = docs
            .iter()
            .find(|d| d.id == "oversized")
            .ok_or("missing truncated oversized doc")?;
        assert_eq!(oversized.content.len(), MAX_DOC_FILE_BYTES);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn load_docs_dir_allows_internal_symlinks_skips_escapes_and_caps_counts_gracefully()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::symlink;

        let base = env::temp_dir().join(format!("triage-cli-docs-security-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let outside = base.join("outside.md");
        let symlink_dir = base.join("with-symlink");
        let nested_dir = symlink_dir.join("nested");
        let count_dir = base.join("too-many-files");
        let total_dir = base.join("too-many-bytes");
        fs::create_dir_all(&nested_dir)?;
        fs::create_dir_all(&count_dir)?;
        fs::create_dir_all(&total_dir)?;

        fs::write(&outside, "secret outside docs_dir")?;
        let internal_target = nested_dir.join("spec.md");
        fs::write(&internal_target, "safe internal spec")?;
        symlink(&outside, symlink_dir.join("escape.md"))?;
        symlink(Path::new("nested/spec.md"), symlink_dir.join("internal.md"))?;
        let symlink_docs = load_docs_dir(Some(&symlink_dir))?;

        for idx in 0..=MAX_DOC_FILES {
            fs::write(count_dir.join(format!("doc-{idx:03}.md")), "ok")?;
        }
        let count_docs = load_docs_dir(Some(&count_dir))?;

        // 5 files of 2 MiB each = 10 MiB > MAX_DOCS_TOTAL_BYTES (8 MiB).
        let chunk = vec![b'x'; MAX_DOC_FILE_BYTES];
        for idx in 0..5 {
            fs::write(total_dir.join(format!("big-{idx}.md")), &chunk)?;
        }
        let total_docs = load_docs_dir(Some(&total_dir))?;
        let _ = fs::remove_dir_all(&base);

        assert_eq!(symlink_docs.len(), 1);
        assert_eq!(
            symlink_docs.first().map(|d| d.content.as_str()),
            Some("safe internal spec")
        );
        assert_eq!(count_docs.len(), MAX_DOC_FILES);
        let loaded_total: usize = total_docs.iter().map(|d| d.content.len()).sum();
        assert_eq!(loaded_total, MAX_DOCS_TOTAL_BYTES);
        assert_eq!(total_docs.len(), 4);
        Ok(())
    }
}
