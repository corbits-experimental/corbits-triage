//! Local document loading, symlink containment, and repository slug formatting.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use triage_git::domain::LinkedDoc;

use crate::runner::CliError;

pub(crate) fn read_utf8_file(path: &Path, label: &str) -> Result<String, CliError> {
    fs::read_to_string(path).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })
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

        if canonical_path.starts_with(canonical_dir)
            && fs::metadata(&canonical_path).is_ok_and(|meta| meta.is_file())
        {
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
    let entries = collect_docs_dir_entries(docs_dir, &canonical_dir)?;
    let mut docs = Vec::with_capacity(entries.len());
    for (entry_path, canonical_path) in entries {
        let content = read_utf8_file(&canonical_path, "doc file")?;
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
