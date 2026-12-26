//! History of the changed files: the merged changes on the base that last touched them.
//!
//! Their titles name past decisions that a change may undo, so the full-context lenses see them.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use triage_git::artifacts::{FileHistoryArtifact, FileHistoryEntry};
use triage_git::diff::is_lockfile;
use triage_git::git::{git_diff_numstat_churn, git_file_versions};
use triage_proto::artifact::ContextSection;

pub const FILE_HISTORY_SECTION_TITLE: &str = "History of Changed Files";
/// Merges listed per changed file.
const HISTORY_PER_FILE: usize = 3;
const MAX_NUMSTAT_BYTES: usize = 1024 * 1024;

/// Reads the pull request number and title from a merge or squash commit.
///
/// `Merge pull request #12 from org/branch` takes its title from the body's first line;
/// `Title (#12)` keeps the subject without the number.
#[must_use]
pub fn parse_pr_commit(subject: &str, body: &str) -> (Option<u64>, String) {
    if let Some(rest) = subject.strip_prefix("Merge pull request #") {
        let number = rest
            .split_whitespace()
            .next()
            .and_then(|n| n.parse::<u64>().ok());
        let title = body
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or(subject);
        return (number, title.to_owned());
    }
    if let Some((title, tail)) = subject.rsplit_once("(#")
        && let Some(number) = tail.strip_suffix(')').and_then(|n| n.parse::<u64>().ok())
    {
        return (Some(number), title.trim().to_owned());
    }
    (None, subject.to_owned())
}

/// Lists the merged changes on `diff_base` that last touched the files of `diff_base..head`, the
/// change that touched the most of them first. Git failures give an empty history.
#[must_use]
pub fn gather_file_history(repo_root: &Path, diff_base: &str, head: &str) -> FileHistoryArtifact {
    // Lock files change with every dependency bump, so their history says nothing about intent.
    let mut churn: Vec<(String, u64)> =
        git_diff_numstat_churn(repo_root, diff_base, head, MAX_NUMSTAT_BYTES)
            .unwrap_or_default()
            .into_iter()
            .filter(|(path, _)| !is_lockfile(path))
            .collect();
    churn.sort_by_key(|(path, lines)| (Reverse(*lines), path.clone()));
    let mut by_commit: BTreeMap<String, FileHistoryEntry> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    for (file, _) in &churn {
        let versions =
            git_file_versions(repo_root, diff_base, file, HISTORY_PER_FILE).unwrap_or_default();
        for version in versions {
            let sha: String = version.sha.chars().take(9).collect();
            let entry = by_commit.entry(sha.clone()).or_insert_with(|| {
                order.push(sha.clone());
                let (pr_number, title) = parse_pr_commit(&version.subject, &version.body);
                FileHistoryEntry {
                    short_sha: sha,
                    pr_number,
                    title,
                    files: Vec::new(),
                }
            });
            entry.files.push(file.clone());
        }
    }
    let mut entries: Vec<FileHistoryEntry> = order
        .into_iter()
        .filter_map(|sha| by_commit.remove(&sha))
        .collect();
    entries.sort_by_key(|e| Reverse(e.files.len()));
    FileHistoryArtifact { entries }
}

/// Renders the history section, or `None` when there is no history.
#[must_use]
pub fn render_file_history_section(history: &FileHistoryArtifact) -> Option<ContextSection> {
    if history.entries.is_empty() {
        return None;
    }
    let mut out = String::from(
        "Merged changes on the base that last touched the files this change edits. Their titles name past decisions; check that this change keeps them.\n",
    );
    for h in &history.entries {
        let pr = h.pr_number.map_or_else(String::new, |n| format!("#{n} "));
        let _ = writeln!(
            out,
            "- {pr}{} ({}): {}",
            h.title,
            h.short_sha,
            h.files.join(", ")
        );
    }
    Some(ContextSection::new(FILE_HISTORY_SECTION_TITLE, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_merge_and_squash_commits() {
        assert_eq!(
            parse_pr_commit(
                "Merge pull request #57 from org/wip/eng-98",
                "\nfeat(editor): let a comment change the card\n"
            ),
            (
                Some(57),
                "feat(editor): let a comment change the card".to_owned()
            )
        );
        assert_eq!(
            parse_pr_commit("fix(web): keep tabs (#51)", ""),
            (Some(51), "fix(web): keep tabs".to_owned())
        );
        assert_eq!(
            parse_pr_commit("chore: bump", ""),
            (None, "chore: bump".to_owned())
        );
    }
}
