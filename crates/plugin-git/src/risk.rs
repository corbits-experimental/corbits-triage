//! Change Risk: what broke before in the files a change edits, read from the titles of the
//! earlier commits to them.
//!
//! It gives no level. A level made from counted facts needs weights and limits that nobody
//! measured; the brief sets the level from these facts, the other sections and the findings.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use triage_git::diff::is_test_path;
use triage_proto::artifact::{ArtifactSpec, Audience, ContextSection};

use crate::decision::count;
use crate::git_read::{Commit, is_fix_title};

pub const CHANGE_RISK_SECTION_TITLE: &str = "Change Risk";

/// A changed file and how many of its earlier commits are fixes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixedFile {
    pub path: String,
    pub fixes: usize,
    pub commits: usize,
}

/// An earlier fix to the changed files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EarlierFix {
    pub day: String,
    pub sha: String,
    pub title: String,
}

/// Full-audience fix history of the changed files (`triage.git/change-risk`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangeRiskArtifact {
    /// Earlier commits to the changed files that were read. `None` when git gave none.
    pub commits: Option<usize>,
    /// Changed files that were fixed before, tests left out, the most-edited here first.
    pub fixed_files: Vec<FixedFile>,
    /// Earlier fixes, the ones that touched the most-edited files first.
    pub earlier_fixes: Vec<EarlierFix>,
}

impl ArtifactSpec for ChangeRiskArtifact {
    const PLUGIN: &'static str = crate::PLUGIN_ID;
    const NAME: &'static str = "change-risk";
    const SCHEMA: &'static str = "triage.git.change-risk.v1";
    const AUDIENCE: Audience = Audience::Full;
}
const _: [(); 1] = [(); <ChangeRiskArtifact as ArtifactSpec>::IS_VALID as usize];

/// Reads the fixes from `touching`, the earlier commits to the changed files, newest first.
/// `changed` maps each changed file to the lines this change edits in it.
#[must_use]
pub(crate) fn gather_change_risk(
    touching: Option<&[Commit]>,
    changed: &BTreeMap<&str, u32>,
) -> ChangeRiskArtifact {
    let Some(touching) = touching else {
        return ChangeRiskArtifact::default();
    };
    let edited_code = |path: &str| changed.get(path).copied().filter(|_| !is_test_path(path));
    let mut by_file: BTreeMap<&str, FixedFile> = BTreeMap::new();
    let mut fixes: Vec<(u32, &Commit)> = Vec::new();
    for commit in touching {
        let is_fix = is_fix_title(&commit.title);
        let mut edited: u32 = 0;
        for (path, lines) in commit
            .files
            .iter()
            .filter_map(|f| Some((f.path.as_str(), edited_code(&f.path)?)))
        {
            edited = edited.saturating_add(lines);
            let file = by_file.entry(path).or_insert_with(|| FixedFile {
                path: path.to_owned(),
                fixes: 0,
                commits: 0,
            });
            file.commits = file.commits.saturating_add(1);
            file.fixes = file.fixes.saturating_add(usize::from(is_fix));
        }
        if is_fix && edited > 0 {
            fixes.push((edited, commit));
        }
    }
    let mut fixed_files: Vec<FixedFile> = by_file.into_values().filter(|f| f.fixes > 0).collect();
    fixed_files.sort_by_key(|f| Reverse(edited_code(&f.path)));
    fixes.sort_by_key(|(edited, _)| Reverse(*edited));
    ChangeRiskArtifact {
        commits: Some(touching.len()),
        fixed_files,
        earlier_fixes: fixes
            .into_iter()
            .map(|(_, c)| EarlierFix {
                day: c.day.clone(),
                sha: c.sha.clone(),
                title: c.title.clone(),
            })
            .collect(),
    }
}

/// Renders the section, or `None` when the changed files have no earlier commits.
#[must_use]
pub fn render_risk_section(risk: &ChangeRiskArtifact) -> Option<ContextSection> {
    let body = match risk.commits {
        None => {
            "Earlier fixes to the changed files: not measured, git gave no history.\n".to_owned()
        }
        Some(0) => return None,
        Some(commits) if risk.earlier_fixes.is_empty() => format!(
            "No fix or revert, by its title, is in the last {} to the changed files.\n",
            count(commits, "commit")
        ),
        Some(commits) => {
            let mut out = format!(
                "What broke before in the files this change edits, from the titles of the last {} to them. These are facts, not a risk level.\n\nMost-edited files with earlier fixes:\n",
                count(commits, "commit")
            );
            for f in &risk.fixed_files {
                let _ = writeln!(
                    out,
                    "- {}: {} in {}",
                    f.path,
                    if f.fixes == 1 {
                        "1 fix".to_owned()
                    } else {
                        format!("{} fixes", f.fixes)
                    },
                    count(f.commits, "commit")
                );
            }
            out.push_str("\nFixes to those files. Check that this change keeps each one (`git show <sha>`):\n");
            for f in &risk.earlier_fixes {
                let _ = writeln!(out, "- {} {} {}", f.day, f.sha, f.title);
            }
            out
        }
    };
    Some(ContextSection::new(CHANGE_RISK_SECTION_TITLE, body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::git_read::FileLines;

    fn commit(sha: &str, title: &str, paths: &[&str]) -> Commit {
        Commit {
            sha: sha.to_owned(),
            author: "Sam".to_owned(),
            author_id: "sam@example.com".to_owned(),
            day: "2026-01-02".to_owned(),
            title: title.to_owned(),
            files: paths
                .iter()
                .map(|p| FileLines {
                    path: (*p).to_owned(),
                    lines: 1,
                })
                .collect(),
        }
    }

    #[test]
    fn puts_the_fixes_to_the_most_edited_file_first_and_counts_them_by_file() {
        let changed = BTreeMap::from([("src/target.ts", 40), ("src/a.test.ts", 90), ("ci.yml", 2)]);
        let touching = [
            commit("a1", "fix(ci): pin the image", &["ci.yml"]),
            commit("b2", "fix: update the test", &["src/a.test.ts"]),
            commit("c3", "fix: restore linux", &["src/target.ts"]),
            commit("d4", "feat: add a target", &["src/target.ts"]),
        ];
        let risk = gather_change_risk(Some(&touching), &changed);
        let text = render_risk_section(&risk)
            .map(|s| s.body)
            .unwrap_or_default();
        assert!(
            text.contains("- src/target.ts: 1 fix in 2 commits\n- ci.yml: 1 fix in 1 commit\n"),
            "{text}"
        );
        assert!(
            text.ends_with(
                "- 2026-01-02 c3 fix: restore linux\n- 2026-01-02 a1 fix(ci): pin the image\n"
            ),
            "{text}"
        );
    }
}
