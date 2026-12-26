//! Size and Fit: how large a change is, where its lines are and what it adds, set against the
//! changes this repository merged before.
//!
//! The facts help a person decide whether the change is the right size for its goal or should be
//! split.

use std::borrow::Borrow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use triage_git::diff::{FileStatus, ParsedDiff, is_lockfile, is_test_path};
use triage_proto::artifact::{ArtifactSpec, Audience, ContextSection};

use crate::decision::count;
use crate::flowchart::path_area;
use crate::git_read::{Commit, title_kind, title_scopes};
use crate::regression::file_path;

pub const SIZE_FIT_SECTION_TITLE: &str = "Size and Fit";

/// The changed lines in one area of the repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AreaLines {
    pub area: String,
    pub lines: u64,
}

/// A file that the change adds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewFile {
    pub path: String,
    pub lines: u32,
    /// Its extension, or its name when it has none, if no file on the base has the same.
    pub first_of_kind: Option<String>,
}

/// The size of this change set against a group of earlier merged changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SizeRank {
    pub changes: usize,
    /// Earlier changes with fewer changed lines than this change.
    pub smaller: usize,
    pub median_lines: u64,
}

/// Full-audience size facts of the change (`triage.git/size-fit`). Lock files are left out.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SizeFitArtifact {
    pub files: usize,
    pub added: u64,
    pub deleted: u64,
    pub test_files: usize,
    pub test_added: u64,
    pub test_deleted: u64,
    pub deleted_files: usize,
    /// The areas of the change, the one with the most changed lines first.
    pub areas: Vec<AreaLines>,
    /// The scope words of the title and the changed lines, by area, in files whose path holds
    /// none of them, tests left out. Empty when the title names no scope or no changed path
    /// holds a scope word.
    pub scopes: Vec<String>,
    pub outside_scopes: Vec<AreaLines>,
    /// Added files, tests left out, the longest first.
    pub new_files: Vec<NewFile>,
    /// `None` when git gave no earlier changes.
    pub among_all: Option<SizeRank>,
    /// The kind that the title of the change names, such as `fix`, and the rank among the
    /// earlier changes of that kind. `None` when the title or the history names no kind.
    pub among_kind: Option<(String, SizeRank)>,
}

impl ArtifactSpec for SizeFitArtifact {
    const PLUGIN: &'static str = crate::PLUGIN_ID;
    const NAME: &'static str = "size-fit";
    const SCHEMA: &'static str = "triage.git.size-fit.v1";
    const AUDIENCE: Audience = Audience::Full;
}
const _: [(); 1] = [(); <SizeFitArtifact as ArtifactSpec>::IS_VALID as usize];

/// The kind of a file: its extension in lower case, or its whole name when it has none.
fn file_kind(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() => {
            format!(".{}", ext.to_ascii_lowercase())
        }
        _ => name.to_owned(),
    }
}

/// Sets `lines` against the sizes of `earlier` changes. `None` when there are none.
fn rank(lines: u64, earlier: impl Iterator<Item = impl Borrow<Commit>>) -> Option<SizeRank> {
    let mut sizes: Vec<u64> = earlier
        .map(|commit| {
            commit
                .borrow()
                .files
                .iter()
                .filter(|f| !is_lockfile(&f.path))
                .fold(0_u64, |sum, f| sum.saturating_add(f.lines))
        })
        .collect();
    sizes.sort_unstable();
    Some(SizeRank {
        changes: sizes.len(),
        smaller: sizes.partition_point(|size| *size < lines),
        median_lines: sizes.get(sizes.len() / 2).copied()?,
    })
}

/// Measures the size of `diff`, the change that the pull request `title` names. `merged` holds
/// the earlier changes on the base and `base_files` its files; each is `None` when git did not
/// give it.
#[must_use]
pub(crate) fn measure_size(
    diff: &ParsedDiff,
    title: &str,
    merged: Option<&[Commit]>,
    base_files: Option<&[String]>,
) -> SizeFitArtifact {
    let base_kinds: Option<BTreeSet<String>> =
        base_files.map(|files| files.iter().map(|p| file_kind(p)).collect());
    let mut size = SizeFitArtifact::default();
    let mut areas: BTreeMap<String, u64> = BTreeMap::new();
    let scopes = title_scopes(title);
    let mut outside: BTreeMap<String, u64> = BTreeMap::new();
    let mut any_inside = false;
    for file in &diff.files {
        let Some(path) = file_path(file).filter(|p| !is_lockfile(p)) else {
            continue;
        };
        let (added, deleted) = (u64::from(file.additions), u64::from(file.deletions));
        size.files = size.files.saturating_add(1);
        size.added = size.added.saturating_add(added);
        size.deleted = size.deleted.saturating_add(deleted);
        let area = areas.entry(path_area(path)).or_default();
        *area = area.saturating_add(added).saturating_add(deleted);
        if path
            .split('/')
            .any(|part| scopes.contains(&part.to_ascii_lowercase()))
        {
            any_inside = true;
        } else if !is_test_path(path) {
            let area = outside.entry(path_area(path)).or_default();
            *area = area.saturating_add(added).saturating_add(deleted);
        }
        if is_test_path(path) {
            size.test_files = size.test_files.saturating_add(1);
            size.test_added = size.test_added.saturating_add(added);
            size.test_deleted = size.test_deleted.saturating_add(deleted);
        } else if file.status == FileStatus::Added {
            let kind = file_kind(path);
            let is_first = base_kinds.as_ref().is_some_and(|k| !k.contains(&kind));
            size.new_files.push(NewFile {
                path: path.to_owned(),
                lines: file.additions,
                first_of_kind: is_first.then_some(kind),
            });
        }
        if file.status == FileStatus::Deleted {
            size.deleted_files = size.deleted_files.saturating_add(1);
        }
    }
    size.areas = areas
        .into_iter()
        .map(|(area, lines)| AreaLines { area, lines })
        .collect();
    size.areas.sort_by_key(|a| Reverse(a.lines));
    if any_inside {
        size.scopes = scopes;
        size.outside_scopes = outside
            .into_iter()
            .map(|(area, lines)| AreaLines { area, lines })
            .collect();
        size.outside_scopes.sort_by_key(|a| Reverse(a.lines));
    }
    size.new_files.sort_by_key(|f| Reverse(f.lines));
    let lines = size.added.saturating_add(size.deleted);
    let merged = merged.unwrap_or_default();
    size.among_all = rank(lines, merged.iter());
    size.among_kind = title_kind(title).and_then(|kind| {
        let same_kind = merged
            .iter()
            .filter(|c| title_kind(&c.title).as_ref() == Some(&kind));
        Some((kind.clone(), rank(lines, same_kind)?))
    });
    size
}

fn write_ranks(out: &mut String, size: &SizeFitArtifact) {
    let Some(all) = &size.among_all else {
        out.push_str("Earlier changes: git gave none, so the size was not compared.\n");
        return;
    };
    let _ = writeln!(
        out,
        "Larger than {} of the last {} merged before it (median {} lines).",
        all.smaller,
        count(all.changes, "change"),
        all.median_lines
    );
    if let Some((kind, same)) = &size.among_kind {
        let _ = writeln!(
            out,
            "Its title says `{kind}`: larger than {} of the {} there titled `{kind}` (median {} lines).",
            same.smaller,
            count(same.changes, "change"),
            same.median_lines
        );
    }
}

/// Renders the section, or `None` when the change has no files.
#[must_use]
pub fn render_size_section(size: &SizeFitArtifact) -> Option<ContextSection> {
    if size.files == 0 {
        return None;
    }
    let mut out = String::from(
        "Is this change the right size for its goal? Set these facts against what the title, the pull request text and the tickets ask for. A part that no request explains is a reason to ask why, or to split.\n\n",
    );
    let _ = writeln!(
        out,
        "Size: +{}/-{} in {}, lock files left out. Of that, tests: +{}/-{} in {}. Deleted files: {}.",
        size.added,
        size.deleted,
        count(size.files, "file"),
        size.test_added,
        size.test_deleted,
        count(size.test_files, "file"),
        size.deleted_files
    );
    write_ranks(&mut out, size);
    let areas: Vec<String> = size
        .areas
        .iter()
        .map(|a| format!("{} {}", a.area, a.lines))
        .collect();
    let _ = writeln!(out, "Changed lines by area: {}.", areas.join(", "));
    if !size.outside_scopes.is_empty() {
        let names: Vec<String> = size.scopes.iter().map(|s| format!("`{s}`")).collect();
        let outside: Vec<String> = size
            .outside_scopes
            .iter()
            .map(|a| format!("{} {}", a.area, a.lines))
            .collect();
        let _ = writeln!(
            out,
            "Its title names {}. Changed lines in files outside those, tests left out: {}.",
            names.join(", "),
            outside.join(", ")
        );
    }
    if !size.new_files.is_empty() {
        out.push_str("\nNew files, tests left out:\n");
        for f in &size.new_files {
            let first = f.first_of_kind.as_ref().map_or_else(String::new, |kind| {
                format!(", the first `{kind}` file in this repository")
            });
            let _ = writeln!(out, "- {} (+{}){first}", f.path, f.lines);
        }
    }
    Some(ContextSection::new(SIZE_FIT_SECTION_TITLE, out))
}

#[cfg(test)]
mod tests {
    use triage_git::diff::parse_unified_diff;

    use super::*;
    use crate::git_read::FileLines;

    fn change(title: &str, lines: u64) -> Commit {
        Commit {
            sha: "a1".to_owned(),
            author: "Ada".to_owned(),
            author_id: "ada@example.com".to_owned(),
            day: "2026-01-01".to_owned(),
            title: title.to_owned(),
            files: vec![FileLines {
                path: "src/a.ts".to_owned(),
                lines,
            }],
        }
    }

    #[test]
    fn states_the_size_against_changes_of_its_kind_and_names_a_first_file_of_its_kind() {
        let diff = parse_unified_diff(
            "diff --git a/src/old.ts b/src/old.ts\n\
             --- a/src/old.ts\n\
             +++ b/src/old.ts\n\
             @@ -1,2 +1 @@\n\
             -const a = 1;\n\
             -const b = 1;\n\
             +const c = 1;\n\
             diff --git a/src/old.test.ts b/src/old.test.ts\n\
             new file mode 100644\n\
             --- /dev/null\n\
             +++ b/src/old.test.ts\n\
             @@ -0,0 +1 @@\n\
             +expect(c).toBe(1);\n\
             diff --git a/native/permission.m b/native/permission.m\n\
             new file mode 100644\n\
             --- /dev/null\n\
             +++ b/native/permission.m\n\
             @@ -0,0 +1 @@\n\
             +#import <Foundation/Foundation.h>\n\
             diff --git a/bun.lock b/bun.lock\n\
             --- a/bun.lock\n\
             +++ b/bun.lock\n\
             @@ -1 +1 @@\n\
             -a\n\
             +b\n",
        );
        let merged = [
            change("fix: small", 1),
            change("fix(web): small", 2),
            change("feat: large", 900),
        ];
        let base_files = ["src/old.ts".to_owned()];
        let size = measure_size(&diff, "fix(src): keep c", Some(&merged), Some(&base_files));
        let text = render_size_section(&size)
            .map(|s| s.body)
            .unwrap_or_default();
        for fact in [
            "Size: +3/-2 in 3 files, lock files left out. Of that, tests: +1/-0 in 1 file.",
            "Larger than 2 of the last 3 changes merged before it (median 2 lines).",
            "Its title says `fix`: larger than 2 of the 2 changes there titled `fix` (median 2 lines).",
            "Changed lines by area: src 4, native 1.",
            "Its title names `src`. Changed lines in files outside those, tests left out: native 1.",
            "- native/permission.m (+1), the first `.m` file in this repository\n",
        ] {
            assert!(text.contains(fact), "missing `{fact}` in:\n{text}");
        }
    }
}
