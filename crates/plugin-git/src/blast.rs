//! Blast Radius: how far a change reaches beyond the lines it edits, measured from git and the
//! diff. Nothing is run and nothing is scored: each part is a count or a list a person can check.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use triage_git::diff::{DiffFile, DiffLineKind, ParsedDiff, is_lockfile, is_test_path};
use triage_git::git::git_grep_bounded;
use triage_proto::artifact::{ArtifactSpec, Audience, ContextSection};

use crate::decision::count;
use crate::flowchart::path_area;
use crate::git_read::Commit;
use crate::regression::{existing_source_files, file_path, importers_of};

pub const BLAST_RADIUS_SECTION_TITLE: &str = "Blast Radius";
/// A commit with more files than this is a sweep, and says nothing about which files belong
/// together.
const MAX_COMMIT_FILES: usize = 30;
/// Commits in which two files must change together before the pair is listed.
const MIN_TOGETHER: u32 = 3;
const MAX_GREP_BYTES: usize = 64 * 1024;
/// Code that asks which platform it runs on.
const PLATFORM_TESTS: &[&str] = &[
    "process.platform",
    "os.platform()",
    "os.type()",
    "target_os",
    "cfg(windows)",
    "cfg(unix)",
    "runtime.GOOS",
    "sys.platform",
    "platform.system()",
    "RUBY_PLATFORM",
    "OSTYPE",
    "runs-on:",
];
const PLATFORM_NAMES: &[&str] = &[
    "darwin", "macos", "linux", "ubuntu", "win32", "windows", "android", "ios", "freebsd",
];

/// A number of files in one area of the repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AreaFiles {
    pub area: String,
    pub files: usize,
}

/// The unchanged files that import a changed source file.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reach {
    /// Changed source files whose importers were searched.
    pub files_checked: usize,
    /// Of those, the files that an unchanged file imports.
    pub imported_files: usize,
    /// Unchanged files that import a changed file, by area, the largest first.
    pub importers: Vec<AreaFiles>,
}

/// A changed file and how often an unchanged file changed with it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangedWith {
    pub changed_file: String,
    pub together: u32,
    pub commits: u32,
}

/// An unchanged file that usually changes with changed files, the closest one first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoChanged {
    pub path: String,
    pub with: Vec<ChangedWith>,
}

/// A kind of file whose effect is not limited to the code that calls it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SurfaceKind {
    BuildCiRelease,
    Schema,
    Migration,
}

impl SurfaceKind {
    const fn label(self) -> &'static str {
        match self {
            Self::BuildCiRelease => "Build, CI and release files",
            Self::Schema => "Schema and interface files",
            Self::Migration => "Database migrations and SQL",
        }
    }
}

/// The changed files of one [`SurfaceKind`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Surface {
    pub kind: SurfaceKind,
    pub files: Vec<String>,
}

/// A file in which added or removed lines ask which platform the code runs on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformFile {
    pub path: String,
    pub platforms: Vec<String>,
}

/// A name, such as a function, a setting, an environment variable or a port, that the change
/// removes and that no line at the head uses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemovedName {
    pub name: String,
    /// The first file in the diff that loses the name.
    pub path: String,
    /// The files that held the name at the base. Several files mean that the name joined them.
    pub base_files: u32,
}

/// Lean blast radius of the change (`triage.git/blast-radius`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlastRadiusArtifact {
    pub reach: Reach,
    /// `None` when git gave no earlier commits to the changed files.
    pub co_changed: Option<Vec<CoChanged>>,
    pub surfaces: Vec<Surface>,
    pub platform_files: Vec<PlatformFile>,
    pub removed_names: Vec<RemovedName>,
}

impl RemovedName {
    /// Whether the name reached past its file: several files held it at the base, or it is
    /// upper-case (an environment variable or a constant can be set or read outside the
    /// repository).
    #[must_use]
    pub fn is_shared(&self) -> bool {
        self.base_files >= 2 || !self.name.contains(|c: char| c.is_ascii_lowercase())
    }

    /// The name as a list shows it, with the count of the files that held it at the base.
    #[must_use]
    pub fn label(&self) -> String {
        match self.base_files {
            0 | 1 => format!("`{}`", self.name),
            held => format!("`{}` ({held} files)", self.name),
        }
    }
}

impl ArtifactSpec for BlastRadiusArtifact {
    const PLUGIN: &'static str = crate::PLUGIN_ID;
    const NAME: &'static str = "blast-radius";
    const SCHEMA: &'static str = "triage.git.blast-radius.v1";
    const AUDIENCE: Audience = Audience::Lean;
}
const _: [(); 1] = [(); <BlastRadiusArtifact as ArtifactSpec>::IS_VALID as usize];

/// The kind of surface a path names by a convention that most repositories share.
#[must_use]
pub fn surface_kind(path: &str) -> Option<SurfaceKind> {
    let lower = path.to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    let has_part = |parts: &[&str]| lower.split('/').any(|p| parts.contains(&p));
    let has_ext = |exts: &[&str]| exts.iter().any(|e| name.ends_with(e));
    if has_part(&["migrations", "migration", "migrate"]) || has_ext(&[".sql"]) {
        return Some(SurfaceKind::Migration);
    }
    if is_test_path(path) {
        return None;
    }
    if has_ext(&[".proto", ".graphql", ".gql", ".avsc", ".thrift", ".xsd"])
        || has_part(&["schema", "schemas"])
        || ["schema.", "openapi.", "swagger."]
            .iter()
            .any(|p| name.starts_with(p))
    {
        return Some(SurfaceKind::Schema);
    }
    let build = lower.contains(".github/workflows/")
        || has_part(&[".circleci", ".buildkite"])
        || [
            "dockerfile",
            "docker-compose",
            "makefile",
            "jenkinsfile",
            "justfile",
            ".gitlab-ci",
            "azure-pipelines",
            ".goreleaser",
            "electron-builder",
        ]
        .iter()
        .any(|p| name.starts_with(p));
    build.then_some(SurfaceKind::BuildCiRelease)
}

fn surfaces(diff: &ParsedDiff) -> Vec<Surface> {
    let mut by_kind: BTreeMap<SurfaceKind, Vec<String>> = BTreeMap::new();
    for path in diff.files.iter().filter_map(file_path) {
        if let Some(kind) = surface_kind(path) {
            by_kind.entry(kind).or_default().push(path.to_owned());
        }
    }
    by_kind
        .into_iter()
        .map(|(kind, files)| Surface { kind, files })
        .collect()
}

fn changed_lines(file: &DiffFile) -> impl Iterator<Item = (DiffLineKind, &str)> {
    file.hunks
        .iter()
        .flat_map(|h| &h.lines)
        .filter(|l| l.kind != DiffLineKind::Context)
        .map(|l| (l.kind, l.content.as_str()))
}

fn words(line: &str) -> impl Iterator<Item = &str> {
    line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
}

fn platform_files(diff: &ParsedDiff) -> Vec<PlatformFile> {
    diff.files
        .iter()
        .filter_map(|file| {
            let mut asking = changed_lines(file)
                .map(|(_, text)| text)
                .filter(|text| PLATFORM_TESTS.iter().any(|t| text.contains(t)))
                .peekable();
            asking.peek()?;
            let platforms: BTreeSet<String> = asking
                .flat_map(words)
                .map(str::to_ascii_lowercase)
                .filter(|w| PLATFORM_NAMES.contains(&w.as_str()))
                .collect();
            Some(PlatformFile {
                path: file_path(file)?.to_owned(),
                platforms: platforms.into_iter().collect(),
            })
        })
        .collect()
}

/// A word that names one thing: several words joined (`askBeforeSave`, `MAX_AGE`,
/// `web_fetch`), or a number as long as a port or a limit (`1455`).
fn is_name(word: &str) -> bool {
    if word.bytes().all(|b| b.is_ascii_digit()) {
        return (4..=5).contains(&word.len());
    }
    let joined = word
        .bytes()
        .zip(word.bytes().skip(1))
        .any(|(a, b)| b == b'_' || (a.is_ascii_lowercase() && b.is_ascii_uppercase()));
    word.len() >= 5 && joined && !word.starts_with(|c: char| c.is_ascii_digit())
}

/// The names in removed lines that no added line holds, each with the file that loses it, in
/// the order of the diff. Tests and lock files are left out.
#[must_use]
pub(crate) fn removed_names_in(diff: &ParsedDiff) -> Vec<(String, String)> {
    let mut added: BTreeSet<&str> = BTreeSet::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut removed: Vec<(String, String)> = Vec::new();
    for file in &diff.files {
        let Some(path) = file_path(file) else {
            continue;
        };
        let counts = !is_test_path(path) && !is_lockfile(path);
        for (kind, text) in changed_lines(file) {
            for name in words(text).filter(|w| is_name(w)) {
                if kind == DiffLineKind::Added {
                    added.insert(name);
                } else if counts && seen.insert(name) {
                    removed.push((name.to_owned(), path.to_owned()));
                }
            }
        }
    }
    removed.retain(|(name, _)| !added.contains(name.as_str()));
    removed
}

fn count_areas(paths: impl Iterator<Item = impl AsRef<str>>) -> Vec<AreaFiles> {
    let mut by_area: BTreeMap<String, usize> = BTreeMap::new();
    for path in paths {
        let files = by_area.entry(path_area(path.as_ref())).or_default();
        *files = files.saturating_add(1);
    }
    let mut areas: Vec<AreaFiles> = by_area
        .into_iter()
        .map(|(area, files)| AreaFiles { area, files })
        .collect();
    areas.sort_by(|a, b| b.files.cmp(&a.files).then_with(|| a.area.cmp(&b.area)));
    areas
}

fn reach(repo_root: &Path, diff_base: &str, diff: &ParsedDiff) -> Reach {
    let changed: BTreeSet<&str> = diff.files.iter().filter_map(file_path).collect();
    let mut reach = Reach::default();
    let mut importers: BTreeSet<String> = BTreeSet::new();
    for path in existing_source_files(diff)
        .into_iter()
        .filter_map(file_path)
    {
        reach.files_checked = reach.files_checked.saturating_add(1);
        let found = importers_of(repo_root, diff_base, path, &changed);
        if !found.is_empty() {
            reach.imported_files = reach.imported_files.saturating_add(1);
            importers.extend(found);
        }
    }
    reach.importers = count_areas(importers.iter());
    reach
}

/// The unchanged files that changed with a changed file in more than half, and at least
/// [`MIN_TOGETHER`], of the earlier `commits` to that file. `changed` maps each changed file to
/// the lines this change edits in it; the file tied to the most edited lines comes first.
#[must_use]
pub(crate) fn co_changed(commits: &[Commit], changed: &BTreeMap<&str, u32>) -> Vec<CoChanged> {
    let mut commits_of: BTreeMap<&str, u32> = BTreeMap::new();
    let mut together: BTreeMap<(&str, &str), u32> = BTreeMap::new();
    for commit in commits {
        let paths: Vec<&str> = commit.files.iter().map(|f| f.path.as_str()).collect();
        for file in paths.iter().filter(|p| changed.contains_key(*p)) {
            let n = commits_of.entry(file).or_default();
            *n = n.saturating_add(1);
            if paths.len() > MAX_COMMIT_FILES {
                continue;
            }
            for other in paths
                .iter()
                .filter(|p| !changed.contains_key(*p) && !is_lockfile(p))
            {
                let n = together.entry((other, file)).or_default();
                *n = n.saturating_add(1);
            }
        }
    }
    let mut by_path: BTreeMap<&str, Vec<ChangedWith>> = BTreeMap::new();
    for ((other, file), n) in together {
        let commits = commits_of.get(file).copied().unwrap_or(0);
        if n >= MIN_TOGETHER && n.saturating_mul(2) > commits {
            by_path.entry(other).or_default().push(ChangedWith {
                changed_file: file.to_owned(),
                together: n,
                commits,
            });
        }
    }
    let mut found: Vec<CoChanged> = by_path
        .into_iter()
        .map(|(path, mut with)| {
            with.sort_by_key(|w| Reverse(w.together));
            CoChanged {
                path: path.to_owned(),
                with,
            }
        })
        .collect();
    let edited_lines = |file: &CoChanged| {
        file.with.iter().fold(0_u32, |sum, w| {
            sum.saturating_add(changed.get(w.changed_file.as_str()).copied().unwrap_or(0))
        })
    };
    found.sort_by_key(|f| Reverse(edited_lines(f)));
    found
}

/// Measures the blast radius of `diff`. `touching` holds the earlier commits to the changed
/// files, or `None` when git did not give them.
#[must_use]
pub(crate) fn gather_blast_radius(
    repo_root: &Path,
    diff_base: &str,
    head_ref: &str,
    diff: &ParsedDiff,
    touching: Option<&[Commit]>,
    changed: &BTreeMap<&str, u32>,
) -> BlastRadiusArtifact {
    // A name that the head still uses moved to another line; only a name that is gone can break
    // a reader.
    let files_with = |rev: &str, name: &str| {
        git_grep_bounded(repo_root, rev, name, Some(1), &[], MAX_GREP_BYTES)
            .map(|uses| u32::try_from(uses.lines().count()).unwrap_or(u32::MAX))
    };
    let mut removed_names = Vec::new();
    for (name, path) in removed_names_in(diff) {
        if matches!(files_with(head_ref, &name), Ok(0)) {
            let base_files = files_with(diff_base, &name).unwrap_or(0);
            // A number says little alone: it counts when several files agreed on it.
            if base_files >= 2 || !name.starts_with(|c: char| c.is_ascii_digit()) {
                removed_names.push(RemovedName {
                    name,
                    path,
                    base_files,
                });
            }
        }
    }
    BlastRadiusArtifact {
        reach: reach(repo_root, diff_base, diff),
        co_changed: touching.map(|commits| co_changed(commits, changed)),
        surfaces: surfaces(diff),
        platform_files: platform_files(diff),
        removed_names,
    }
}

fn list_areas(areas: &[AreaFiles]) -> String {
    areas
        .iter()
        .map(|a| format!("{} {}", a.area, a.files))
        .collect::<Vec<_>>()
        .join(", ")
}

fn write_reach(out: &mut String, reach: &Reach) {
    if reach.importers.is_empty() {
        return;
    }
    let importers = reach
        .importers
        .iter()
        .fold(0_usize, |n, a| n.saturating_add(a.files));
    let _ = writeln!(
        out,
        "\nImports: {} ({}) import {} of the {} checked. Imports by package name are not counted.",
        count(importers, "unchanged file"),
        list_areas(&reach.importers),
        reach.imported_files,
        count(reach.files_checked, "changed source file")
    );
}

fn write_co_changed(out: &mut String, co_changed: Option<&[CoChanged]>) {
    let Some(found) = co_changed else {
        out.push_str("\nFiles that usually change together: not measured, git gave no history.\n");
        return;
    };
    if found.is_empty() {
        return;
    }
    out.push_str(
        "\nUnchanged files that usually change with a changed file (in more than half, and at least 3, of the earlier commits to it). Check that each needs no change now:\n",
    );
    for file in found {
        let Some(most) = file.with.first() else {
            continue;
        };
        let others = match file.with.len().saturating_sub(1) {
            0 => String::new(),
            n => format!(", and with {}", count(n, "other changed file")),
        };
        let _ = writeln!(
            out,
            "- {} changed with {} in {} of its {} commits{others}",
            file.path, most.changed_file, most.together, most.commits
        );
    }
}

fn write_surfaces(out: &mut String, surfaces: &[Surface]) {
    if surfaces.is_empty() {
        return;
    }
    out.push_str("\nFiles whose effect goes past the code that calls them, by path:\n");
    for s in surfaces {
        let _ = writeln!(out, "- {}: {}", s.kind.label(), s.files.join(", "));
    }
    if surfaces
        .iter()
        .any(|s| s.kind != SurfaceKind::BuildCiRelease)
    {
        out.push_str(
            "A revert of the code does not undo data that the new code already wrote or sent.\n",
        );
    }
}

fn write_platforms(out: &mut String, files: &[PlatformFile]) {
    if files.is_empty() {
        return;
    }
    out.push_str(
        "\nChanged lines that ask which platform the code runs on. Check each platform the product supports, also the ones the tests do not run on:\n",
    );
    for f in files {
        let test = if is_test_path(&f.path) { " (test)" } else { "" };
        let names = if f.platforms.is_empty() {
            String::new()
        } else {
            format!(": {}", f.platforms.join(", "))
        };
        let _ = writeln!(out, "- {}{test}{names}", f.path);
    }
}

fn write_removed_names(out: &mut String, blast: &BlastRadiusArtifact) {
    if !blast.removed_names.is_empty() {
        out.push_str(
            "\nNames (functions, settings, environment variables, ports) that this change removes and that no line at the head uses, by the file that loses them, with the files that held each name at the base. A name that several files held joined those files. Find what each one did, who set or read it, also outside this repository, and what does that job now:\n",
        );
        // The file that loses the most widely held names comes first.
        let mut by_file: BTreeMap<&str, Vec<&RemovedName>> = BTreeMap::new();
        for name in &blast.removed_names {
            by_file.entry(&name.path).or_default().push(name);
        }
        let mut files: Vec<(&str, Vec<&RemovedName>)> = by_file.into_iter().collect();
        for (_, names) in &mut files {
            names.sort_by_key(|n| Reverse(n.base_files));
        }
        files.sort_by_key(|(_, names)| Reverse(names.iter().map(|n| n.base_files).max()));
        for (path, names) in files {
            // The names that reached past the file are listed. The others are counted.
            let (listed, local): (Vec<&RemovedName>, Vec<&RemovedName>) =
                names.into_iter().partition(|n| n.is_shared());
            let mut line: Vec<String> = listed.iter().map(|n| n.label()).collect();
            if !local.is_empty() {
                line.push(format!(
                    "{} that only this file held",
                    count(local.len(), "name")
                ));
            }
            let _ = writeln!(out, "- {path}: {}", line.join(", "));
        }
    }
}

/// Renders the section, or `None` when nothing was found outside the edited lines.
#[must_use]
pub fn render_blast_section(blast: &BlastRadiusArtifact) -> Option<ContextSection> {
    let mut facts = String::new();
    write_removed_names(&mut facts, blast);
    write_platforms(&mut facts, &blast.platform_files);
    write_surfaces(&mut facts, &blast.surfaces);
    write_co_changed(&mut facts, blast.co_changed.as_deref());
    write_reach(&mut facts, &blast.reach);
    (!facts.is_empty()).then(|| {
        ContextSection::new(
            BLAST_RADIUS_SECTION_TITLE,
            format!(
                "How far this change reaches beyond the lines it edits. Use it to choose what to check outside the diff. Nothing here was run.\n{facts}"
            ),
        )
    })
}

#[cfg(test)]
mod tests {
    use triage_git::diff::parse_unified_diff;

    use super::*;
    use crate::git_read::FileLines;

    fn commit(paths: &[&str]) -> Commit {
        Commit {
            sha: "a1".to_owned(),
            author: "Ada".to_owned(),
            author_id: "ada@example.com".to_owned(),
            day: "2026-01-01".to_owned(),
            title: "feat: change".to_owned(),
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
    fn names_surfaces_by_path() {
        for (path, kind) in [
            (
                ".github/workflows/ci.yml",
                Some(SurfaceKind::BuildCiRelease),
            ),
            (
                "apps/desktop/electron-builder.yml",
                Some(SurfaceKind::BuildCiRelease),
            ),
            ("packages/schemas/src/project.ts", Some(SurfaceKind::Schema)),
            ("api/v1/service.proto", Some(SurfaceKind::Schema)),
            (
                "db/migrations/0042_add_owner.py",
                Some(SurfaceKind::Migration),
            ),
            ("packages/schemas/src/project.test.ts", None),
            ("apps/web/src/pages/projects/projects.view.tsx", None),
        ] {
            assert_eq!(surface_kind(path), kind, "{path}");
        }
    }

    #[test]
    fn finds_platform_tests_and_names_that_only_removed_lines_hold() {
        let diff = parse_unified_diff(
            "diff --git a/src/target.ts b/src/target.ts\n\
             --- a/src/target.ts\n\
             +++ b/src/target.ts\n\
             @@ -1,3 +1,3 @@\n\
             -    CLAUDE_CODE_TMPDIR: paths.home,\n\
             -    STATE_FOLDER: paths.state,\n\
             +    STATE_FOLDER: files.state,\n\
             +  if (process.platform === \"linux\") return proc;\n\
             diff --git a/src/target.test.ts b/src/target.test.ts\n\
             --- a/src/target.test.ts\n\
             +++ b/src/target.test.ts\n\
             @@ -1 +1 @@\n\
             -const OLD_TEST_NAME = 1;\n\
             +const onMac = process.platform === \"darwin\" ? test : test.skip;\n",
        );
        assert_eq!(
            removed_names_in(&diff),
            vec![("CLAUDE_CODE_TMPDIR".to_owned(), "src/target.ts".to_owned())]
        );
        let platforms: Vec<(String, Vec<String>)> = platform_files(&diff)
            .into_iter()
            .map(|f| (f.path, f.platforms))
            .collect();
        assert_eq!(
            platforms,
            vec![
                ("src/target.ts".to_owned(), vec!["linux".to_owned()]),
                ("src/target.test.ts".to_owned(), vec!["darwin".to_owned()]),
            ]
        );
    }

    #[test]
    fn lists_an_unchanged_file_that_changed_with_a_changed_file_in_most_commits() {
        let changed = BTreeMap::from([("src/target.ts", 40)]);
        let mut commits = vec![
            commit(&["src/target.ts", "src/session.ts"]),
            commit(&["src/target.ts", "src/session.ts", "src/once.ts"]),
            commit(&["src/target.ts", "src/session.ts"]),
            commit(&["src/target.ts"]),
        ];
        let found = co_changed(&commits, &changed);
        assert_eq!(
            found,
            vec![CoChanged {
                path: "src/session.ts".to_owned(),
                with: vec![ChangedWith {
                    changed_file: "src/target.ts".to_owned(),
                    together: 3,
                    commits: 4
                }]
            }]
        );
        // Two more commits to the file alone: the pair is no longer in more than half.
        commits.extend((0..2).map(|_| commit(&["src/target.ts"])));
        assert_eq!(co_changed(&commits, &changed), Vec::new());
    }
}
