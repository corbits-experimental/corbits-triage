//! Regression surface: the existing behavior a change can break, found without running anything.
//!
//! Four facts that code-only reviews kept missing on this team's history:
//! - a changed file holds a strict schema, so an older or newer reader rejects data it does not
//!   know (saved preferences, export files);
//! - unchanged files import a changed file, so the break lands outside the diff;
//! - the change removes or skips test checks, so the tests no longer guard the old behavior;
//! - a changed file comes back byte for byte as an older version of itself, so a branch built
//!   from a stale copy undoes the merges that changed the file since.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use triage_git::artifacts::{
    ChangedFileDependents, RegressionSurfaceArtifact, StaleFile, StrictSchemaHit, UndonePr,
    WeakenedTest,
};
use triage_git::diff::{DiffFile, DiffLineKind, FileStatus, ParsedDiff, is_lockfile, is_test_path};
use triage_git::git::{git_blob_id, git_file_versions, git_grep_bounded, git_show_bounded};
use triage_proto::artifact::ContextSection;

use crate::history::parse_pr_commit;

pub const REGRESSION_SECTION_TITLE: &str = "Regression Surface";
/// Strict schema markers: each makes a reader reject fields it does not know.
const STRICT_MARKERS: &[&str] = &[
    ".strict()",
    "z.strictObject(",
    "deny_unknown_fields",
    "additionalProperties: false",
    "\"additionalProperties\": false",
    "extra='forbid'",
    "extra=\"forbid\"",
    "DisallowUnknownFields",
    "\"+\": \"reject\"",
    "'+': 'reject'",
    "onUndeclaredKey(\"reject\")",
];
const CHECK_TOKENS: &[&str] = &[
    "expect(", "assert", ".toBe", ".toEqual", ".toMatch", ".toThrow", ".should",
];
const SKIP_TOKENS: &[&str] = &[
    ".skip(",
    "xit(",
    "xdescribe(",
    ".todo(",
    "#[ignore]",
    "@pytest.mark.skip",
    "t.Skip(",
];
const SOURCE_PATHSPECS: &[&str] = &[
    "*.ts", "*.tsx", "*.js", "*.jsx", "*.mjs", "*.cjs", "*.py", "*.rs", "*.go",
];
const IMPORT_TOKENS: &[&str] = &["import", "require(", "from "];
const MAX_FILE_BYTES: usize = 512 * 1024;
const MAX_GREP_BYTES: usize = 256 * 1024;
/// A strict marker opens its object, so edits up to this many lines below it are inside it.
const STRICT_NEAR_LINES: u32 = 40;
/// Older versions of each file compared with the change's version.
const MAX_FILE_VERSIONS: usize = 60;

fn is_source_path(path: &str) -> bool {
    SOURCE_PATHSPECS
        .iter()
        .filter_map(|spec| spec.strip_prefix('*'))
        .any(|ext| path.ends_with(ext))
}

/// The name other files use to import `path`: its file stem, or its folder for an index file.
#[must_use]
pub fn import_stem(path: &str) -> Option<&str> {
    let p = Path::new(path);
    let stem = p.file_stem()?.to_str()?;
    let stem = stem.split('.').next().unwrap_or(stem);
    if matches!(stem, "index" | "__init__") {
        p.parent()?.file_name()?.to_str()
    } else {
        Some(stem)
    }
}

/// The crate that holds a Rust file, by the name of its folder, and the path of the file's module
/// in that crate. The path is empty for `lib.rs`.
fn rust_module(path: &str) -> Option<(String, Vec<&str>)> {
    let (folder, module) = path.strip_suffix(".rs")?.rsplit_once("src/")?;
    let folder = folder.trim_end_matches('/').rsplit('/').next()?;
    let module = module
        .split('/')
        .filter(|part| !matches!(*part, "lib" | "mod"))
        .collect();
    Some((folder.replace('-', "_"), module))
}

/// True when the `use` line in the Rust file `importer` names the module of `target`.
fn uses_module(importer: &str, line: &str, target: &str) -> bool {
    let (Some((home, module)), Some((_, used))) = (rust_module(target), line.split_once("use "))
    else {
        return false;
    };
    let mut names = used
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|name| !name.is_empty());
    let root = names.next().unwrap_or_default();
    let inside = rust_module(importer).is_some_and(|(own, _)| own == home);
    if root == home || (inside && root == "crate" && !module.is_empty()) {
        return module.iter().all(|part| names.any(|name| name == *part));
    }
    // `super` or a module's own name can only mean this file inside its crate.
    inside
        && module.last().is_some_and(|own| {
            root == *own || (matches!(root, "self" | "super") && names.any(|name| name == *own))
        })
}

/// The quoted module spec in an import line, such as `./transfer` in `from './transfer'`.
fn quoted_spec(line: &str) -> Option<&str> {
    let start = line.find(['\'', '"'])?;
    let quote = line.get(start..start.saturating_add(1))?;
    let rest = line.get(start.saturating_add(1)..)?;
    rest.split(quote).next()
}

/// Joins a relative import spec onto the importer's folder and drops `.` and `..` parts.
fn resolve_relative(importer: &str, spec: &str) -> String {
    let mut parts: Vec<&str> = Path::new(importer)
        .parent()
        .and_then(Path::to_str)
        .unwrap_or("")
        .split('/')
        .filter(|p| !p.is_empty())
        .collect();
    for part in spec.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

fn without_extension(path: &str) -> &str {
    let file_start = path.rfind('/').map_or(0, |i| i.saturating_add(1));
    match path.rfind('.') {
        Some(dot) if dot > file_start => path.get(..dot).unwrap_or(path),
        _ => path,
    }
}

/// True when the import `line` in file `importer` loads the changed file `target`.
///
/// Relative JavaScript and TypeScript imports are resolved exactly, and a Rust `use` by crate and
/// module. Other languages fall back to the module name, as in `from pkg.gather import`.
#[must_use]
pub fn imports_file(importer: &str, line: &str, target: &str) -> bool {
    if Path::new(importer)
        .extension()
        .is_some_and(|ext| ext == "rs")
    {
        return uses_module(importer, line, target);
    }
    if !IMPORT_TOKENS.iter().any(|t| line.contains(t)) {
        return false;
    }
    if let Some(spec) = quoted_spec(line).filter(|s| s.starts_with('.')) {
        let resolved = resolve_relative(importer, spec);
        let resolved = without_extension(&resolved);
        let target_path = Path::new(target);
        // `./folder` loads `folder/index.ts`.
        let is_index = target_path
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s == "index");
        let parent = target_path.parent().and_then(Path::to_str);
        return resolved == without_extension(target) || (is_index && parent == Some(resolved));
    }
    let is_js = [".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"]
        .iter()
        .any(|ext| importer.ends_with(ext));
    if is_js {
        return false;
    }
    import_stem(target).is_some_and(|stem| {
        [format!(".{stem} import"), format!("import {stem}")]
            .iter()
            .any(|needle| line.contains(needle.as_str()))
    })
}

fn is_story_path(path: &str) -> bool {
    path.contains(".stories.") || path.contains(".story.")
}

pub(crate) fn file_path(file: &DiffFile) -> Option<&str> {
    file.new_path.as_deref().or(file.old_path.as_deref())
}

fn count_lines(file: &DiffFile, kind: DiffLineKind, tokens: &[&str]) -> u32 {
    let n = file
        .hunks
        .iter()
        .flat_map(|h| h.lines.iter())
        .filter(|l| l.kind == kind && tokens.iter().any(|t| l.content.contains(t)))
        .count();
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Test files where this change removes more checks than it adds, deletes the file, or adds a
/// skip.
#[must_use]
pub fn weakened_tests(diff: &ParsedDiff) -> Vec<WeakenedTest> {
    diff.files
        .iter()
        .filter_map(|file| {
            let path = file_path(file)?;
            if !is_test_path(path) {
                return None;
            }
            let deleted_file = file.status == FileStatus::Deleted;
            let removed_checks = count_lines(file, DiffLineKind::Deleted, CHECK_TOKENS);
            let added_checks = count_lines(file, DiffLineKind::Added, CHECK_TOKENS);
            let skips: Vec<String> = file
                .hunks
                .iter()
                .flat_map(|h| h.lines.iter())
                .filter(|l| {
                    l.kind == DiffLineKind::Added
                        && SKIP_TOKENS.iter().any(|t| l.content.contains(t))
                })
                .map(|l| l.content.trim().chars().take(120).collect())
                .collect();
            let weakened = deleted_file || removed_checks > added_checks || !skips.is_empty();
            weakened.then(|| WeakenedTest {
                path: path.to_owned(),
                deleted_file,
                removed_checks,
                added_checks,
                skips,
            })
        })
        .collect()
}

fn strict_hits_in(path: &str, content: &str) -> Vec<StrictSchemaHit> {
    content
        .lines()
        .zip(1_u32..)
        .filter(|(line, _)| STRICT_MARKERS.iter().any(|m| line.contains(m)))
        .map(|(_, line)| StrictSchemaHit {
            path: path.to_owned(),
            line,
        })
        .collect()
}

/// True when `line` (in the base file) lies within the edited object: no more than
/// [`STRICT_NEAR_LINES`] lines before an edited base line, or a few lines after one.
fn near_an_edit(file: &DiffFile, line: u32) -> bool {
    file.hunks.iter().any(|h| {
        h.lines
            .iter()
            .filter(|l| l.kind != DiffLineKind::Context)
            .filter_map(|l| l.old_line.or(Some(h.old_start)))
            .any(|edited| {
                line <= edited.saturating_add(3) && edited <= line.saturating_add(STRICT_NEAR_LINES)
            })
    })
}

/// The unchanged source files that import the changed file `path`, tests and stories left out.
pub(crate) fn importers_of(
    repo_root: &Path,
    diff_base: &str,
    path: &str,
    changed: &BTreeSet<&str>,
) -> BTreeSet<String> {
    let word = match rust_module(path) {
        Some((home, module)) => Some(module.last().map_or(home, ToString::to_string)),
        None => import_stem(path).map(str::to_owned),
    };
    let Some(word) = word.filter(|word| word.len() >= 3) else {
        return BTreeSet::new();
    };
    let Ok(out) = git_grep_bounded(
        repo_root,
        diff_base,
        &word,
        Some(3),
        SOURCE_PATHSPECS,
        MAX_GREP_BYTES,
    ) else {
        return BTreeSet::new();
    };
    out.lines()
        .filter_map(|line| {
            // `<rev>:<path>:<line>:<content>`
            let mut parts = line.splitn(4, ':');
            let (_, file, _, content) =
                (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
            (file != path
                && !changed.contains(file)
                && !is_test_path(file)
                && !is_story_path(file)
                && imports_file(file, content, path))
            .then(|| file.to_owned())
        })
        .collect()
}

fn dependents_of(
    repo_root: &Path,
    diff_base: &str,
    path: &str,
    changed: &BTreeSet<&str>,
) -> Option<ChangedFileDependents> {
    let importers = importers_of(repo_root, diff_base, path, changed);
    if importers.is_empty() {
        return None;
    }
    Some(ChangedFileDependents {
        path: path.to_owned(),
        importers: importers.into_iter().collect(),
    })
}

/// The older version of `path` that `head_ref` brings back, and the merged pull requests whose
/// changes to the file it undoes. `None` when the file is new to the change, unchanged, or no
/// older version matches, or when the undone history holds no pull request.
fn stale_copy_of(
    repo_root: &Path,
    diff_base: &str,
    head_ref: &str,
    path: &str,
) -> Option<StaleFile> {
    let head_blob = git_blob_id(repo_root, head_ref, path).ok()?;
    let versions = git_file_versions(repo_root, diff_base, path, MAX_FILE_VERSIONS).ok()?;
    let (current, older) = versions.split_first()?;
    if current.blob == head_blob {
        return None;
    }
    let back_to = older.iter().position(|v| v.blob == head_blob)?;
    let matched = older.get(back_to)?;
    let mut undone: Vec<UndonePr> = Vec::new();
    // The current version and every version after the matched one: the work the change undoes.
    for v in std::iter::once(current).chain(older.iter().take(back_to)) {
        if let (Some(number), title) = parse_pr_commit(&v.subject, &v.body)
            && !undone.iter().any(|u| u.number == number)
        {
            undone.push(UndonePr { number, title });
        }
    }
    if undone.is_empty() {
        return None;
    }
    let same_as = matched.sha.chars().take(9).collect();
    Some(StaleFile {
        path: path.to_owned(),
        same_as,
        undone,
    })
}

/// The source files that were on the base and that `diff` changes, tests left out, the file
/// that loses the most lines first: those carry the most risk to old behavior.
pub(crate) fn existing_source_files(diff: &ParsedDiff) -> Vec<&DiffFile> {
    let mut existing: Vec<&DiffFile> = diff
        .files
        .iter()
        .filter(|f| f.status != FileStatus::Added)
        .filter(|f| file_path(f).is_some_and(|p| is_source_path(p) && !is_test_path(p)))
        .collect();
    existing.sort_by_key(|f| std::cmp::Reverse(f.deletions));
    existing
}

/// Builds the regression surface of `diff` against `diff_base`. Git failures leave parts empty.
#[must_use]
pub fn gather_regression_surface(
    repo_root: &Path,
    diff_base: &str,
    head_ref: &str,
    diff: &ParsedDiff,
) -> RegressionSurfaceArtifact {
    let changed: BTreeSet<&str> = diff.files.iter().filter_map(file_path).collect();
    let existing = existing_source_files(diff);

    let strict_schemas: Vec<StrictSchemaHit> = existing
        .iter()
        .filter_map(|f| {
            let old = f.old_path.as_deref().or(f.new_path.as_deref())?;
            let content = git_show_bounded(repo_root, diff_base, old, MAX_FILE_BYTES).ok()?;
            let mut hits = strict_hits_in(old, &content);
            hits.retain(|h| near_an_edit(f, h.line));
            Some(hits)
        })
        .flatten()
        .collect();

    let dependents = existing
        .iter()
        .filter_map(|f| file_path(f))
        .filter_map(|p| dependents_of(repo_root, diff_base, p, &changed))
        .collect();

    let mut modified: Vec<&DiffFile> = diff
        .files
        .iter()
        .filter(|f| f.status == FileStatus::Modified)
        .filter(|f| file_path(f).is_some_and(|p| !is_lockfile(p)))
        .collect();
    modified.sort_by_key(|f| std::cmp::Reverse(f.additions.saturating_add(f.deletions)));
    let stale_files = modified
        .iter()
        .filter_map(|f| stale_copy_of(repo_root, diff_base, head_ref, file_path(f)?))
        .collect();

    RegressionSurfaceArtifact {
        strict_schemas,
        dependents,
        weakened_tests: weakened_tests(diff),
        stale_files,
    }
}

/// Renders the section, or `None` when the surface is empty.
#[must_use]
pub fn render_regression_section(surface: &RegressionSurfaceArtifact) -> Option<ContextSection> {
    if surface.strict_schemas.is_empty()
        && surface.dependents.is_empty()
        && surface.weakened_tests.is_empty()
        && surface.stale_files.is_empty()
    {
        return None;
    }
    let mut out = String::from(
        "Existing behavior this change can break. For each item, find what the base branch does and check that this change keeps it. Report a break as `product_risk` with the old and new behavior.\n",
    );
    if !surface.strict_schemas.is_empty() {
        out.push_str(
            "\nStrict schemas in changed files. A reader on another version rejects fields it does not know, so check old readers of new data and new readers of old data (saved settings, exports, messages):\n",
        );
        let mut by_file: Vec<(&str, Vec<String>)> = Vec::new();
        for h in &surface.strict_schemas {
            match by_file.iter_mut().find(|(path, _)| *path == h.path) {
                Some((_, lines)) => lines.push(h.line.to_string()),
                None => by_file.push((&h.path, vec![h.line.to_string()])),
            }
        }
        for (path, lines) in by_file {
            let _ = writeln!(
                out,
                "- {path}: strict objects at lines {}",
                lines.join(", ")
            );
        }
    }
    if !surface.dependents.is_empty() {
        out.push_str("\nUnchanged files that import a changed file:\n");
        for d in &surface.dependents {
            let _ = writeln!(out, "- {} <- {}", d.path, d.importers.join(", "));
        }
    }
    if !surface.weakened_tests.is_empty() {
        out.push_str(
            "\nTests this change weakens. Check that the old behavior they guarded is still guarded:\n",
        );
        for t in &surface.weakened_tests {
            if t.deleted_file {
                let _ = writeln!(out, "- {}: test file deleted", t.path);
                continue;
            }
            let mut parts = Vec::new();
            if t.removed_checks > t.added_checks {
                parts.push(format!(
                    "{} check lines removed, {} added",
                    t.removed_checks, t.added_checks
                ));
            }
            for s in &t.skips {
                parts.push(format!("skip added: `{s}`"));
            }
            let _ = writeln!(out, "- {}: {}", t.path, parts.join("; "));
        }
    }
    if !surface.stale_files.is_empty() {
        out.push_str(
            "\nFiles this change sets back, byte for byte, to an older version on the base branch. The merged pull requests listed changed the file since, and this change undoes their work in it. Unless the PR title or body says it means to undo them, report each as `product_risk` that names what those pull requests did and what is lost:\n",
        );
        for f in &surface.stale_files {
            let prs: Vec<String> = f
                .undone
                .iter()
                .map(|u| format!("#{} ({})", u.number, u.title))
                .collect();
            let _ = writeln!(
                out,
                "- {}: same as at {}; undoes {}",
                f.path,
                f.same_as,
                prs.join(", ")
            );
        }
    }
    Some(ContextSection::new(REGRESSION_SECTION_TITLE, out))
}

#[cfg(test)]
mod tests {
    use triage_git::diff::parse_unified_diff;

    use super::*;

    #[test]
    fn finds_import_stems() {
        assert_eq!(
            import_stem("apps/server/src/projects/transfer.ts"),
            Some("transfer")
        );
        assert_eq!(import_stem("packages/schemas/src/index.ts"), Some("src"));
        assert_eq!(import_stem("crates/a/src/gather.rs"), Some("gather"));
    }

    #[test]
    fn resolves_relative_imports_exactly() {
        let target = "apps/server/src/projects/transfer.ts";
        assert!(imports_file(
            "apps/server/src/projects/routes.ts",
            "import { readExport } from './transfer';",
            target
        ));
        assert!(imports_file(
            "apps/server/src/app.ts",
            "import { x } from \"./projects/transfer.js\";",
            target
        ));
        // Same file name in another app is not an importer.
        assert!(!imports_file(
            "apps/web/src/App.tsx",
            "import { list } from './api/transfer';",
            target
        ));
        assert!(!imports_file(
            "apps/server/src/projects/routes.ts",
            "// we transfer the file here",
            target
        ));
        assert!(imports_file(
            "crates/a/src/lib.rs",
            "use crate::gather::run;",
            "crates/a/src/gather.rs"
        ));
        // A crate is used by its own name, and its modules by their own path.
        let imports = |line| {
            [
                "crates/plugin-git/src/lib.rs",
                "crates/plugin-git/src/size.rs",
            ]
            .map(|target| imports_file("crates/cli/src/main.rs", line, target))
        };
        assert_eq!(imports("use plugin_git::size::Rank;"), [true, true]);
        assert_eq!(imports("use plugin_git::Pack;"), [true, false]);
        assert_eq!(imports("mod size;"), [false, false]);
        assert_eq!(imports("use crate::size::Rank;"), [false, false]);
    }

    #[test]
    fn flags_tests_that_lose_checks_or_gain_skips() -> Result<(), String> {
        let diff = parse_unified_diff(
            "diff --git a/src/a.test.ts b/src/a.test.ts\n\
             --- a/src/a.test.ts\n\
             +++ b/src/a.test.ts\n\
             @@ -1,4 +1,3 @@\n\
             -  expect(read(old)).toEqual(prefs);\n\
             -  expect(read(bad)).toThrow();\n\
             +  it.skip('reads old data', () => {});\n\
             +  expect(1).toBe(1);\n\
             diff --git a/src/a.ts b/src/a.ts\n\
             --- a/src/a.ts\n\
             +++ b/src/a.ts\n\
             @@ -1 +1 @@\n\
             -export const a = 1;\n\
             +export const a = 2;\n",
        );
        let weak = weakened_tests(&diff);
        assert_eq!(weak.len(), 1);
        let t = weak.first().ok_or("expected one weakened test")?;
        assert_eq!(t.path, "src/a.test.ts");
        assert_eq!((t.removed_checks, t.added_checks), (2, 1));
        assert_eq!(
            t.skips,
            vec!["it.skip('reads old data', () => {});".to_owned()]
        );
        Ok(())
    }

    #[test]
    fn finds_strict_markers_with_line_numbers() {
        let hits = strict_hits_in(
            "packages/schemas/src/settings.ts",
            "import { z } from 'zod';\nexport const Prefs = z.object({ a: z.string() }).strict();\n",
        );
        assert_eq!(
            hits,
            vec![StrictSchemaHit {
                path: "packages/schemas/src/settings.ts".to_owned(),
                line: 2,
            }]
        );
    }
}
