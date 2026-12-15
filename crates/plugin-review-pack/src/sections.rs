//! Git PR Gather-artifact-to-markdown section renderers feeding [`triage_llm::prefix`].

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use triage_git::artifacts::{ChangedFilesArtifact, DiffArtifact, DocsBundleArtifact};
use triage_git::diff::{DiffFile, DiffLineKind, FileStatus};
use triage_llm::prefix::{build_shared_prefix, extend_prefix};
use triage_proto::artifact::{ArtifactReader, Audience};
use triage_proto::hooks::StageError;

/// Maximum byte size of the inlined unified diff before lower-priority files
/// are deferred to on-demand `git diff` inspection.
pub const MAX_INLINED_DIFF_BYTES: usize = 128 * 1024;
const MAX_OMITTED_SUMMARY_FILES: usize = 200;

/// Builds the shared `Audience::Lean` system prompt prefix from `system_base`, `diff`,
/// and lean gathered artifacts.
///
/// # Errors
/// Returns [`StageError`] if required lean artifacts cannot be read.
pub fn build_lean_system_prompt(
    system_base: &str,
    diff: &DiffArtifact,
    artifacts: ArtifactReader<'_>,
) -> Result<String, StageError> {
    let changed_files = artifacts.get_required::<ChangedFilesArtifact>()?;
    let extra_lean: Vec<(String, String)> = artifacts
        .context_sections_for(Audience::Lean)
        .into_iter()
        .map(|s| (s.heading, s.body))
        .collect();
    let lean_sections = render_lean_sections(diff, &changed_files.payload, &extra_lean);
    Ok(build_shared_prefix(system_base, &lean_sections))
}

/// Builds the `Audience::Full` system prompt by extending [`build_lean_system_prompt`]
/// with linked documents and full-audience context sections.
///
/// # Errors
/// Returns [`StageError`] if required artifacts or optional full-audience documents fail decoding.
pub fn build_full_system_prompt(
    system_base: &str,
    diff: &DiffArtifact,
    artifacts: ArtifactReader<'_>,
) -> Result<String, StageError> {
    let lean_prefix = build_lean_system_prompt(system_base, diff, artifacts)?;
    let mut full_sections = artifacts
        .get::<DocsBundleArtifact>()?
        .map_or_else(Vec::new, |r| render_full_sections(&r.payload));
    full_sections.extend(
        artifacts
            .context_sections_for(Audience::Full)
            .into_iter()
            .map(|s| (s.heading, s.body)),
    );
    if full_sections.is_empty() {
        return Ok(lean_prefix);
    }
    Ok(extend_prefix(&lean_prefix, &full_sections))
}

/// Renders all `Audience::Lean` PR sections plus non-empty extra plugin sections,
/// preceded by a dynamic `Workspace Resource Map`.
#[must_use]
pub fn render_lean_sections(
    diff: &DiffArtifact,
    changed_files: &ChangedFilesArtifact,
    extra_lean_sections: &[(String, String)],
) -> Vec<(String, String)> {
    let mut body_sections = Vec::with_capacity(2 + extra_lean_sections.len());
    let mut map_headings: Vec<&str> = Vec::with_capacity(2 + extra_lean_sections.len());

    map_headings.push("Changed Files");
    body_sections.push((
        "Changed Files".to_owned(),
        render_changed_files_body(changed_files, diff),
    ));

    map_headings.push("Unified Diff");
    body_sections.push((
        format!("Unified Diff ({} -> {})", diff.base_ref, diff.head_ref),
        render_diff_body(diff),
    ));

    for (heading, body) in extra_lean_sections {
        if !body.trim().is_empty() {
            map_headings.push(heading.as_str());
            body_sections.push((heading.clone(), body.clone()));
        }
    }

    let resource_map = format!(
        "- Repository checkout: full read-only git repository at `{}` compared against `{}` (inspect full files, callers, `git log`, `git show`, `rg`/`grep`, and read-only runtime checks via `shell`).\n\
         - Changed files: {}\n\
         - Deterministic sections below: {}\n",
        diff.head_ref,
        diff.base_ref,
        changed_files.files.len(),
        map_headings.join(", ")
    );
    let mut sections = Vec::with_capacity(1 + body_sections.len());
    sections.push(("Workspace Resource Map".to_owned(), resource_map));
    sections.extend(body_sections);
    sections
}

/// Renders `Audience::Full` linked context documents into `(heading, body)` sections
/// suitable for [`triage_llm::prefix::extend_prefix`].
#[must_use]
pub fn render_full_sections(docs_bundle: &DocsBundleArtifact) -> Vec<(String, String)> {
    if docs_bundle.docs.is_empty() {
        return Vec::new();
    }
    let mut body = String::new();
    for (idx, doc) in docs_bundle.docs.iter().enumerate() {
        if idx > 0 {
            body.push('\n');
        }
        let content = doc.content.trim_end_matches('\n');
        if content.trim_start().starts_with('#') {
            let _ = writeln!(body, "{content}");
        } else {
            let _ = writeln!(
                body,
                "### {}: {} (source: {})\n{content}",
                doc.id, doc.title, doc.source
            );
        }
    }
    vec![("Linked Context Documents".to_owned(), body)]
}

fn render_changed_files_body(changed_files: &ChangedFilesArtifact, diff: &DiffArtifact) -> String {
    if changed_files.files.is_empty() {
        return "- (none)\n".to_owned();
    }
    let mut by_path: HashMap<&str, &DiffFile> = HashMap::with_capacity(diff.diff.files.len());
    for file in &diff.diff.files {
        if let Some(d) = file.display_path() {
            by_path.entry(d).or_insert(file);
        }
        if let Some(o) = file.old_path.as_deref() {
            by_path.entry(o).or_insert(file);
        }
    }
    let mut out = String::new();
    for entry in &changed_files.files {
        let _ = write!(
            out,
            "- [{}] {} (+{}/-{})",
            file_status_label(entry.status),
            entry.path,
            entry.additions,
            entry.deletions
        );
        if let Some(file) = by_path.get(entry.path.as_str()) {
            let ranges: Vec<String> = file
                .hunks
                .iter()
                .filter_map(|h| {
                    let (s, e) = h.new_line_range()?;
                    Some(if s == e {
                        format!("L{s}")
                    } else {
                        format!("L{s}-{e}")
                    })
                })
                .collect();
            if !ranges.is_empty() {
                let _ = write!(out, " [hunks: {}]", ranges.join(", "));
            }
        }
        out.push('\n');
    }
    out
}

fn render_diff_body(diff: &DiffArtifact) -> String {
    if diff.diff.files.is_empty() {
        return "(empty diff)\n".to_owned();
    }
    let mut out = String::new();
    let mut overflowed = false;
    for (idx, file) in diff.diff.files.iter().enumerate() {
        if min_diff_file_bytes(file) > MAX_INLINED_DIFF_BYTES.saturating_sub(out.len()) {
            overflowed = true;
            break;
        }
        if idx > 0 {
            out.push('\n');
        }
        write_diff_file(&mut out, file);
        if out.len() > MAX_INLINED_DIFF_BYTES {
            overflowed = true;
            break;
        }
    }
    if !overflowed {
        return out;
    }
    render_budgeted_diff_body(diff)
}

fn render_budgeted_diff_body(diff: &DiffArtifact) -> String {
    let mut ranked: Vec<(u8, usize, usize, &DiffFile)> = diff
        .diff
        .files
        .iter()
        .enumerate()
        .map(|(idx, file)| (diff_file_tier(file), min_diff_file_bytes(file), idx, file))
        .collect();
    ranked.sort_unstable_by_key(|&(tier, min_bytes, idx, _)| (tier, min_bytes, idx));

    let mut remaining = MAX_INLINED_DIFF_BYTES;
    let mut inlined: Vec<(usize, String)> = Vec::new();
    let mut omitted: Vec<&DiffFile> = Vec::new();
    for (_, min_bytes, idx, file) in ranked {
        let sep = usize::from(!inlined.is_empty());
        if min_bytes.saturating_add(sep) > remaining {
            omitted.push(file);
            continue;
        }
        let mut block = String::new();
        write_diff_file(&mut block, file);
        let needed = block.len().saturating_add(sep);
        if needed <= remaining {
            remaining = remaining.saturating_sub(needed);
            inlined.push((idx, block));
        } else {
            omitted.push(file);
        }
    }
    inlined.sort_unstable_by_key(|(idx, _)| *idx);

    let mut out = String::new();
    for (pos, (_, block)) in inlined.into_iter().enumerate() {
        if pos > 0 {
            out.push('\n');
        }
        out.push_str(&block);
    }
    if !omitted.is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = writeln!(
            out,
            "### Omitted Diffs (inspect via git diff {}..{} -- <path>)",
            diff.base_ref, diff.head_ref
        );
        for file in omitted.iter().take(MAX_OMITTED_SUMMARY_FILES) {
            let _ = writeln!(
                out,
                "- {} (+{}/-{})",
                file.display_path().unwrap_or("<unknown>"),
                file.additions,
                file.deletions
            );
        }
        let extra = omitted.len().saturating_sub(MAX_OMITTED_SUMMARY_FILES);
        if extra > 0 {
            let _ = writeln!(
                out,
                "- ... and {extra} more files; run git diff --stat {}..{}",
                diff.base_ref, diff.head_ref
            );
        }
    }
    out
}

fn write_diff_file(out: &mut String, file: &DiffFile) {
    let _ = writeln!(
        out,
        "### File: {} ({}, +{}/-{})",
        file.display_path().unwrap_or("<unknown>"),
        file_status_label(file.status),
        file.additions,
        file.deletions
    );
    for h in &file.hunks {
        let _ = writeln!(
            out,
            "@@ -{},{} +{},{} @@",
            h.old_start, h.old_count, h.new_start, h.new_count
        );
        for line in &h.lines {
            let marker = match line.kind {
                DiffLineKind::Context => ' ',
                DiffLineKind::Added => '+',
                DiffLineKind::Deleted => '-',
            };
            let _ = writeln!(out, "{marker}{}", line.content);
        }
    }
}

fn min_diff_file_bytes(file: &DiffFile) -> usize {
    file.hunks
        .iter()
        .flat_map(|h| h.lines.iter())
        .fold(0usize, |acc, line| {
            acc.saturating_add(line.content.len()).saturating_add(2)
        })
}

fn diff_file_tier(file: &DiffFile) -> u8 {
    let path = file.display_path().unwrap_or("");
    let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
    let is_tier2 = dir
        .split('/')
        .any(|s| matches!(s, "vendor" | "node_modules" | "generated"))
        || Path::new(name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
        || matches!(
            name,
            "package-lock.json" | "pnpm-lock.yaml" | "bun.lockb" | "go.sum"
        )
        || name.ends_with(".min.js")
        || name.ends_with(".min.css")
        || name.ends_with(".pb.go")
        || name.ends_with(".gen.go")
        || name.ends_with(".generated.ts");
    if is_tier2 {
        return 2;
    }
    let is_tier1 = file.status == FileStatus::Deleted
        || dir.split('/').any(|s| {
            matches!(
                s,
                "test"
                    | "tests"
                    | "__tests__"
                    | "__snapshots__"
                    | "fixtures"
                    | "testdata"
                    | "snapshots"
            )
        })
        || name.starts_with("test_")
        || Path::new(name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("snap"))
        || name.contains(".test.")
        || name.contains(".spec.")
        || name.contains("_test.");
    u8::from(is_tier1)
}

const fn file_status_label(status: FileStatus) -> &'static str {
    match status {
        FileStatus::Added => "added",
        FileStatus::Modified => "modified",
        FileStatus::Deleted => "deleted",
        FileStatus::Renamed => "renamed",
    }
}

#[cfg(test)]
mod tests {
    use triage_git::artifacts::ChangedFileEntry;
    use triage_git::diff::{DiffHunk, DiffLine, ParsedDiff, parse_unified_diff};
    use triage_git::domain::LinkedDoc;
    use triage_llm::prefix::{build_shared_prefix, extend_prefix};

    use super::*;

    fn sample_artifacts() -> (DiffArtifact, ChangedFilesArtifact, DocsBundleArtifact) {
        let raw_diff = "\
diff --git a/src/service.py b/src/service.py
--- a/src/service.py
+++ a/src/service.py
@@ -42,2 +42,3 @@
 def load():
-    return None
+    return {}
+    # note
@@ -210,1 +211,1 @@
-TIMEOUT = 5
+TIMEOUT = 10
diff --git a/src/removed.py b/src/removed.py
--- a/src/removed.py
+++ /dev/null
@@ -1,2 +0,0 @@
-old = 1
-legacy = 2
";
        let diff = DiffArtifact {
            base_ref: "main".to_owned(),
            head_ref: "feat/timeout".to_owned(),
            diff: parse_unified_diff(raw_diff),
        };
        let changed_files = ChangedFilesArtifact {
            files: vec![
                ChangedFileEntry {
                    path: "src/service.py".to_owned(),
                    status: FileStatus::Modified,
                    additions: 3,
                    deletions: 2,
                },
                ChangedFileEntry {
                    path: "src/removed.py".to_owned(),
                    status: FileStatus::Deleted,
                    additions: 0,
                    deletions: 2,
                },
            ],
        };
        let docs = DocsBundleArtifact {
            docs: vec![
                LinkedDoc {
                    id: "pr-description".to_owned(),
                    title: "Update timeout".to_owned(),
                    source: "pull-request".to_owned(),
                    content: "# Update timeout\n\nKeep service timeouts bounded.".to_owned(),
                },
                LinkedDoc {
                    id: "ADR-014".to_owned(),
                    title: "Service timeouts".to_owned(),
                    source: "linear".to_owned(),
                    content: "Timeouts must remain bounded.".to_owned(),
                },
            ],
        };
        (diff, changed_files, docs)
    }

    #[test]
    fn resource_map_lists_dynamic_l2_sections_and_preserves_nested_kv_prefix()
    -> Result<(), Box<dyn std::error::Error>> {
        let (diff, changed_files, docs) = sample_artifacts();

        let extra_sections = vec![
            (
                "Dependency Deltas".to_owned(),
                "| cargo | serde | 1.0 |\n".to_owned(),
            ),
            ("Blank Plugin".to_owned(), "   \n ".to_owned()),
            (
                "Code Graph".to_owned(),
                "Languages loaded: python\n".to_owned(),
            ),
        ];

        let lean_sections = render_lean_sections(&diff, &changed_files, &extra_sections);
        let lean_a = build_shared_prefix("Base system prompt.", &lean_sections);
        let lean_b = build_shared_prefix("Base system prompt.", &lean_sections);
        assert_eq!(lean_a, lean_b);

        let map_pos = lean_a
            .find("## Workspace Resource Map")
            .ok_or("missing resource map")?;
        let files_pos = lean_a
            .find("## Changed Files")
            .ok_or("missing changed files")?;
        assert!(map_pos < files_pos);
        assert!(lean_a.contains("at `feat/timeout` compared against `main`"));
        assert!(lean_a.contains("- Changed files: 2\n"));
        assert!(lean_a.contains(
            "- Deterministic sections below: Changed Files, Unified Diff, Dependency Deltas, Code Graph\n"
        ));
        assert!(!lean_a.contains("Blank Plugin"));
        assert!(lean_a.contains("- [modified] src/service.py (+3/-2) [hunks: L42-44, L211]\n"));
        assert!(lean_a.contains("- [deleted] src/removed.py (+0/-2)\n"));

        let full_sections = render_full_sections(&docs);
        let full = extend_prefix(&lean_a, &full_sections);
        assert!(full.starts_with(&lean_a));
        assert_eq!(full.as_bytes().get(..lean_a.len()), Some(lean_a.as_bytes()));
        assert!(full.contains("## Linked Context Documents\n# Update timeout\n"));
        assert!(!full.contains("### pr-description: Update timeout"));
        assert!(full.contains(
            "### ADR-014: Service timeouts (source: linear)\nTimeouts must remain bounded."
        ));

        let empty_full = extend_prefix(
            &lean_a,
            &render_full_sections(&DocsBundleArtifact::default()),
        );
        assert_eq!(empty_full, lean_a);
        Ok(())
    }

    #[test]
    fn small_diff_renders_verbatim_without_omission_banner() {
        let (diff, _, _) = sample_artifacts();
        let rendered = render_diff_body(&diff);
        let expected = "\
### File: a/src/service.py (modified, +3/-2)
@@ -42,2 +42,3 @@
 def load():
-    return None
+    return {}
+    # note
@@ -210,1 +211,1 @@
-TIMEOUT = 5
+TIMEOUT = 10

### File: src/removed.py (deleted, +0/-2)
@@ -1,2 +0,0 @@
-old = 1
-legacy = 2
";
        assert_eq!(rendered, expected);
        assert!(!rendered.contains("### Omitted Diffs"));
    }

    fn deleted_diff_file(path: String, line_count: u32, payload: &str) -> DiffFile {
        let lines = (1..=line_count)
            .map(|n| DiffLine {
                kind: DiffLineKind::Deleted,
                old_line: Some(n),
                new_line: None,
                content: format!("{payload}_{n:04}"),
            })
            .collect();
        DiffFile {
            old_path: Some(path),
            new_path: None,
            status: FileStatus::Deleted,
            additions: 0,
            deletions: line_count,
            hunks: vec![DiffHunk {
                old_start: 1,
                old_count: line_count,
                new_start: 0,
                new_count: 0,
                lines,
            }],
        }
    }

    #[test]
    fn oversized_diff_prioritizes_source_hunks_and_bounds_omitted_summary() {
        let mut files = vec![deleted_diff_file(
            "vendor/big_bundle.go".to_owned(),
            4_000,
            &"x".repeat(64),
        )];
        let vendor_line = "v".repeat(64);
        for idx in 0..280_u32 {
            files.push(deleted_diff_file(
                format!("vendor/pkg/mod_{idx:03}.go"),
                60,
                &vendor_line,
            ));
        }
        files.extend(
            parse_unified_diff(
                "\
diff --git a/tests/app_test.rs b/tests/app_test.rs
--- a/tests/app_test.rs
+++ b/tests/app_test.rs
@@ -1,1 +1,2 @@
 fn check() {}
+assert!(bounded());
diff --git a/src/app.rs b/src/app.rs
--- a/src/app.rs
+++ b/src/app.rs
@@ -10,1 +10,1 @@
-let bounded = false;
+let bounded = true;
",
            )
            .files,
        );

        let diff = DiffArtifact {
            base_ref: "main".to_owned(),
            head_ref: "feat/drop-vendor".to_owned(),
            diff: ParsedDiff { files },
        };
        let rendered = render_diff_body(&diff);

        assert!(rendered.contains("### File: src/app.rs (modified, +1/-1)\n"));
        assert!(rendered.contains("+let bounded = true;\n"));
        assert!(rendered.contains("### File: tests/app_test.rs (modified, +1/-0)\n"));
        assert!(!rendered.contains("### File: vendor/big_bundle.go"));
        assert!(rendered.contains(
            "### Omitted Diffs (inspect via git diff main..feat/drop-vendor -- <path>)\n"
        ));
        assert!(rendered.contains("- vendor/pkg/mod_"));
        assert!(rendered.contains("more files; run git diff --stat main..feat/drop-vendor\n"));
        assert!(rendered.len() <= MAX_INLINED_DIFF_BYTES + 32 * 1024);
    }
}
