//! Git PR Gather-artifact-to-markdown section renderers feeding [`triage_llm::prefix`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;

use triage_git::artifacts::{ChangedFilesArtifact, DiffArtifact, DocsBundleArtifact};
use triage_git::diff::{DiffFile, FileStatus};
use triage_llm::prefix::{build_shared_prefix, extend_prefix};
use triage_proto::artifact::{ArtifactReader, Audience};
use triage_proto::hooks::StageError;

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

// Use a numbered patch in place of longer Git directions for a local edit.
// Never read files here. Gather may have supplied only a change summary.
fn inline_patch(diff: &DiffArtifact, directions: &str) -> Option<String> {
    let [file] = diff.diff.files.as_slice() else {
        return None;
    };
    let [hunk] = file.hunks.as_slice() else {
        return None;
    };
    if file.status != FileStatus::Modified || hunk.lines.is_empty() {
        return None;
    }
    let mut patch = format!(
        "- `{}` compared against `{}` (read-only).\n- Patch for {} (new lines numbered):\n",
        diff.head_ref,
        diff.base_ref,
        file.display_path()?
    );
    for line in &hunk.lines {
        if patch.len().saturating_add(line.content.len()) >= directions.len() {
            return None;
        }
        match (line.old_line, line.new_line) {
            (_, None) => writeln!(patch, "-  {}", line.content),
            (None, Some(n)) => writeln!(patch, "+{n}: {}", line.content),
            (_, Some(n)) => writeln!(patch, " {n}: {}", line.content),
        }
        .ok()?;
    }
    (patch.len() < directions.len()).then_some(patch)
}

/// Renders all `Audience::Lean` PR sections plus non-empty extra plugin sections,
/// preceded by a dynamic `Workspace Resource Map`.
#[must_use]
pub fn render_lean_sections(
    diff: &DiffArtifact,
    changed_files: &ChangedFilesArtifact,
    extra_lean_sections: &[(String, String)],
) -> Vec<(String, String)> {
    let mut body_sections = Vec::with_capacity(extra_lean_sections.len().saturating_add(2));
    let mut map_headings: Vec<&str> =
        Vec::with_capacity(extra_lean_sections.len().saturating_add(2));

    map_headings.push("Changed Files");
    body_sections.push((
        "Changed Files".to_owned(),
        render_changed_files_body(changed_files, diff),
    ));

    for (heading, body) in extra_lean_sections {
        if !body.trim().is_empty() {
            map_headings.push(heading.as_str());
            body_sections.push((heading.clone(), body.clone()));
        }
    }

    let base = shell_quote(&diff.base_ref);
    let head = shell_quote(&diff.head_ref);
    let directions = format!(
        "- Repository checkout: full read-only git repository at `{}` compared against `{}` (inspect full files, callers, `git log`, `rg`/`grep`, and read-only runtime checks via `shell`).\n\
         - Inspect the patch with `git diff --no-ext-diff --no-textconv --end-of-options {base} {head} --`. Append quoted paths to inspect individual files. For a change summary use the same two revisions with `git diff --stat`. Avoid git show HEAD in a shallow checkout. It can print the entire repository.\n",
        diff.head_ref, diff.base_ref,
    );
    let mut resource_map = inline_patch(diff, &directions).unwrap_or(directions);
    let _ = writeln!(
        resource_map,
        "- Changed files: {}\n- Deterministic sections below: {}",
        changed_files.files.len(),
        map_headings.join(", ")
    );
    let mut sections = Vec::with_capacity(body_sections.len().saturating_add(1));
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
        let _ = writeln!(
            body,
            "### {}: {} (source: {})\n{content}",
            doc.id, doc.title, doc.source
        );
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
        let diff_file = by_path.get(entry.path.as_str()).copied();
        let display_path: Cow<'_, str> = if entry.status == FileStatus::Renamed
            && let Some(file) = diff_file
            && let (Some(old), Some(new)) = (file.old_path.as_deref(), file.new_path.as_deref())
            && old != new
        {
            Cow::Owned(format!("{old} -> {new}"))
        } else {
            Cow::Borrowed(entry.path.as_str())
        };
        let _ = write!(
            out,
            "- [{}] {} (+{}/-{})",
            file_status_label(entry.status),
            display_path,
            entry.additions,
            entry.deletions
        );
        if let Some(file) = diff_file {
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

pub(crate) fn shell_quote(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len().saturating_add(2));
    out.push('\'');
    for ch in arg.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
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
    use triage_git::diff::{ParsedDiff, parse_unified_diff};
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
            "- Deterministic sections below: Changed Files, Dependency Deltas, Code Graph\n"
        ));
        assert!(!lean_a.contains("Blank Plugin"));
        assert!(lean_a.contains("'main' 'feat/timeout' --"));
        assert!(!lean_a.contains("TIMEOUT = 10"));
        assert!(lean_a.contains("- [modified] src/service.py (+3/-2) [hunks: L42-44, L211]\n"));
        assert!(lean_a.contains("- [deleted] src/removed.py (+0/-2)\n"));

        let full_sections = render_full_sections(&docs);
        let full = extend_prefix(&lean_a, &full_sections);
        assert!(full.starts_with(&lean_a));
        assert_eq!(full.as_bytes().get(..lean_a.len()), Some(lean_a.as_bytes()));
        assert!(full.contains(
            "## Linked Context Documents\n### pr-description: Update timeout (source: pull-request)\n# Update timeout\n"
        ));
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
    fn map_includes_renames_and_every_changed_path() {
        let mut entries = Vec::new();
        let mut diff_files = Vec::new();
        entries.push(ChangedFileEntry {
            path: "src/new_name.rs".to_owned(),
            status: FileStatus::Renamed,
            additions: 5,
            deletions: 2,
        });
        diff_files.push(DiffFile {
            old_path: Some("src/old_name.rs".to_owned()),
            new_path: Some("src/new_name.rs".to_owned()),
            status: FileStatus::Renamed,
            additions: 5,
            deletions: 2,
            hunks: Vec::new(),
        });
        for idx in 1..125_usize {
            let path = format!("src/f{idx:03}.rs");
            entries.push(ChangedFileEntry {
                path: path.clone(),
                status: FileStatus::Modified,
                additions: 1,
                deletions: 0,
            });
            diff_files.push(DiffFile {
                old_path: Some(path.clone()),
                new_path: Some(path),
                status: FileStatus::Modified,
                additions: 1,
                deletions: 0,
                hunks: Vec::new(),
            });
        }
        let changed = ChangedFilesArtifact { files: entries };
        let diff = DiffArtifact {
            base_ref: "origin/main".to_owned(),
            head_ref: "feat/huge".to_owned(),
            diff: ParsedDiff { files: diff_files },
        };

        let files_body = render_changed_files_body(&changed, &diff);
        assert_eq!(files_body.lines().count(), changed.files.len());
        assert!(files_body.contains("- [renamed] src/old_name.rs -> src/new_name.rs (+5/-2)"));
        assert!(files_body.contains("src/f124.rs"));
    }
}
