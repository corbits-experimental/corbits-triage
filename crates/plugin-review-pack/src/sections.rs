//! Git PR Gather-artifact-to-markdown section renderers feeding [`triage_llm::prefix`].

use std::collections::HashMap;
use std::fmt::Write as _;

use triage_git::artifacts::{
    ChangedFilesArtifact, DiffArtifact, DocsBundleArtifact, FactsArtifact, FlowchartArtifact,
    RegressionsArtifact,
};
use triage_git::diff::{DiffFile, DiffLineKind, FileStatus};

/// Renders all `Audience::Lean` PR sections plus non-empty extra plugin sections,
/// preceded by a dynamic `Workspace Resource Map`.
#[must_use]
pub fn render_lean_sections(
    diff: &DiffArtifact,
    changed_files: &ChangedFilesArtifact,
    regressions: Option<&RegressionsArtifact>,
    facts: Option<&FactsArtifact>,
    flowchart: Option<&FlowchartArtifact>,
    extra_lean_sections: &[(String, String)],
) -> Vec<(String, String)> {
    let mut body_sections = Vec::with_capacity(5 + extra_lean_sections.len());
    let mut map_headings: Vec<&str> = Vec::with_capacity(5 + extra_lean_sections.len());

    if let Some(a) = facts.filter(|f| !f.facts.is_empty()) {
        map_headings.push("Pull Request Facts");
        let body = a.facts.iter().fold(String::new(), |mut out, f| {
            let _ = writeln!(out, "- {}: {}", f.key, f.value);
            out
        });
        body_sections.push(("Pull Request Facts".to_owned(), body));
    }

    map_headings.push("Changed Files");
    body_sections.push((
        "Changed Files".to_owned(),
        render_changed_files_body(changed_files, diff),
    ));

    if let Some(a) = regressions.filter(|r| !r.signals.is_empty()) {
        map_headings.push("Regression Signals");
        let body = a.signals.iter().fold(String::new(), |mut out, s| {
            if let Some(anchor) = &s.anchor {
                let _ = writeln!(
                    out,
                    "- [{}] {}:{}..={}: {}",
                    s.kind, anchor.path, anchor.start_line, anchor.end_line, s.detail
                );
            } else {
                let _ = writeln!(out, "- [{}] {}: {}", s.kind, s.path, s.detail);
            }
            out
        });
        body_sections.push(("Regression Signals".to_owned(), body));
    }

    if let Some(a) = flowchart {
        map_headings.push("Change Flowchart");
        body_sections.push((
            "Change Flowchart".to_owned(),
            format!(
                "### {}\n```mermaid\n{}\n```\n",
                a.title,
                a.mermaid.trim_end_matches('\n')
            ),
        ));
    }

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
        let _ = writeln!(
            body,
            "### {}: {} (source: {})\n{}",
            doc.id,
            doc.title,
            doc.source,
            doc.content.trim_end_matches('\n')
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
    for (idx, file) in diff.diff.files.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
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
    use triage_git::artifacts::{ChangedFileEntry, PrFact, RegressionSignal};
    use triage_git::diff::parse_unified_diff;
    use triage_git::domain::{CodeAnchor, LinkedDoc};
    use triage_llm::prefix::{
        build_analyzer_messages, build_shared_prefix, extend_prefix, finalize_system_prompt,
    };

    use super::*;

    fn sample_artifacts() -> (
        DiffArtifact,
        ChangedFilesArtifact,
        RegressionsArtifact,
        FactsArtifact,
        FlowchartArtifact,
        DocsBundleArtifact,
    ) {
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
        let regressions = RegressionsArtifact {
            signals: vec![RegressionSignal {
                path: "src/service.py".to_owned(),
                kind: "timeout-change".to_owned(),
                detail: "Doubles request timeout".to_owned(),
                anchor: Some(CodeAnchor {
                    path: "src/service.py".to_owned(),
                    start_line: 211,
                    end_line: 211,
                }),
            }],
        };
        let facts = FactsArtifact {
            facts: vec![PrFact {
                key: "changed_file_count".to_owned(),
                value: "2".to_owned(),
            }],
        };
        let flowchart = FlowchartArtifact {
            title: "Service Load Flow".to_owned(),
            mermaid: "flowchart LR\n  Req --> Load".to_owned(),
        };
        let docs = DocsBundleArtifact {
            docs: vec![LinkedDoc {
                id: "ADR-014".to_owned(),
                title: "Service timeouts".to_owned(),
                source: "linear".to_owned(),
                content: "Timeouts must remain bounded.".to_owned(),
            }],
        };
        (diff, changed_files, regressions, facts, flowchart, docs)
    }

    #[test]
    fn resource_map_lists_dynamic_l2_sections_and_preserves_nested_kv_prefix()
    -> Result<(), Box<dyn std::error::Error>> {
        let (diff, changed_files, regressions, facts, flowchart, docs) = sample_artifacts();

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

        let lean_sections = render_lean_sections(
            &diff,
            &changed_files,
            Some(&regressions),
            Some(&facts),
            Some(&flowchart),
            &extra_sections,
        );
        let lean_a = build_shared_prefix("Base system prompt.", &lean_sections);
        let lean_b = build_shared_prefix("Base system prompt.", &lean_sections);
        assert_eq!(lean_a, lean_b);

        let map_pos = lean_a
            .find("## Workspace Resource Map")
            .ok_or("missing resource map")?;
        let facts_pos = lean_a
            .find("## Pull Request Facts")
            .ok_or("missing facts")?;
        assert!(map_pos < facts_pos);
        assert!(lean_a.contains("at `feat/timeout` compared against `main`"));
        assert!(lean_a.contains("- Changed files: 2\n"));
        assert!(lean_a.contains(
            "- Deterministic sections below: Pull Request Facts, Changed Files, Regression Signals, Change Flowchart, Unified Diff, Dependency Deltas, Code Graph\n"
        ));
        assert!(!lean_a.contains("Blank Plugin"));
        assert!(lean_a.contains("- [modified] src/service.py (+3/-2) [hunks: L42-44, L211]\n"));
        assert!(lean_a.contains("- [deleted] src/removed.py (+0/-2)\n"));

        let full_sections = render_full_sections(&docs);
        let full = extend_prefix(&lean_a, &full_sections);
        assert!(full.starts_with(&lean_a));
        assert_eq!(full.as_bytes().get(..lean_a.len()), Some(lean_a.as_bytes()));
        assert!(full.contains("## Linked Context Documents\n### ADR-014: Service timeouts"));

        let empty_full = extend_prefix(
            &lean_a,
            &render_full_sections(&DocsBundleArtifact::default()),
        );
        assert_eq!(empty_full, lean_a);

        let finalized = finalize_system_prompt(&full, "Inspect service contracts.");
        assert!(finalized.starts_with(&full));
        assert!(finalized.starts_with(&lean_a));

        let msgs = build_analyzer_messages(&full, "Return JSON.");
        assert_eq!(msgs.len(), 2);
        assert_eq!(
            msgs.first().map(|m| m.content.as_str()),
            Some(full.as_str())
        );
        Ok(())
    }
}
