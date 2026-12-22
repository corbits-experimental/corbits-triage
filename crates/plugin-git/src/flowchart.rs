//! Deterministic Mermaid change-map flowchart generator for changed files.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use triage_git::artifacts::{ChangedFileEntry, ChangedFilesArtifact, FlowchartArtifact};

pub(crate) fn path_area(path: &str) -> String {
    let mut parts = path.split('/').filter(|p| !p.is_empty());
    let (Some(first), Some(second)) = (parts.next(), parts.next()) else {
        return "root".to_owned();
    };
    if matches!(first, "packages" | "apps" | "crates") {
        format!("{first}/{second}")
    } else {
        first.to_owned()
    }
}

fn short_file_label(path: &str) -> String {
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    match parts.as_slice() {
        [] => path.to_owned(),
        [only] => (*only).to_owned(),
        [.., parent, leaf] => format!("{parent}/{leaf}"),
    }
}

fn escape_mermaid_label(text: &str) -> String {
    let sanitized: String = text
        .chars()
        .filter(|&ch| {
            !ch.is_control()
                && !matches!(
                    ch,
                    '"' | '`'
                        | '<'
                        | '>'
                        | '['
                        | ']'
                        | '{'
                        | '}'
                        | '|'
                        | '\\'
                        | '#'
                        | '\u{0085}'
                        | '\u{2028}'
                        | '\u{2029}'
                )
        })
        .collect();
    let trimmed = sanitized.trim().trim_matches('/');
    if trimmed.is_empty() {
        "unnamed".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Generates a deterministic Mermaid `flowchart LR` grouping changed files by module.
#[must_use]
pub fn build_mermaid_flowchart(
    changed_files: &ChangedFilesArtifact,
    max_nodes: Option<usize>,
) -> FlowchartArtifact {
    let total = changed_files.files.len();
    let title = if total == 1 {
        "Change Map (1 file)".to_owned()
    } else {
        format!("Change Map ({total} files)")
    };
    if changed_files.files.is_empty() {
        return FlowchartArtifact {
            title,
            mermaid: "flowchart LR\n  empty[\"No changed files\"]".to_owned(),
        };
    }

    let mut ranked: Vec<&ChangedFileEntry> = changed_files.files.iter().collect();
    ranked.sort_by(|a, b| {
        let churn =
            |e: &ChangedFileEntry| u64::from(e.additions).saturating_add(u64::from(e.deletions));
        churn(b).cmp(&churn(a)).then_with(|| a.path.cmp(&b.path))
    });
    if let Some(limit) = max_nodes {
        ranked.truncate(limit);
    }

    let mut groups: BTreeMap<String, Vec<&ChangedFileEntry>> = BTreeMap::new();
    for entry in ranked {
        groups
            .entry(path_area(&entry.path))
            .or_default()
            .push(entry);
    }

    let mut mermaid = String::from("flowchart LR\n");
    let mut node_idx = 0usize;
    for (group_idx, (group, entries)) in groups.into_iter().enumerate() {
        let _ = writeln!(
            mermaid,
            "  subgraph g{group_idx}[\"{}\"]",
            escape_mermaid_label(&group)
        );
        for e in entries {
            let short = escape_mermaid_label(&short_file_label(&e.path));
            let _ = writeln!(
                mermaid,
                "    n{node_idx}[\"{short} (+{}/-{})\"]",
                e.additions, e.deletions
            );
            node_idx = node_idx.saturating_add(1);
        }
        mermaid.push_str("  end\n");
    }
    FlowchartArtifact {
        title,
        mermaid: mermaid.trim_end().to_owned(),
    }
}
