//! Domain-agnostic nested KV-cache prefix builder for multi-stage analyzers.

use std::fmt::Write as _;

/// Builds a deterministic shared system + context KV-cache prefix from `(heading, body)` sections.
#[must_use]
pub fn build_shared_prefix(system_base: &str, sections: &[(String, String)]) -> String {
    extend_prefix(system_base.trim_end_matches('\n'), sections)
}

/// Appends non-empty `(heading, body)` sections verbatim onto `base_prefix`.
#[must_use]
pub fn extend_prefix(base_prefix: &str, sections: &[(String, String)]) -> String {
    let mut out = base_prefix.to_owned();
    for (heading, body) in sections {
        if !body.trim().is_empty() {
            let _ = write!(out, "\n\n## {heading}\n{}", body.trim_end_matches('\n'));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_stage_nested_prefix_is_byte_identical_across_stages() {
        let base = "You are a domain-agnostic review agent.\n\n";
        let lean_sections = vec![
            (
                "Workspace Resource Map".to_owned(),
                "- Sources: Primary Context, Signals\n".to_owned(),
            ),
            ("Blank Ignored".to_owned(), "   \n\t ".to_owned()),
            (
                "Primary Context".to_owned(),
                "item-1: updated config\n".to_owned(),
            ),
        ];

        let lean_a = build_shared_prefix(base, &lean_sections);
        let lean_b = build_shared_prefix(base, &lean_sections);
        assert_eq!(lean_a, lean_b);
        assert!(lean_a.starts_with("You are a domain-agnostic review agent."));
        assert!(!lean_a.contains("## Blank Ignored"));
        assert_eq!(
            lean_a,
            "You are a domain-agnostic review agent.\n\n## Workspace Resource Map\n- Sources: Primary Context, Signals\n\n## Primary Context\nitem-1: updated config"
        );

        let extra_sections = vec![
            ("Skipped".to_owned(), "  \n ".to_owned()),
            ("Extra Signal".to_owned(), "signal-a: 42\n\n".to_owned()),
        ];
        let extra = extend_prefix(&lean_a, &extra_sections);
        assert!(extra.starts_with(&lean_a));
        assert_eq!(
            extra.as_bytes().get(..lean_a.len()),
            Some(lean_a.as_bytes())
        );
        assert!(!extra.contains("## Skipped"));

        let full_sections = vec![(
            "Supplemental Docs".to_owned(),
            "### DOC-1\nMust uphold invariant.".to_owned(),
        )];
        let full = extend_prefix(&extra, &full_sections);
        assert!(full.starts_with(&extra));
        assert!(full.starts_with(&lean_a));
        assert_eq!(full.as_bytes().get(..extra.len()), Some(extra.as_bytes()));

        let unchanged = extend_prefix(&full, &[("Empty".to_owned(), "   ".to_owned())]);
        assert_eq!(unchanged, full);
    }
}
