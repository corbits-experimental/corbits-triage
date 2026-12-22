//! Stage 4 [`PostHook`] validating code anchors and enforcing [`triage_git::domain::PrBlockingPolicy`].

use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::diff::{DiffHunk, DiffLineKind, ParsedDiff};
use triage_git::domain::{CodeAnchor, PrOutcome};
use triage_proto::artifact::ContextScope;
use triage_proto::hooks::{HookError, HookMeta, PostHook};
use triage_proto::stages::{AnchorPlacement, Brief, BriefStageInput, ReadOnlyContext};

/// GitHub's standard unified diff context radius (`git diff -U3`) for inline review comments.
const GITHUB_DIFF_CONTEXT_LINES: u32 = 3;

/// Stage 4 post-hook validating anchors against [`DiffArtifact::diff`] and ratcheting policy verdicts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnchorAndVerdictRatchetHook;

impl AnchorAndVerdictRatchetHook {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl HookMeta for AnchorAndVerdictRatchetHook {
    fn name(&self) -> &'static str {
        "triage.github/anchor-and-verdict-ratchet"
    }
}

impl PostHook<BriefStageInput<CodePrDomain>, Brief<CodePrDomain>, ReadOnlyContext<CodePrDomain>>
    for AnchorAndVerdictRatchetHook
{
    fn after(
        &self,
        input: &BriefStageInput<CodePrDomain>,
        output: Brief<CodePrDomain>,
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<Brief<CodePrDomain>, HookError> {
        let mut brief = output;
        let diff_rec = ctx
            .view(ContextScope::Full)
            .get::<DiffArtifact>()
            .map_err(|e| HookError::new(self.name(), e.to_string()))?;
        let parsed_diff = diff_rec.as_ref().map(|r| &r.payload.diff);
        let policy = &ctx.policy().policy;

        for bf in &mut brief.findings {
            let eff = policy.effective_rule(&bf.finding.rule_id);
            bf.effective_mode = eff.mode;
            bf.weight_bps = eff.weight_bps;
            bf.placement = match (&bf.finding.anchor, parsed_diff) {
                (None, _) => AnchorPlacement::Unanchored,
                (Some(a), Some(d)) if is_line_in_github_inline_diff(d, a) => {
                    AnchorPlacement::Anchored(a.clone())
                }
                (Some(a), Some(_)) => AnchorPlacement::SummaryOnly {
                    reason: format!(
                        "anchor {}:{}..={} is outside diff hunks",
                        a.path, a.start_line, a.end_line
                    ),
                },
                (Some(a), None) => AnchorPlacement::SummaryOnly {
                    reason: format!(
                        "diff artifact unavailable to validate {}:{}..={}",
                        a.path, a.start_line, a.end_line
                    ),
                },
            };
        }

        let verdict_flags =
            policy
                .ext
                .blocking_policy
                .summarize_verdict(brief.findings.iter().map(|bf| {
                    (
                        bf.effective_mode,
                        bf.finding.ext.severity,
                        bf.finding.ext.kind,
                    )
                }));
        if brief.failed_analyzers.is_empty() && !input.failed_analyzers.is_empty() {
            brief.failed_analyzers.clone_from(&input.failed_analyzers);
        }
        brief.blocking = verdict_flags.blocking;
        if !matches!(brief.outcome, PrOutcome::RouteToPerson { .. }) {
            let failed_ids: Vec<&str> = brief
                .failed_analyzers
                .iter()
                .map(|f| f.plugin_id.as_str())
                .collect();
            brief.outcome = PrOutcome::default_for_run(verdict_flags.has_actionable, &failed_ids);
        }
        Ok(brief)
    }
}

fn is_line_in_github_inline_diff(diff: &ParsedDiff, anchor: &CodeAnchor) -> bool {
    if anchor.start_line == 0 || anchor.end_line < anchor.start_line {
        return false;
    }
    diff.files
        .iter()
        .filter(|file| file.new_path.as_deref() == Some(anchor.path.as_str()))
        .flat_map(|file| file.hunks.iter())
        .any(|hunk| hunk_contains_github_inline_range(hunk, anchor))
}

fn hunk_contains_github_inline_range(hunk: &DiffHunk, anchor: &CodeAnchor) -> bool {
    let mut included = vec![false; hunk.lines.len()];

    let mut since_change: Option<u32> = None;
    for (line, flag) in hunk.lines.iter().zip(included.iter_mut()) {
        match line.kind {
            DiffLineKind::Added | DiffLineKind::Deleted => {
                since_change = Some(0);
                *flag = true;
            }
            DiffLineKind::Context => {
                if let Some(dist) = since_change {
                    let next = dist.saturating_add(1);
                    since_change = Some(next);
                    if next <= GITHUB_DIFF_CONTEXT_LINES {
                        *flag = true;
                    }
                }
            }
        }
    }

    let mut until_change: Option<u32> = None;
    for (line, flag) in hunk.lines.iter().rev().zip(included.iter_mut().rev()) {
        match line.kind {
            DiffLineKind::Added | DiffLineKind::Deleted => {
                until_change = Some(0);
                *flag = true;
            }
            DiffLineKind::Context => {
                if let Some(dist) = until_change {
                    let next = dist.saturating_add(1);
                    until_change = Some(next);
                    if next <= GITHUB_DIFF_CONTEXT_LINES {
                        *flag = true;
                    }
                }
            }
        }
    }

    let mut run_range: Option<(u32, u32)> = None;
    for (line, is_included) in hunk.lines.iter().zip(included) {
        if !is_included {
            if let Some((start, end)) = run_range.take()
                && anchor.start_line >= start
                && anchor.end_line <= end
            {
                return true;
            }
            continue;
        }
        if let Some(new_line) = line.new_line {
            run_range = Some(match run_range {
                Some((start, end)) => (start.min(new_line), end.max(new_line)),
                None => (new_line, new_line),
            });
        }
    }
    run_range.is_some_and(|(start, end)| anchor.start_line >= start && anchor.end_line <= end)
}

#[cfg(test)]
mod tests {
    use triage_git::diff::parse_unified_diff;

    use super::*;

    #[test]
    fn u10_hunk_allows_inline_comments_only_within_three_context_lines_of_changes() {
        let raw = "\
diff --git a/src/service.rs b/src/service.rs
--- a/src/service.rs
+++ b/src/service.rs
@@ -1,20 +1,21 @@
 line 1
 line 2
 line 3
 line 4
 line 5
 line 6
 line 7
 line 8
 line 9
 line 10
+line 11 added
 line 12
 line 13
 line 14
 line 15
 line 16
 line 17
 line 18
 line 19
 line 20
 line 21
";
        let diff = parse_unified_diff(raw);

        // 8 lines away from the change at line 11 -> outside GitHub's +/- 3 context window.
        assert!(!is_line_in_github_inline_diff(
            &diff,
            &CodeAnchor::single_line("src/service.rs", 3),
        ));
        assert!(!is_line_in_github_inline_diff(
            &diff,
            &CodeAnchor::single_line("src/service.rs", 19),
        ));

        // 2 lines away (and the added line itself) -> inside GitHub's +/- 3 context window.
        assert!(is_line_in_github_inline_diff(
            &diff,
            &CodeAnchor::single_line("src/service.rs", 9),
        ));
        assert!(is_line_in_github_inline_diff(
            &diff,
            &CodeAnchor::single_line("src/service.rs", 11),
        ));
        assert!(is_line_in_github_inline_diff(
            &diff,
            &CodeAnchor::single_line("src/service.rs", 13),
        ));
    }
}
