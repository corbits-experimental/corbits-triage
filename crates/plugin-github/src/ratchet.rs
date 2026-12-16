//! Stage 4 [`PostHook`] validating code anchors and enforcing [`triage_git::domain::PrBlockingPolicy`].

use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::diff::is_line_in_diff_hunks;
use triage_git::domain::PrOutcome;
use triage_proto::artifact::ContextScope;
use triage_proto::domain::RuleMode;
use triage_proto::hooks::{HookError, HookMeta, PostHook};
use triage_proto::stages::{AnchorPlacement, Brief, BriefStageInput, ReadOnlyContext};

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
        mut brief: Brief<CodePrDomain>,
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<Brief<CodePrDomain>, HookError> {
        let diff_rec = ctx
            .view(ContextScope::Full)
            .get::<DiffArtifact>()
            .map_err(|e| HookError::new(self.name(), e.to_string()))?;
        let parsed_diff = diff_rec.as_ref().map(|r| &r.payload.diff);
        let policy = &ctx.policy().policy;
        let (mut has_actionable, mut should_block) = (false, false);

        for bf in &mut brief.findings {
            let eff = policy.effective_rule(&bf.finding.rule_id);
            bf.effective_mode = eff.mode;
            bf.weight_bps = eff.weight_bps;
            bf.placement = match (&bf.finding.anchor, parsed_diff) {
                (None, _) => AnchorPlacement::Unanchored,
                (Some(a), Some(d)) if is_line_in_diff_hunks(d, a) => {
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
            has_actionable |= bf.finding.ext.severity.requires_author_fix(eff.mode);
            if matches!(eff.mode, RuleMode::Comment | RuleMode::Block) {
                should_block |= policy
                    .ext
                    .blocking_policy
                    .is_blocking(eff.mode, bf.finding.ext.severity);
            }
        }

        if brief.failed_analyzers.is_empty() && !input.failed_analyzers.is_empty() {
            brief.failed_analyzers.clone_from(&input.failed_analyzers);
        }
        let has_failed_analyzers = !brief.failed_analyzers.is_empty();
        brief.blocking = should_block;
        if has_actionable && brief.outcome == PrOutcome::Pass {
            brief.outcome = PrOutcome::AuthorFix;
        } else if !has_actionable
            && (brief.outcome == PrOutcome::AuthorFix
                || (has_failed_analyzers && brief.outcome == PrOutcome::Pass))
        {
            if has_failed_analyzers {
                let failed_ids: Vec<&str> = brief
                    .failed_analyzers
                    .iter()
                    .map(|f| f.plugin_id.as_str())
                    .collect();
                brief.outcome = PrOutcome::RouteToPerson {
                    owner: "Code Reviewer".to_owned(),
                    reason: format!(
                        "Partial review only: analyzer lens(es) failed ({}).",
                        failed_ids.join(", ")
                    ),
                };
            } else {
                brief.outcome = PrOutcome::Pass;
            }
        }
        Ok(brief)
    }
}
