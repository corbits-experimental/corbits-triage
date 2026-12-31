//! Stage 5 [`ActionPlanner`] translating a synthesized [`Brief`] into GitHub actions.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use triage_git::CodePrDomain;
use triage_git::artifacts::FlowchartArtifact;
use triage_git::domain::{
    CiConclusion, CodeAnchor, PrDeliveryMode, PrOutboundAction, PrOutcome, PrPolicyExt,
};
use triage_proto::artifact::ContextScope;
use triage_proto::domain::RuleMode;
use triage_proto::hooks::StageError;
use triage_proto::keys::RuleId;
use triage_proto::stages::{
    ActionPlan, ActionPlanner, ActionVisibility, AnchorPlacement, Brief, BriefFinding,
    CandidateAction, ReadOnlyContext, SuppressedAction, SuppressionReason,
};

use crate::router::parse_pr_subject;

const DEFAULT_CHECK_NAME: &str = "Triage Review";

/// Stage 5 [`ActionPlanner`] for GitHub pull-request reviews.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitHubActionPlanner {
    visibility: ActionVisibility,
    check_name: String,
}

#[derive(Clone, Copy)]
struct PrTarget<'a> {
    repo: &'a str,
    pr_number: u64,
}

impl Default for GitHubActionPlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl GitHubActionPlanner {
    #[must_use]
    pub fn new() -> Self {
        Self {
            visibility: ActionVisibility::VisibleOnly,
            check_name: DEFAULT_CHECK_NAME.to_owned(),
        }
    }

    #[must_use]
    pub const fn with_visibility(mut self, visibility: ActionVisibility) -> Self {
        self.visibility = visibility;
        self
    }

    #[must_use]
    pub const fn with_all_findings(mut self) -> Self {
        self.visibility = ActionVisibility::AllFindings;
        self
    }

    #[must_use]
    pub fn with_check_name(mut self, name: impl Into<String>) -> Self {
        self.check_name = name.into();
        self
    }

    #[must_use]
    pub const fn visibility(&self) -> ActionVisibility {
        self.visibility
    }

    #[must_use]
    pub fn check_name(&self) -> &str {
        &self.check_name
    }
}

fn format_inline_body(bf: &BriefFinding<CodePrDomain>) -> String {
    let f = &bf.finding;
    let mut out = format!(
        "**[{}]** {} (`{}`)\n\n{}",
        f.ext.severity.as_str(),
        f.title,
        f.rule_id,
        f.summary
    );
    if !f.ext.evidence.is_empty() {
        let _ = write!(out, "\n\nEvidence: {}", f.ext.evidence);
    }
    for fix in &f.ext.fixes {
        // A GitHub `suggestion` block with no content proposes deleting the anchored
        // lines, so a fix without replacement text is rendered as prose instead.
        if fix.replacement.trim().is_empty() {
            let description = fix.description.trim();
            if !description.is_empty() {
                let _ = write!(out, "\n\nSuggested fix: {description}");
            }
        } else {
            let _ = write!(
                out,
                "\n\nSuggested fix ({}):\n```suggestion\n{}\n```",
                fix.description, fix.replacement
            );
        }
    }
    out
}

fn format_outcome_line(outcome: &PrOutcome, blocking: bool) -> String {
    let p = if blocking { "blocking" } else { "non-blocking" };
    match outcome {
        PrOutcome::Pass => format!("Outcome: Pass ({p})"),
        PrOutcome::AuthorFix => format!("Outcome: AuthorFix ({p})"),
        PrOutcome::RouteToPerson { owner, reason } => {
            format!("Outcome: RouteToPerson {owner} ({p}) - {reason}")
        }
    }
}

fn format_summary_finding(bf: &BriefFinding<CodePrDomain>, note: Option<&str>) -> String {
    let f = &bf.finding;
    let loc = f.anchor.as_ref().map_or_else(
        || "unanchored".to_owned(),
        |a| format!("{}:{}-{}", a.path, a.start_line, a.end_line),
    );
    let extra = note.map_or_else(String::new, |n| format!(" [{n}]"));
    format!(
        "- **[{}]** `{}` ({loc}): {} — {}{extra}",
        f.ext.severity.as_str(),
        f.rule_id,
        f.title,
        f.summary
    )
}

fn format_summary_body(
    brief: &Brief<CodePrDomain>,
    summary_items: &[(&BriefFinding<CodePrDomain>, Option<String>)],
    inline_count: usize,
    flowchart: Option<&FlowchartArtifact>,
) -> String {
    let mut out = format!(
        "## Triage Review Summary\n\n{}",
        format_outcome_line(&brief.outcome, brief.blocking)
    );
    if !brief.summary.is_empty() {
        let _ = write!(out, "\n\n{}", brief.summary);
    }
    if !brief.failed_analyzers.is_empty() {
        out.push_str("\n\n### Failed Analyzers (Partial Review)");
        for fail in &brief.failed_analyzers {
            let _ = write!(out, "\n- `{}`: {}", fail.plugin_id, fail.error);
        }
    }
    if inline_count > 0 {
        let _ = write!(out, "\n\nInline comments posted: {inline_count}");
    }
    if !summary_items.is_empty() {
        out.push_str("\n\n### Findings");
        for (bf, note) in summary_items {
            let _ = write!(out, "\n{}", format_summary_finding(bf, note.as_deref()));
        }
    }
    if !brief.open_questions.is_empty() {
        out.push_str("\n\n### Open Questions");
        for q in &brief.open_questions {
            let _ = write!(out, "\n- {q}");
        }
    }
    if let Some(c) = flowchart {
        let _ = write!(
            out,
            "\n\n### {}\n\n```mermaid\n{}\n```",
            c.title,
            c.mermaid.trim_end()
        );
    }
    out
}

fn push_candidate(
    plan: &mut ActionPlan<CodePrDomain>,
    action: PrOutboundAction,
    rules: Vec<RuleId>,
) {
    plan.candidates.push(CandidateAction {
        action,
        contributing_rules: rules,
        requires_approval: false,
    });
}

fn inline_action(
    target: PrTarget<'_>,
    anchor: CodeAnchor,
    bf: &BriefFinding<CodePrDomain>,
) -> PrOutboundAction {
    PrOutboundAction::InlineComment {
        repo: target.repo.to_owned(),
        pr_number: target.pr_number,
        anchor,
        rule_id: bf.finding.rule_id.clone(),
        body: format_inline_body(bf),
    }
}

fn plan_comment_delivery(
    target: PrTarget<'_>,
    brief: &Brief<CodePrDomain>,
    ext: &PrPolicyExt,
    flowchart: Option<&FlowchartArtifact>,
) -> ActionPlan<CodePrDomain> {
    let mut plan = ActionPlan::new();
    let mode = ext.delivery_mode;
    let max_inline = ext
        .max_inline_comments
        .map(|l| usize::try_from(l).unwrap_or(usize::MAX));
    let emits_inline = matches!(mode, PrDeliveryMode::InlineOnly | PrDeliveryMode::Both);
    let emits_summary = matches!(mode, PrDeliveryMode::SummaryOnly | PrDeliveryMode::Both);
    let (mut inline_emitted, mut summary_items) = (0_usize, Vec::new());

    for bf in &brief.findings {
        if emits_inline
            && let AnchorPlacement::Anchored(anchor) = &bf.placement
            && max_inline.is_none_or(|lim| inline_emitted < lim)
        {
            push_candidate(
                &mut plan,
                inline_action(target, anchor.clone(), bf),
                vec![bf.finding.rule_id.clone()],
            );
            inline_emitted = inline_emitted.saturating_add(1);
        } else if emits_summary {
            let note = emits_inline
                .then(|| match &bf.placement {
                    AnchorPlacement::Anchored(_) => Some(format!(
                        "overflowed inline comment cap ({})",
                        max_inline.unwrap_or(0)
                    )),
                    AnchorPlacement::SummaryOnly { reason } => Some(reason.clone()),
                    AnchorPlacement::Unanchored => None,
                })
                .flatten();
            summary_items.push((bf, note));
        } else {
            let reason = if emits_inline {
                match &bf.placement {
                    AnchorPlacement::Anchored(_) => format!(
                        "inline comment cap ({}) exceeded under InlineOnly mode",
                        max_inline.unwrap_or(0)
                    ),
                    AnchorPlacement::SummaryOnly { reason } => format!(
                        "finding demoted to summary ({reason}) cannot be delivered under InlineOnly mode"
                    ),
                    AnchorPlacement::Unanchored => {
                        "unanchored finding cannot be delivered under InlineOnly mode".to_owned()
                    }
                }
            } else {
                max_inline.map_or_else(
                    || "comment delivery disabled (PrDeliveryMode::None)".to_owned(),
                    |lim| format!("comment delivery disabled (PrDeliveryMode::None; max_inline_comments={lim})"),
                )
            };
            let action = bf.finding.anchor.clone().map_or_else(
                || PrOutboundAction::SummaryComment {
                    repo: target.repo.to_owned(),
                    pr_number: target.pr_number,
                    outcome: brief.outcome.clone(),
                    body: format_summary_finding(bf, None),
                    include_flowchart: false,
                },
                |anchor| inline_action(target, anchor, bf),
            );
            plan.dropped.push(SuppressedAction {
                action,
                reason: SuppressionReason::PlannerDropped { reason },
            });
        }
    }

    if emits_summary {
        let mut seen = BTreeSet::new();
        let rules = brief
            .findings
            .iter()
            .filter(|bf| seen.insert(bf.finding.rule_id.clone()))
            .map(|bf| bf.finding.rule_id.clone())
            .collect();
        push_candidate(
            &mut plan,
            PrOutboundAction::SummaryComment {
                repo: target.repo.to_owned(),
                pr_number: target.pr_number,
                outcome: brief.outcome.clone(),
                body: format_summary_body(brief, &summary_items, inline_emitted, flowchart),
                include_flowchart: flowchart.is_some(),
            },
            rules,
        );
    }
    plan
}

fn count_visible_and_actionable(
    visibility: ActionVisibility,
    findings: &[BriefFinding<CodePrDomain>],
) -> (usize, usize) {
    match visibility {
        ActionVisibility::AllFindings => {
            let actionable = findings
                .iter()
                .filter(|bf| {
                    let mode = match bf.effective_mode {
                        RuleMode::Block => RuleMode::Block,
                        RuleMode::Comment | RuleMode::Shadow | RuleMode::Disabled => {
                            RuleMode::Comment
                        }
                    };
                    bf.finding
                        .ext
                        .severity
                        .requires_author_fix(mode, bf.finding.ext.kind)
                })
                .count();
            (findings.len(), actionable)
        }
        ActionVisibility::VisibleOnly => {
            let (mut visible, mut actionable) = (0_usize, 0_usize);
            for bf in findings {
                if matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block) {
                    visible = visible.saturating_add(1);
                }
                if bf
                    .finding
                    .ext
                    .severity
                    .requires_author_fix(bf.effective_mode, bf.finding.ext.kind)
                {
                    actionable = actionable.saturating_add(1);
                }
            }
            (visible, actionable)
        }
    }
}

impl ActionPlanner<CodePrDomain> for GitHubActionPlanner {
    fn finding_visibility(&self) -> ActionVisibility {
        self.visibility
    }

    fn plan_actions(
        &self,
        brief: &Brief<CodePrDomain>,
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<ActionPlan<CodePrDomain>, StageError> {
        let (repo, pr_number) = parse_pr_subject(ctx.subject())?;
        let ext = &ctx.policy().policy.ext;
        let emits_summary = matches!(
            ext.delivery_mode,
            PrDeliveryMode::SummaryOnly | PrDeliveryMode::Both
        );
        let flowchart_rec = if emits_summary && ext.include_flowchart {
            ctx.view(ContextScope::Full).get::<FlowchartArtifact>()?
        } else {
            None
        };

        let target = PrTarget {
            repo: &repo,
            pr_number,
        };
        let mut plan = plan_comment_delivery(
            target,
            brief,
            ext,
            flowchart_rec.as_ref().map(|r| &r.payload),
        );

        let (visible_count, actionable_count) =
            count_visible_and_actionable(self.visibility, &brief.findings);
        let incomplete = brief.incomplete.is_some() || !brief.failed_analyzers.is_empty();

        if ext.emit_ci_check {
            let conclusion = if brief.blocking {
                CiConclusion::Failure
            } else if incomplete {
                CiConclusion::ActionRequired
            } else {
                match brief.outcome {
                    PrOutcome::Pass => CiConclusion::Success,
                    PrOutcome::AuthorFix => CiConclusion::Neutral,
                    PrOutcome::RouteToPerson { .. } => CiConclusion::ActionRequired,
                }
            };
            let check_summary = if brief.incomplete.is_some() {
                "Brief incomplete. Review the evidence or rerun Brief.".into()
            } else if !brief.failed_analyzers.is_empty() {
                format!(
                    "{} (visible findings: {visible_count}, failed analyzers: {})",
                    format_outcome_line(&brief.outcome, brief.blocking),
                    brief.failed_analyzers.len()
                )
            } else {
                format!(
                    "{} (visible findings: {visible_count})",
                    format_outcome_line(&brief.outcome, brief.blocking)
                )
            };
            push_candidate(
                &mut plan,
                PrOutboundAction::CheckRun {
                    repo: repo.clone(),
                    head_sha: ctx.revision().clone(),
                    name: self.check_name.clone(),
                    conclusion,
                    summary: check_summary,
                },
                Vec::new(),
            );
        }

        if ext.auto_merge_on_clean
            && brief.outcome == PrOutcome::Pass
            && !brief.blocking
            && actionable_count == 0
            && !incomplete
        {
            push_candidate(
                &mut plan,
                PrOutboundAction::AutoMerge {
                    repo,
                    pr_number,
                    reason: format!(
                        "clean review run {} passed with zero actionable findings",
                        ctx.run_id()
                    ),
                },
                Vec::new(),
            );
        }
        Ok(plan)
    }
}
