//! Shared `CodePrDomain` and strongly typed code pull-request domain models.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use triage_proto::domain::{Policy, PolicyError, RuleMode, TriageDomain};
use triage_proto::keys::{RevisionKey, RuleId, RunId};
use triage_proto::stages::{AnalyzerFailure, BriefStageInput, VerificationStatus};

/// Domain marker implementing [`TriageDomain`] for code pull-request review plugins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodePrDomain;

impl TriageDomain for CodePrDomain {
    type Trigger = PrTrigger;
    type ReviewContext = PrReviewContext;
    type WorkflowRequest = PrWorkflowRequest;
    type Anchor = CodeAnchor;
    type FindingExt = PrFindingExt;
    type BriefOutcome = PrOutcome;
    type OutboundAction = PrOutboundAction;
    type PolicyExt = PrPolicyExt;
    type PolicyPatch = PrPolicyPatch;
}

/// External specification, ticket, or design document linked to a pull request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkedDoc {
    pub id: String,
    pub title: String,
    pub source: String,
    pub content: String,
}

/// Context passed through Stages 2-5 for one pull-request review run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrReviewContext {
    pub repo_root: PathBuf,
    pub base_ref: String,
    pub head_ref: String,
    pub pr_title: String,
    pub pr_body: String,
    pub linked_docs: Vec<LinkedDoc>,
    pub changed_paths_override: Option<Vec<String>>,
    pub review_round: u32,
}

/// Payload for PR opened and synchronized events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrEvent {
    pub run_id: RunId,
    pub repo: String,
    pub pr_number: u64,
    pub head_sha: RevisionKey,
    pub author: String,
    pub context: PrReviewContext,
}

/// Payload for an incoming pull-request review comment event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewCommentEvent {
    pub repo: String,
    pub pr_number: u64,
    pub comment_id: u64,
    pub author: String,
    pub body: String,
    pub anchor: Option<CodeAnchor>,
}

/// Payload for an incoming chat mention event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMentionEvent {
    pub channel_id: String,
    pub thread_ts: String,
    pub user_id: String,
    pub text: String,
}

/// Payload for a scheduled cron tick trigger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronTickEvent {
    pub schedule_id: String,
    pub tick_unix_secs: u64,
}

/// Incoming events routed by Stage 1 for [`CodePrDomain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrTrigger {
    PrOpened(Box<PrEvent>),
    PrSynchronized(Box<PrEvent>),
    ReviewComment(ReviewCommentEvent),
    ChatMention(ChatMentionEvent),
    CronTick(CronTickEvent),
}

/// Line-range anchor within a repository-relative file path.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CodeAnchor {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
}

impl CodeAnchor {
    #[must_use]
    pub fn single_line(path: impl Into<String>, line: u32) -> Self {
        Self {
            path: path.into(),
            start_line: line,
            end_line: line,
        }
    }
}

/// Severity classification attached to code-review findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PrSeverity {
    Info,
    Low,
    Medium,
    High,
    Critical,
}

impl PrSeverity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }

    /// Reports whether a finding at `mode`, this severity, and `kind` requires author action
    /// (`PrOutcome::AuthorFix`) rather than remaining a non-gating advisory comment.
    #[must_use]
    pub const fn requires_author_fix(self, mode: RuleMode, kind: PrSignalKind) -> bool {
        match mode {
            RuleMode::Block => true,
            RuleMode::Comment => match kind {
                PrSignalKind::ChurnBloat => {
                    matches!(self, Self::Medium | Self::High | Self::Critical)
                }
                PrSignalKind::Defect | PrSignalKind::IntentDrift | PrSignalKind::ProductRisk => {
                    !matches!(self, Self::Info)
                }
            },
            RuleMode::Shadow | RuleMode::Disabled => false,
        }
    }
}

/// One observation attached to a finding. Modules define their own kinds and payloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    pub kind: String,
    pub data: serde_json::Value,
}

/// Priority-ordered signal classification attached to pull-request review findings.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum PrSignalKind {
    #[default]
    Defect,
    IntentDrift,
    ProductRisk,
    ChurnBloat,
}

impl PrSignalKind {
    /// Returns the canonical `snake_case` wire label for this signal kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Defect => "defect",
            Self::IntentDrift => "intent_drift",
            Self::ProductRisk => "product_risk",
            Self::ChurnBloat => "churn_bloat",
        }
    }

    /// Returns the human-readable report section heading for this signal kind.
    #[must_use]
    pub const fn heading(self) -> &'static str {
        match self {
            Self::Defect => "Verified Defects",
            Self::IntentDrift => "Intent & Drift",
            Self::ProductRisk => "Product & Migration Risk",
            Self::ChurnBloat => "Churn & Bloat Flags",
        }
    }
}

/// Domain extension payload carried by each [`triage_proto::domain::Finding`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrFindingExt {
    #[serde(default)]
    pub kind: PrSignalKind,
    pub severity: PrSeverity,
    pub evidence: Vec<Evidence>,
}

/// High-level review verdict synthesized in Stage 4 Brief.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrOutcome {
    Pass,
    AuthorFix,
    RouteToPerson { owner: String, reason: String },
}

impl PrOutcome {
    /// Never present a partial summary as a completed review.
    pub fn check_completion(brief: &mut triage_proto::stages::Brief<CodePrDomain>) {
        if brief.incomplete.is_some() {
            brief.summary = format!(
                "Brief incomplete. Retained {} finding(s). Review the evidence and rerun Brief before merging.",
                brief.findings.len()
            );
            brief.outcome = Self::RouteToPerson {
                owner: "Code Reviewer".into(),
                reason: brief.summary.clone(),
            };
        }
    }

    /// Builds the fail-safe human handoff outcome when one or more analyzer lenses failed.
    #[must_use]
    pub fn partial_review_handoff(failed_ids: &[&str]) -> Self {
        Self::RouteToPerson {
            owner: "Code Reviewer".to_owned(),
            reason: format!(
                "Partial review only: analyzer lens(es) failed ({}).",
                failed_ids.join(", ")
            ),
        }
    }

    /// Computes the deterministic default outcome from actionable findings and failed analyzers.
    #[must_use]
    pub fn default_for_run(has_actionable: bool, failed_ids: &[&str]) -> Self {
        if has_actionable {
            Self::AuthorFix
        } else if failed_ids.is_empty() {
            Self::Pass
        } else {
            Self::partial_review_handoff(failed_ids)
        }
    }
}

/// Conclusion status reported on a CI check run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CiConclusion {
    Success,
    Neutral,
    Failure,
    ActionRequired,
}

/// External side effects emitted by Stage 1 routing or Stage 5 Action Gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrOutboundAction {
    InlineComment {
        repo: String,
        pr_number: u64,
        anchor: CodeAnchor,
        rule_id: RuleId,
        body: String,
    },
    SummaryComment {
        repo: String,
        pr_number: u64,
        outcome: PrOutcome,
        body: String,
        include_flowchart: bool,
    },
    CheckRun {
        repo: String,
        head_sha: RevisionKey,
        name: String,
        conclusion: CiConclusion,
        summary: String,
    },
    AutoMerge {
        repo: String,
        pr_number: u64,
        reason: String,
    },
    DirectReply {
        channel_id: String,
        thread_ts: String,
        text: String,
    },
}

/// Controls which review comment surfaces receive findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrDeliveryMode {
    None,
    InlineOnly,
    SummaryOnly,
    Both,
}

/// Aggregated author-action and blocking flags computed across pull-request findings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrVerdictFlags {
    pub has_actionable: bool,
    pub blocking: bool,
}

impl PrVerdictFlags {
    /// Apply the same PR decision before the summary and before delivery.
    #[must_use]
    pub fn outcome(
        self,
        input: &BriefStageInput<CodePrDomain>,
        policy: &Policy<CodePrDomain>,
        failures: &[AnalyzerFailure],
    ) -> PrOutcome {
        let failed_ids: Vec<_> = failures.iter().map(|f| f.plugin_id.as_str()).collect();
        let outcome = PrOutcome::default_for_run(self.has_actionable, &failed_ids);
        // A custom summary can omit findings. Check visibility on the original input.
        if outcome == PrOutcome::Pass
            && matches!(
                input.verification,
                VerificationStatus::FallbackPreservedRaw { .. }
            )
            && input.findings.iter().any(|f| {
                matches!(
                    policy.effective_rule(&f.rule_id).mode,
                    RuleMode::Block | RuleMode::Comment
                )
            })
        {
            return PrOutcome::RouteToPerson {
                owner: "Code Reviewer".into(),
                reason: "Verification failed. Check the retained findings or retry before merging."
                    .into(),
            };
        }
        outcome
    }
}

/// Controls when findings escalate a review brief to blocking status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrBlockingPolicy {
    AdvisoryOnly,
    BlockRulesOnly,
    EscalateCritical,
}

impl PrBlockingPolicy {
    #[must_use]
    pub const fn is_blocking(self, mode: RuleMode, severity: PrSeverity) -> bool {
        match self {
            Self::AdvisoryOnly => false,
            Self::BlockRulesOnly => matches!(mode, RuleMode::Block),
            Self::EscalateCritical => {
                matches!(mode, RuleMode::Block)
                    || (matches!(mode, RuleMode::Comment)
                        && matches!(severity, PrSeverity::Critical))
            }
        }
    }

    /// Computes `(has_actionable, blocking)` flags across `(effective_mode, severity, kind)` triples.
    #[must_use]
    pub fn summarize_verdict<I>(self, findings: I) -> PrVerdictFlags
    where
        I: IntoIterator<Item = (RuleMode, PrSeverity, PrSignalKind)>,
    {
        let mut flags = PrVerdictFlags::default();
        for (mode, severity, kind) in findings {
            flags.has_actionable |= severity.requires_author_fix(mode, kind);
            if matches!(mode, RuleMode::Comment | RuleMode::Block) {
                flags.blocking |= self.is_blocking(mode, severity);
            }
        }
        flags
    }
}

/// Domain-specific policy extension hashed into canonical [`triage_proto::keys::PolicyHash`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrPolicyExt {
    pub delivery_mode: PrDeliveryMode,
    pub max_inline_comments: Option<u32>,
    pub max_review_rounds: Option<u32>,
    pub emit_ci_check: bool,
    pub blocking_policy: PrBlockingPolicy,
    pub auto_merge_on_clean: bool,
    pub include_flowchart: bool,
}

impl Default for PrPolicyExt {
    fn default() -> Self {
        Self {
            delivery_mode: PrDeliveryMode::Both,
            max_inline_comments: None,
            max_review_rounds: Some(2),
            emit_ci_check: true,
            blocking_policy: PrBlockingPolicy::BlockRulesOnly,
            auto_merge_on_clean: false,
            include_flowchart: true,
        }
    }
}

/// Typed patch updating any individual field on [`PrPolicyExt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrPolicyPatch {
    DeliveryMode(PrDeliveryMode),
    MaxInlineComments(Option<u32>),
    MaxReviewRounds(Option<u32>),
    EmitCiCheck(bool),
    BlockingPolicy(PrBlockingPolicy),
    AutoMergeOnClean(bool),
    IncludeFlowchart(bool),
}

/// Applies a validated [`PrPolicyPatch`] to `ext`.
///
/// # Errors
///
/// Returns [`PolicyError::ExtPatchRejected`] if `patch` sets `max_inline_comments` or
/// `max_review_rounds` to `Some(0)`.
pub fn apply_pr_policy_patch(
    ext: &mut PrPolicyExt,
    patch: &PrPolicyPatch,
) -> Result<(), PolicyError> {
    match patch {
        PrPolicyPatch::DeliveryMode(mode) => ext.delivery_mode = *mode,
        PrPolicyPatch::MaxInlineComments(Some(0)) => {
            return Err(PolicyError::ExtPatchRejected {
                reason: "max_inline_comments cannot be Some(0); use None or >= 1".to_owned(),
            });
        }
        PrPolicyPatch::MaxInlineComments(limit) => ext.max_inline_comments = *limit,
        PrPolicyPatch::MaxReviewRounds(Some(0)) => {
            return Err(PolicyError::ExtPatchRejected {
                reason: "max_review_rounds cannot be Some(0); use None or >= 1".to_owned(),
            });
        }
        PrPolicyPatch::MaxReviewRounds(limit) => ext.max_review_rounds = *limit,
        PrPolicyPatch::EmitCiCheck(enabled) => ext.emit_ci_check = *enabled,
        PrPolicyPatch::BlockingPolicy(policy) => ext.blocking_policy = *policy,
        PrPolicyPatch::AutoMergeOnClean(enabled) => ext.auto_merge_on_clean = *enabled,
        PrPolicyPatch::IncludeFlowchart(enabled) => ext.include_flowchart = *enabled,
    }
    Ok(())
}

/// Asynchronous follow-up workflows requested by Stage 1 routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrWorkflowRequest {
    PickChangeRequest {
        channel_id: String,
        thread_ts: String,
        requester: String,
        prompt: String,
    },
    RunImprove {
        trigger_id: String,
        tick_unix_secs: u64,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_defect_drift_risk_and_medium_plus_churn_require_author_fix() {
        for kind in [
            PrSignalKind::Defect,
            PrSignalKind::IntentDrift,
            PrSignalKind::ProductRisk,
        ] {
            assert!(PrSeverity::Low.requires_author_fix(RuleMode::Comment, kind));
            assert!(!PrSeverity::Info.requires_author_fix(RuleMode::Comment, kind));
            assert!(PrSeverity::Info.requires_author_fix(RuleMode::Block, kind));
        }
        for sev in [PrSeverity::Info, PrSeverity::Low] {
            assert!(!sev.requires_author_fix(RuleMode::Comment, PrSignalKind::ChurnBloat));
            assert!(sev.requires_author_fix(RuleMode::Block, PrSignalKind::ChurnBloat));
        }
        for sev in [PrSeverity::Medium, PrSeverity::High, PrSeverity::Critical] {
            assert!(sev.requires_author_fix(RuleMode::Comment, PrSignalKind::ChurnBloat));
            assert!(sev.requires_author_fix(RuleMode::Block, PrSignalKind::ChurnBloat));
        }

        let low_defect = PrBlockingPolicy::EscalateCritical.summarize_verdict([(
            RuleMode::Comment,
            PrSeverity::Low,
            PrSignalKind::Defect,
        )]);
        assert!(low_defect.has_actionable);
        assert!(!low_defect.blocking);

        let low_churn = PrBlockingPolicy::BlockRulesOnly.summarize_verdict([(
            RuleMode::Comment,
            PrSeverity::Low,
            PrSignalKind::ChurnBloat,
        )]);
        assert!(!low_churn.has_actionable);
        assert!(!low_churn.blocking);

        let medium_churn = PrBlockingPolicy::BlockRulesOnly.summarize_verdict([(
            RuleMode::Comment,
            PrSeverity::Medium,
            PrSignalKind::ChurnBloat,
        )]);
        assert!(medium_churn.has_actionable);
        assert!(!medium_churn.blocking);
    }
}
