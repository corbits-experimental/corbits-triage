//! Contracts, inputs, outputs, and context views for all 6 Triage pipeline stages.

use std::fmt;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::artifact::{
    ArtifactBatch, ArtifactBundle, ArtifactDescriptor, ArtifactMeta, ArtifactReader, ContextScope,
    TypedBlobStore,
};
use crate::domain::{
    AnalyzerOutput, ExecutionMode, Finding, OutcomeEvent, PolicyProposal, PolicySnapshot, RuleMode,
    RuledOut, TriageDomain,
};
use crate::hooks::StageError;
use crate::keys::{
    ArtifactKey, CacheKey, ContentHash, KeyError, PluginId, PluginVersion, RevisionKey, RuleId,
    RunId, SubjectKey,
};

// ---------------- Stage 1: Route ----------------

/// Parameters required to execute one full review run (Stages 2 through 5).
#[derive(Debug, Clone)]
pub struct ReviewPlan<D: TriageDomain> {
    pub run_id: RunId,
    pub subject: SubjectKey,
    pub revision: RevisionKey,
    pub review: D::ReviewContext,
}

/// Single command emitted by Stage 1 [`EventRouter`].
#[derive(Debug, Clone)]
pub enum RouteCommand<D: TriageDomain> {
    RunReview(ReviewPlan<D>),
    EmitOutbound(D::OutboundAction),
    StartWorkflow(D::WorkflowRequest),
    Ignore { reason: String },
}

/// Ordered list of commands returned by Stage 1 [`EventRouter`].
#[derive(Debug, Clone)]
pub struct RouteOutput<D: TriageDomain> {
    pub commands: Vec<RouteCommand<D>>,
}

/// Stage 1 router translating domain triggers into review plans, direct actions, or workflows.
pub trait EventRouter<D: TriageDomain>: Send + Sync {
    /// Routes `trigger` using `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if routing fails or produces an invalid key.
    fn route(
        &self,
        trigger: &D::Trigger,
        policy: &PolicySnapshot<D>,
    ) -> Result<RouteOutput<D>, StageError>;
}

// ---------------- Shared Run Contexts ----------------

/// Immutable metadata for an active review run shared across Gather and Analyze.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::ReviewContext: Serialize",
    deserialize = "D::ReviewContext: DeserializeOwned"
))]
pub struct RunMeta<D: TriageDomain> {
    pub run_id: RunId,
    pub subject: SubjectKey,
    pub revision: RevisionKey,
    pub policy: PolicySnapshot<D>,
    pub review: D::ReviewContext,
}

impl<D: TriageDomain> RunMeta<D> {
    #[must_use]
    pub fn from_plan(plan: ReviewPlan<D>, policy: PolicySnapshot<D>) -> Self {
        Self {
            run_id: plan.run_id,
            subject: plan.subject,
            revision: plan.revision,
            policy,
            review: plan.review,
        }
    }
}

/// Immutable run context for downstream stages (`Analyze`, `Brief`, `ActionGate`) and hooks.
///
/// All fields are private with zero `&mut self` methods so downstream stages and hooks
/// cannot mutate run metadata, policy, or gathered artifacts.
#[derive(Debug, Clone)]
pub struct ReadOnlyContext<D: TriageDomain> {
    meta: RunMeta<D>,
    store: TypedBlobStore,
}

impl<D: TriageDomain> ReadOnlyContext<D> {
    #[must_use]
    pub const fn new(meta: RunMeta<D>, store: TypedBlobStore) -> Self {
        Self { meta, store }
    }

    #[must_use]
    pub const fn meta(&self) -> &RunMeta<D> {
        &self.meta
    }

    #[must_use]
    pub const fn run_id(&self) -> &RunId {
        &self.meta.run_id
    }

    #[must_use]
    pub const fn subject(&self) -> &SubjectKey {
        &self.meta.subject
    }

    #[must_use]
    pub const fn revision(&self) -> &RevisionKey {
        &self.meta.revision
    }

    #[must_use]
    pub const fn policy(&self) -> &PolicySnapshot<D> {
        &self.meta.policy
    }

    #[must_use]
    pub const fn review(&self) -> &D::ReviewContext {
        &self.meta.review
    }

    /// Returns a scope-enforced [`ArtifactReader`] over the frozen artifact store.
    #[must_use]
    pub const fn view(&self, scope: ContextScope) -> ArtifactReader<'_> {
        self.store.reader(scope)
    }
}

// ---------------- Stage 2: Gather ----------------

/// Result metadata for one Gather plugin invocation (freshly computed or cached).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatherCallOutput {
    pub plugin_id: PluginId,
    pub plugin_version: PluginVersion,
    pub produced: Vec<ArtifactMeta>,
    pub from_cache: bool,
}

/// Aggregate Stage 2 output containing one [`GatherCallOutput`] per plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatherStageOutput {
    pub calls: Vec<GatherCallOutput>,
}

/// Optional cache port checked around parallel Stage 2 Gather plugin calls.
pub trait GatherCache: fmt::Debug + Send + Sync {
    /// Looks up a previously cached [`ArtifactBundle`] for `key`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the cache backend fails.
    fn get(&self, key: &CacheKey) -> Result<Option<ArtifactBundle>, StageError>;

    /// Stores `bundle` under `key`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the cache backend fails.
    fn put(&self, key: CacheKey, bundle: ArtifactBundle) -> Result<(), StageError>;
}

impl<T: GatherCache + ?Sized> GatherCache for Arc<T> {
    fn get(&self, key: &CacheKey) -> Result<Option<ArtifactBundle>, StageError> {
        (**self).get(key)
    }

    fn put(&self, key: CacheKey, bundle: ArtifactBundle) -> Result<(), StageError> {
        (**self).put(key, bundle)
    }
}

/// Stage 2 plugin that fetches or derives typed artifacts for downstream analyzers.
pub trait GatherPlugin<D: TriageDomain>: Send + Sync {
    fn id(&self) -> PluginId;
    fn version(&self) -> PluginVersion;

    /// Returns the exact set of artifacts this plugin commits when invoked.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if any declared static artifact spec fails validation.
    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError>;

    /// Returns a content digest of all inputs this plugin depends on, or `None` if uncacheable.
    fn cache_input_hash(&self, _meta: &RunMeta<D>) -> Option<ContentHash> {
        None
    }

    /// Computes and returns this plugin's [`ArtifactBatch`] without mutating shared state.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if gathering or serializing artifacts fails.
    fn gather(&self, meta: &RunMeta<D>) -> Result<ArtifactBatch, StageError>;
}

// ---------------- Stage 3: Analyze ----------------

/// Status of optional post-analyze finding verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationStatus {
    NotRun,
    Verified {
        kept: usize,
        dismissed: usize,
        #[serde(default)]
        kept_reasons: std::collections::BTreeMap<crate::keys::Fingerprint, String>,
    },
    FallbackPreservedRaw {
        reason: String,
        raw_count: usize,
    },
}

/// Individual Stage 3 analyzer error recorded when sibling analyzers succeeded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzerFailure {
    pub plugin_id: PluginId,
    pub error: String,
}

/// Merged output of Stage 3 Analyze across all registered analyzers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct AnalyzeStageOutput<D: TriageDomain> {
    pub per_analyzer: Vec<AnalyzerOutput<D>>,
    pub findings: Vec<Finding<D>>,
    pub ruled_out: Vec<RuledOut<D>>,
    pub verification: VerificationStatus,
    pub failed_analyzers: Vec<AnalyzerFailure>,
}

/// Stage 3 analyzer inspecting gathered artifacts under a fixed [`ContextScope`].
pub trait Analyzer<D: TriageDomain>: Send + Sync {
    fn id(&self) -> PluginId;
    fn version(&self) -> PluginVersion;
    fn execution_mode(&self) -> ExecutionMode;
    fn context_scope(&self) -> ContextScope;

    /// Returns the list of [`ArtifactKey`]s this analyzer requires Gather plugins to declare.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if any required static key fails validation.
    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError>;

    /// Inspects `meta` and scope-enforced `artifacts` to emit findings.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if required artifacts cannot be read or analysis fails.
    fn analyze(
        &self,
        meta: &RunMeta<D>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<D>, StageError>;
}

// ---------------- Stage 4: Brief ----------------

/// Delivery placement computed for a finding during Stage 4 Brief synthesis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnchorPlacement<A> {
    Anchored(A),
    SummaryOnly { reason: String },
    Unanchored,
}

/// Finding enriched with effective policy metadata and anchor placement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct BriefFinding<D: TriageDomain> {
    pub finding: Finding<D>,
    pub effective_mode: RuleMode,
    pub weight_bps: u16,
    pub placement: AnchorPlacement<D::Anchor>,
}

/// Input passed from Stage 3 Analyze into Stage 4 Brief synthesis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BriefStageInput<D: TriageDomain> {
    pub findings: Vec<Finding<D>>,
    pub ruled_out: Vec<RuledOut<D>>,
    pub verification: VerificationStatus,
    pub failed_analyzers: Vec<AnalyzerFailure>,
}

/// Synthesized review brief produced by Stage 4 [`BriefSynthesizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::BriefOutcome: Serialize",
    deserialize = "D::BriefOutcome: DeserializeOwned"
))]
pub struct Brief<D: TriageDomain> {
    /// Explanation when the briefer stopped before completing its work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete: Option<String>,
    pub blocking: bool,
    pub outcome: D::BriefOutcome,
    pub summary: String,
    pub findings: Vec<BriefFinding<D>>,
    pub open_questions: Vec<String>,
    pub renderable_keys: Vec<ArtifactKey>,
    pub failed_analyzers: Vec<AnalyzerFailure>,
}

/// Stage 4 synthesizer turning merged findings and policy into a [`Brief`].
pub trait BriefSynthesizer<D: TriageDomain>: Send + Sync {
    /// Synthesizes a [`Brief`] from `input` and the frozen run context `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if synthesis or artifact reading fails.
    fn synthesize(
        &self,
        input: &BriefStageInput<D>,
        ctx: &ReadOnlyContext<D>,
    ) -> Result<Brief<D>, StageError>;
}

// ---------------- Stage 5: Action Gate ----------------

/// Proposed outbound side effect produced by [`ActionPlanner::plan_actions`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::OutboundAction: Serialize",
    deserialize = "D::OutboundAction: DeserializeOwned"
))]
pub struct CandidateAction<D: TriageDomain> {
    pub action: D::OutboundAction,
    pub contributing_rules: Vec<RuleId>,
    pub requires_approval: bool,
}

/// Reason why a candidate or direct outbound action was not emitted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SuppressionReason {
    GateShadowOnly,
    GateDryRun,
    ContributingRulesShadowed(Vec<RuleId>),
    ContributingRulesDisabled(Vec<RuleId>),
    PlannerDropped { reason: String },
}

/// Outbound action withheld by the planner or policy gate, paired with its reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::OutboundAction: Serialize",
    deserialize = "D::OutboundAction: DeserializeOwned"
))]
pub struct SuppressedAction<D: TriageDomain> {
    pub action: D::OutboundAction,
    pub reason: SuppressionReason,
}

/// Candidate and planner-dropped actions returned by [`ActionPlanner::plan_actions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionPlan<D: TriageDomain> {
    pub candidates: Vec<CandidateAction<D>>,
    pub dropped: Vec<SuppressedAction<D>>,
}

impl<D: TriageDomain> ActionPlan<D> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            candidates: Vec::new(),
            dropped: Vec::new(),
        }
    }

    #[must_use]
    pub const fn from_candidates(candidates: Vec<CandidateAction<D>>) -> Self {
        Self {
            candidates,
            dropped: Vec::new(),
        }
    }
}

impl<D: TriageDomain> Default for ActionPlan<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: TriageDomain> From<Vec<CandidateAction<D>>> for ActionPlan<D> {
    fn from(candidates: Vec<CandidateAction<D>>) -> Self {
        Self::from_candidates(candidates)
    }
}

/// Partitioned output of Stage 5 Action Gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::OutboundAction: Serialize",
    deserialize = "D::OutboundAction: DeserializeOwned"
))]
pub struct ActionGateOutput<D: TriageDomain> {
    pub emitted: Vec<D::OutboundAction>,
    pub pending_approval: Vec<CandidateAction<D>>,
    pub shadowed: Vec<SuppressedAction<D>>,
    pub dropped: Vec<SuppressedAction<D>>,
    pub shadow_findings: Vec<BriefFinding<D>>,
    pub disabled_findings: Vec<BriefFinding<D>>,
}

/// Controls which brief findings an [`ActionPlanner`] receives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ActionVisibility {
    VisibleOnly,
    AllFindings,
}

/// Stage 5 planner translating a [`Brief`] into candidate outbound actions.
pub trait ActionPlanner<D: TriageDomain>: Send + Sync {
    fn finding_visibility(&self) -> ActionVisibility {
        ActionVisibility::VisibleOnly
    }

    /// Produces an [`ActionPlan`] from `brief` and the frozen run context `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if planning fails.
    fn plan_actions(
        &self,
        brief: &Brief<D>,
        ctx: &ReadOnlyContext<D>,
    ) -> Result<ActionPlan<D>, StageError>;
}

// ---------------- Stage 6: Improve ----------------

/// Aggregated false-positive and acceptance statistics for one [`RuleId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleOutcomeStats {
    pub rule_id: RuleId,
    pub total: usize,
    pub false_positives: usize,
    pub accepted_or_fixed: usize,
    pub false_positive_rate_bps: u16,
}

/// Output of Stage 6 Improve containing per-rule statistics and policy proposals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::PolicyPatch: Serialize",
    deserialize = "D::PolicyPatch: DeserializeOwned"
))]
pub struct ImproveOutput<D: TriageDomain> {
    pub stats: Vec<RuleOutcomeStats>,
    pub proposals: Vec<PolicyProposal<D>>,
}

/// Stage 6 improver turning outcome telemetry into compare-and-swap [`PolicyProposal`]s.
pub trait Improver<D: TriageDomain>: Send + Sync {
    /// Evaluates `outcomes` against `policy` and returns stats plus proposals.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if outcome aggregation or proposal generation fails.
    fn propose(
        &self,
        outcomes: &[OutcomeEvent],
        policy: &PolicySnapshot<D>,
    ) -> Result<ImproveOutput<D>, StageError>;
}
