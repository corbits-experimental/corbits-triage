//! Pure plugin registry and domain helpers for the 6-stage Triage pipeline.
//!
//! This module performs no scheduling or I/O: a host runtime reads the registered plugins and
//! hooks from [`PluginRegistry`] and drives execution, calling the pure helpers defined here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::artifact::{ArtifactDescriptor, ArtifactMeta};
use crate::domain::{AnalyzerOutput, Finding, GateMode, Policy, RuleMode, TriageDomain};
use crate::hooks::{StageError, StageHooks};
use crate::keys::{ArtifactKey, Fingerprint, PluginId, PolicyHash, RevisionKey, RunId, SubjectKey};
use crate::stages::{
    ActionGateOutput, ActionPlan, ActionPlanner, ActionVisibility, AnalyzeStageOutput, Analyzer,
    AnalyzerFailure, Brief, BriefFinding, BriefStageInput, BriefSynthesizer, EventRouter,
    GatherCache, GatherPlugin, GatherStageOutput, Improver, ReadOnlyContext, RouteOutput,
    SuppressedAction, SuppressionReason, VerificationStatus,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::sync::Arc;

/// Completed review returned by the Core workflow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::BriefOutcome: Serialize, D::OutboundAction: Serialize",
    deserialize = "D::BriefOutcome: DeserializeOwned, D::OutboundAction: DeserializeOwned"
))]
pub struct ReviewRunReport<D: TriageDomain> {
    pub run_id: RunId,
    pub subject: SubjectKey,
    pub revision: RevisionKey,
    pub policy_hash: PolicyHash,
    pub gather: GatherStageOutput,
    pub analyze: AnalyzeStageOutput<D>,
    pub brief: Option<Brief<D>>,
    pub action_gate: Option<ActionGateOutput<D>>,
    pub artifacts: Vec<ArtifactMeta>,
}

/// Aggregate result of routing a single trigger and running every review plan it produced.
#[derive(Debug, Clone)]
pub struct TriggerDispatchReport<D: TriageDomain> {
    pub route: RouteOutput<D>,
    pub reviews: Vec<ReviewRunReport<D>>,
    pub direct_outbound: Vec<D::OutboundAction>,
    pub direct_shadowed: Vec<SuppressedAction<D>>,
    pub direct_dry_run: Vec<SuppressedAction<D>>,
    pub started_workflows: Vec<D::WorkflowRequest>,
    pub ignored_reasons: Vec<String>,
}

/// Multi-capability plugin bundle registering plugins and hooks onto [`PluginRegistry`].
pub trait PluginPack<D: TriageDomain> {
    /// Registers this bundle's plugins and hooks onto `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if constructing or registering any plugin fails.
    fn register(self, engine: &mut PluginRegistry<D>) -> Result<(), StageError>;
}

/// Pure plugin registry for the typed 6-stage Triage pipeline, parameterized over a
/// [`TriageDomain`].
///
/// Holds registered plugins and hooks plus pure domain helpers. It performs no scheduling or
/// I/O: a host runtime reads the registry through the accessor methods and drives execution.
#[derive(Clone)]
pub struct PluginRegistry<D: TriageDomain> {
    pub router: Arc<dyn EventRouter<D>>,
    pub gather_plugins: Vec<Arc<dyn GatherPlugin<D>>>,
    pub gather_cache: Option<Arc<dyn GatherCache>>,
    pub analyzers: Vec<Arc<dyn Analyzer<D>>>,
    pub brief_synthesizer: Option<Arc<dyn BriefSynthesizer<D>>>,
    pub action_planner: Option<Arc<dyn ActionPlanner<D>>>,
    pub improver: Option<Arc<dyn Improver<D>>>,
    pub analyze_hooks: StageHooks<(), AnalyzeStageOutput<D>, ReadOnlyContext<D>>,
    pub brief_hooks: StageHooks<BriefStageInput<D>, Brief<D>, ReadOnlyContext<D>>,
}

impl<D: TriageDomain> fmt::Debug for PluginRegistry<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let gather_ids: Vec<_> = self.gather_plugins.iter().map(|p| p.id()).collect();
        let analyzer_ids: Vec<_> = self.analyzers.iter().map(|a| a.id()).collect();
        f.debug_struct("PluginRegistry")
            .field("gather_plugins", &gather_ids)
            .field("has_gather_cache", &self.gather_cache.is_some())
            .field("analyzers", &analyzer_ids)
            .field("has_brief_synthesizer", &self.brief_synthesizer.is_some())
            .field("has_action_planner", &self.action_planner.is_some())
            .field("has_improver", &self.improver.is_some())
            .field("analyze_hooks", &self.analyze_hooks)
            .field("brief_hooks", &self.brief_hooks)
            .finish_non_exhaustive()
    }
}

impl<D: TriageDomain> PluginRegistry<D> {
    #[must_use]
    pub fn minimal(router: impl EventRouter<D> + 'static) -> Self {
        Self {
            router: Arc::new(router),
            gather_plugins: Vec::new(),
            gather_cache: None,
            analyzers: Vec::new(),
            brief_synthesizer: None,
            action_planner: None,
            improver: None,
            analyze_hooks: StageHooks::new(),
            brief_hooks: StageHooks::new(),
        }
    }

    #[must_use]
    pub fn new(
        router: impl EventRouter<D> + 'static,
        brief_synthesizer: impl BriefSynthesizer<D> + 'static,
        action_planner: impl ActionPlanner<D> + 'static,
    ) -> Self {
        Self::minimal(router)
            .with_brief_synthesizer(brief_synthesizer)
            .with_action_planner(action_planner)
    }

    pub fn add_gather_plugin(&mut self, plugin: impl GatherPlugin<D> + 'static) -> &mut Self {
        self.gather_plugins.push(Arc::new(plugin));
        self
    }

    #[must_use]
    pub fn with_gather_plugin(mut self, plugin: impl GatherPlugin<D> + 'static) -> Self {
        self.add_gather_plugin(plugin);
        self
    }

    pub fn set_gather_cache(&mut self, cache: impl GatherCache + 'static) -> &mut Self {
        self.gather_cache = Some(Arc::new(cache));
        self
    }

    #[must_use]
    pub fn with_gather_cache(mut self, cache: impl GatherCache + 'static) -> Self {
        self.set_gather_cache(cache);
        self
    }

    pub fn add_analyzer(&mut self, analyzer: impl Analyzer<D> + 'static) -> &mut Self {
        self.analyzers.push(Arc::new(analyzer));
        self
    }

    #[must_use]
    pub fn with_analyzer(mut self, analyzer: impl Analyzer<D> + 'static) -> Self {
        self.add_analyzer(analyzer);
        self
    }

    pub fn set_brief_synthesizer(
        &mut self,
        synth: impl BriefSynthesizer<D> + 'static,
    ) -> &mut Self {
        self.brief_synthesizer = Some(Arc::new(synth));
        self
    }

    #[must_use]
    pub fn with_brief_synthesizer(mut self, synth: impl BriefSynthesizer<D> + 'static) -> Self {
        self.set_brief_synthesizer(synth);
        self
    }

    pub fn set_action_planner(&mut self, planner: impl ActionPlanner<D> + 'static) -> &mut Self {
        self.action_planner = Some(Arc::new(planner));
        self
    }

    #[must_use]
    pub fn with_action_planner(mut self, planner: impl ActionPlanner<D> + 'static) -> Self {
        self.set_action_planner(planner);
        self
    }

    pub fn set_improver(&mut self, improver: impl Improver<D> + 'static) -> &mut Self {
        self.improver = Some(Arc::new(improver));
        self
    }

    #[must_use]
    pub fn with_improver(mut self, improver: impl Improver<D> + 'static) -> Self {
        self.set_improver(improver);
        self
    }

    /// Registers all capabilities bundled inside `pack`.
    ///
    /// # Errors
    ///
    /// Propagates any [`StageError`] returned by [`PluginPack::register`].
    pub fn register_pack<P: PluginPack<D>>(&mut self, pack: P) -> Result<&mut Self, StageError> {
        pack.register(self)?;
        Ok(self)
    }

    /// Builder variant of [`Self::register_pack`].
    ///
    /// # Errors
    ///
    /// Propagates any [`StageError`] returned by [`PluginPack::register`].
    pub fn with_pack<P: PluginPack<D>>(mut self, pack: P) -> Result<Self, StageError> {
        pack.register(&mut self)?;
        Ok(self)
    }

    /// Fail-fast pre-flight validation of registered stages, namespaces, and artifact scopes.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] describing the first configuration invariant violated.
    pub fn validate_configuration(&self) -> Result<(), StageError> {
        if self.brief_synthesizer.is_none() && self.action_planner.is_some() {
            return Err(StageError::InvalidPipelineConfiguration {
                reason: "action_planner requires a brief_synthesizer".to_owned(),
            });
        }

        let mut seen_gather = BTreeSet::new();
        let mut declared = BTreeMap::new();
        for plugin in &self.gather_plugins {
            let pid = plugin.id();
            if !seen_gather.insert(pid.clone()) {
                return Err(StageError::DuplicateGatherPlugin(pid));
            }
            for desc in plugin.declares()? {
                if desc.key.plugin_prefix() != pid.as_str() {
                    return Err(StageError::DeclaredArtifactNamespaceViolation {
                        plugin: pid,
                        artifact: desc.key,
                    });
                }
                if declared.insert(desc.key.clone(), desc.clone()).is_some() {
                    return Err(StageError::DuplicateDeclaredArtifact {
                        plugin: pid,
                        artifact: desc.key,
                    });
                }
            }
        }

        let mut seen_analyzers = BTreeSet::new();
        for analyzer in &self.analyzers {
            let analyzer_id = analyzer.id();
            if !seen_analyzers.insert(analyzer_id.clone()) {
                return Err(StageError::DuplicateAnalyzerPlugin(analyzer_id));
            }
            let scope = analyzer.context_scope();
            for req_key in analyzer.requires()? {
                let Some(desc) = declared.get(&req_key) else {
                    return Err(StageError::MissingRequiredArtifact {
                        analyzer: analyzer_id,
                        artifact: req_key,
                    });
                };
                if !scope.allows(desc.audience) {
                    return Err(StageError::RequiredArtifactScopeViolation {
                        analyzer: analyzer_id,
                        artifact: req_key,
                        audience: desc.audience,
                        scope,
                    });
                }
            }
        }
        Ok(())
    }
    /// Combine results in plugin order and validate every finding.
    ///
    /// # Errors
    /// Fails for invalid plugin outputs or when all active analyzers fail.
    pub fn merge_analyze_outcomes(
        &self,
        mut outputs: BTreeMap<usize, Result<AnalyzerOutput<D>, StageError>>,
    ) -> Result<AnalyzeStageOutput<D>, StageError> {
        let mut per_analyzer = Vec::with_capacity(self.analyzers.len());
        let mut merged: BTreeMap<Fingerprint, Finding<D>> = BTreeMap::new();
        let mut order: Vec<Fingerprint> = Vec::new();
        let mut ruled_out = Vec::new();
        let mut failed_analyzers = Vec::new();
        let mut first_exec_err: Option<StageError> = None;

        for (idx, analyzer) in self.analyzers.iter().enumerate() {
            let expected_id = analyzer.id();
            let outcome = outputs.remove(&idx).ok_or_else(|| {
                StageError::execution("analyze", format!("missing analyze output for index {idx}"))
            })?;
            let out = match outcome {
                Ok(out) => out,
                Err(err) if matches!(err, StageError::Execution { .. }) => {
                    failed_analyzers.push(AnalyzerFailure {
                        plugin_id: expected_id,
                        error: err.to_string(),
                    });
                    if first_exec_err.is_none() {
                        first_exec_err = Some(err);
                    }
                    continue;
                }
                Err(err) => return Err(err),
            };
            if out.plugin_id != expected_id {
                return Err(StageError::AnalyzerPluginIdMismatch {
                    expected: expected_id,
                    actual: out.plugin_id,
                });
            }
            if let Some(error) = &out.incomplete {
                failed_analyzers.push(AnalyzerFailure {
                    plugin_id: expected_id.clone(),
                    error: error.clone(),
                });
            }
            for rule_id in out
                .findings
                .iter()
                .map(|f| &f.rule_id)
                .chain(out.ruled_out.iter().map(|r| &r.rule_id))
            {
                if rule_id.plugin_prefix() != expected_id.as_str() {
                    return Err(StageError::AnalyzerRuleNamespaceViolation {
                        analyzer: expected_id,
                        rule_id: rule_id.clone(),
                    });
                }
            }
            for finding in &out.findings {
                if let Some(existing) = merged.get_mut(&finding.fingerprint) {
                    if finding.confidence_bps > existing.confidence_bps {
                        *existing = finding.clone();
                    }
                } else {
                    order.push(finding.fingerprint.clone());
                    merged.insert(finding.fingerprint.clone(), finding.clone());
                }
            }
            ruled_out.extend(out.ruled_out.iter().cloned());
            per_analyzer.push(out);
        }

        if !failed_analyzers.is_empty() && per_analyzer.iter().all(|a| a.skipped) {
            return Err(first_exec_err.unwrap_or_else(|| {
                StageError::execution("analyze", "all active analyzers failed")
            }));
        }

        let findings = order
            .into_iter()
            .filter_map(|fp| merged.remove(&fp))
            .collect();
        Ok(AnalyzeStageOutput {
            per_analyzer,
            findings,
            ruled_out,
            verification: VerificationStatus::NotRun,
            failed_analyzers,
        })
    }

    /// Runs Stage 4 Brief synthesis (wrapped by `brief_hooks`) over a merged Stage 3 output.
    ///
    /// Returns `Ok(None)` when no [`BriefSynthesizer`] is registered. Analyzer failures recorded
    /// in `analyze` are carried onto the brief when the synthesizer leaves them empty.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if a brief hook or the synthesizer fails.
    pub fn synthesize_brief(
        &self,
        analyze: &AnalyzeStageOutput<D>,
        ro_ctx: &ReadOnlyContext<D>,
    ) -> Result<Option<Brief<D>>, StageError> {
        let Some(synth) = &self.brief_synthesizer else {
            return Ok(None);
        };
        let input = BriefStageInput {
            findings: analyze.findings.clone(),
            ruled_out: analyze.ruled_out.clone(),
            verification: analyze.verification.clone(),
            failed_analyzers: analyze.failed_analyzers.clone(),
        };
        let mut brief = self
            .brief_hooks
            .run(input, ro_ctx, |bin, ctx| synth.synthesize(bin, ctx))?;
        if brief.failed_analyzers.is_empty() && !analyze.failed_analyzers.is_empty() {
            brief.failed_analyzers.clone_from(&analyze.failed_analyzers);
        }
        Ok(Some(brief))
    }

    /// Runs Stage 5 action planning over `brief` and applies the policy gate.
    ///
    /// Returns `Ok(None)` when `brief` is `None` or no [`ActionPlanner`] is registered. The
    /// planner sees only policy-visible findings unless it opts into
    /// [`ActionVisibility::AllFindings`].
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the planner fails.
    pub fn plan_actions(
        &self,
        brief: Option<&Brief<D>>,
        ro_ctx: &ReadOnlyContext<D>,
    ) -> Result<Option<ActionGateOutput<D>>, StageError> {
        let (Some(brief), Some(planner)) = (brief, &self.action_planner) else {
            return Ok(None);
        };
        let policy = &ro_ctx.policy().policy;
        let (visible_brief, shadow_findings, disabled_findings) =
            partition_brief_findings(brief, policy);
        let visibility = planner.finding_visibility();
        let planner_brief = match visibility {
            ActionVisibility::VisibleOnly => &visible_brief,
            ActionVisibility::AllFindings => brief,
        };
        let plan = planner.plan_actions(planner_brief, ro_ctx)?;
        Ok(Some(apply_policy_gate(
            plan,
            visibility,
            shadow_findings,
            disabled_findings,
            policy,
        )))
    }
}

/// Validates that the artifacts `produced` by a Gather plugin exactly match its `declared`
/// descriptors: same keys, schema ids, and audiences, with no duplicates or omissions.
///
/// # Errors
///
/// Returns [`StageError::GatherContractMismatch`] on any divergence.
pub fn validate_gather_contract(
    plugin_id: &PluginId,
    declared: &[ArtifactDescriptor],
    produced: &[ArtifactMeta],
) -> Result<(), StageError> {
    let declared_map: BTreeMap<&ArtifactKey, &ArtifactDescriptor> =
        declared.iter().map(|d| (&d.key, d)).collect();
    let mismatch = || StageError::GatherContractMismatch {
        plugin: plugin_id.clone(),
        declared: declared.iter().map(|d| d.key.clone()).collect(),
        produced: produced.iter().map(|m| m.key.clone()).collect(),
    };
    let mut seen = BTreeSet::new();
    for meta in produced {
        let Some(desc) = declared_map.get(&meta.key) else {
            return Err(mismatch());
        };
        if !seen.insert(&meta.key)
            || meta.schema_id != desc.schema_id
            || meta.audience != desc.audience
        {
            return Err(mismatch());
        }
    }
    if seen.len() != declared_map.len() {
        return Err(mismatch());
    }
    Ok(())
}

/// Splits `brief` findings by their effective [`RuleMode`] under `policy`.
///
/// Returns the brief restricted to visible (`Comment`/`Block`) findings, followed by the
/// `Shadow` findings and the `Disabled` findings, each in original order.
#[must_use]
pub fn partition_brief_findings<D: TriageDomain>(
    brief: &Brief<D>,
    policy: &Policy<D>,
) -> (Brief<D>, Vec<BriefFinding<D>>, Vec<BriefFinding<D>>) {
    let (mut visible, mut shadow, mut disabled) = (Vec::new(), Vec::new(), Vec::new());
    for bf in &brief.findings {
        match policy.effective_rule(&bf.finding.rule_id).mode {
            RuleMode::Disabled => disabled.push(bf.clone()),
            RuleMode::Shadow => shadow.push(bf.clone()),
            RuleMode::Comment | RuleMode::Block => visible.push(bf.clone()),
        }
    }
    let visible_brief = Brief {
        incomplete: brief.incomplete.clone(),
        blocking: brief.blocking,
        outcome: brief.outcome.clone(),
        summary: brief.summary.clone(),
        findings: visible,
        open_questions: brief.open_questions.clone(),
        renderable_keys: brief.renderable_keys.clone(),
        failed_analyzers: brief.failed_analyzers.clone(),
    };
    (visible_brief, shadow, disabled)
}

/// Applies the Stage 5 policy gate to a planned [`ActionPlan`].
///
/// Under [`GateMode::ShadowOnly`] every candidate is shadowed and under [`GateMode::DryRun`]
/// every candidate is dropped. Under [`GateMode::Active`] with
/// [`ActionVisibility::VisibleOnly`], candidates whose contributing rules are all shadowed or
/// disabled are suppressed; the rest are emitted or held for approval.
#[must_use]
pub fn apply_policy_gate<D: TriageDomain>(
    plan: ActionPlan<D>,
    visibility: ActionVisibility,
    shadow_findings: Vec<BriefFinding<D>>,
    disabled_findings: Vec<BriefFinding<D>>,
    policy: &Policy<D>,
) -> ActionGateOutput<D> {
    let (mut emitted, mut pending_approval, mut shadowed) = (Vec::new(), Vec::new(), Vec::new());
    let mut dropped = plan.dropped;

    for candidate in plan.candidates {
        match policy.gate_mode {
            GateMode::ShadowOnly => {
                shadowed.push(SuppressedAction {
                    action: candidate.action,
                    reason: SuppressionReason::GateShadowOnly,
                });
                continue;
            }
            GateMode::DryRun => {
                dropped.push(SuppressedAction {
                    action: candidate.action,
                    reason: SuppressionReason::GateDryRun,
                });
                continue;
            }
            GateMode::Active => {}
        }
        if visibility == ActionVisibility::VisibleOnly && !candidate.contributing_rules.is_empty() {
            let (mut has_active, mut shadow_rules, mut disabled_rules) =
                (false, Vec::new(), Vec::new());
            for rule_id in &candidate.contributing_rules {
                match policy.effective_rule(rule_id).mode {
                    RuleMode::Disabled => disabled_rules.push(rule_id.clone()),
                    RuleMode::Shadow => shadow_rules.push(rule_id.clone()),
                    RuleMode::Comment | RuleMode::Block => has_active = true,
                }
            }
            if !has_active {
                if shadow_rules.is_empty() {
                    dropped.push(SuppressedAction {
                        action: candidate.action,
                        reason: SuppressionReason::ContributingRulesDisabled(disabled_rules),
                    });
                } else {
                    shadowed.push(SuppressedAction {
                        action: candidate.action,
                        reason: SuppressionReason::ContributingRulesShadowed(shadow_rules),
                    });
                }
                continue;
            }
        }
        if candidate.requires_approval {
            pending_approval.push(candidate);
        } else {
            emitted.push(candidate.action);
        }
    }

    ActionGateOutput {
        emitted,
        pending_approval,
        shadowed,
        dropped,
        shadow_findings,
        disabled_findings,
    }
}
