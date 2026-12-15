//! Pipeline orchestration engine executing Stages 1 through 6 with fail-fast validation.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::artifact::{
    ArtifactBatch, ArtifactDescriptor, ArtifactMeta, ContextScope, TypedBlobStore,
};
use crate::domain::{
    AnalyzerOutput, Finding, GateMode, OutcomeEvent, Policy, PolicySnapshot, RuleMode, TriageDomain,
};
use crate::hooks::{StageError, StageHooks};
use crate::keys::{
    ArtifactKey, CacheKey, Fingerprint, PluginId, PluginVersion, PolicyHash, RevisionKey, RunId,
    SubjectKey,
};
use crate::stages::{
    ActionGateOutput, ActionPlan, ActionPlanner, ActionVisibility, AnalyzeStageOutput, Analyzer,
    Brief, BriefFinding, BriefStageInput, BriefSynthesizer, EventRouter, GatherCache,
    GatherCallOutput, GatherPlugin, GatherStageOutput, ImproveOutput, Improver, ReadOnlyContext,
    ReviewPlan, RouteCommand, RouteOutput, RunMeta, SuppressedAction, SuppressionReason,
    VerificationStatus,
};

enum GatherSlot {
    Cached(GatherCallOutput),
    Pending {
        idx: usize,
        plugin_id: PluginId,
        plugin_version: PluginVersion,
        declared: Vec<ArtifactDescriptor>,
        cache_key: Option<CacheKey>,
    },
}

/// Complete report for one review pipeline execution (Stages 2 through 5).
#[derive(Debug, Clone)]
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

/// Aggregate result of dispatching a single trigger through [`TriageEngine::handle_trigger`].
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

/// Multi-capability plugin bundle registering plugins and hooks onto [`TriageEngine`].
pub trait PluginPack<D: TriageDomain> {
    /// Registers this bundle's plugins and hooks onto `engine`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if constructing or registering any plugin fails.
    fn register(self, engine: &mut TriageEngine<D>) -> Result<(), StageError>;
}

/// Typed 6-stage Triage pipeline engine parameterized over a [`TriageDomain`].
pub struct TriageEngine<D: TriageDomain> {
    router: Box<dyn EventRouter<D>>,
    gather_plugins: Vec<Box<dyn GatherPlugin<D>>>,
    gather_cache: Option<Box<dyn GatherCache>>,
    analyzers: Vec<Box<dyn Analyzer<D>>>,
    brief_synthesizer: Option<Box<dyn BriefSynthesizer<D>>>,
    action_planner: Option<Box<dyn ActionPlanner<D>>>,
    improver: Option<Box<dyn Improver<D>>>,
    pub analyze_hooks: StageHooks<(), AnalyzeStageOutput<D>, ReadOnlyContext<D>>,
    pub brief_hooks: StageHooks<BriefStageInput<D>, Brief<D>, ReadOnlyContext<D>>,
}

impl<D: TriageDomain> fmt::Debug for TriageEngine<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let gather_ids: Vec<_> = self.gather_plugins.iter().map(|p| p.id()).collect();
        let analyzer_ids: Vec<_> = self.analyzers.iter().map(|a| a.id()).collect();
        f.debug_struct("TriageEngine")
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

impl<D: TriageDomain> TriageEngine<D> {
    #[must_use]
    pub fn minimal(router: impl EventRouter<D> + 'static) -> Self {
        Self {
            router: Box::new(router),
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
        self.gather_plugins.push(Box::new(plugin));
        self
    }

    #[must_use]
    pub fn with_gather_plugin(mut self, plugin: impl GatherPlugin<D> + 'static) -> Self {
        self.add_gather_plugin(plugin);
        self
    }

    pub fn set_gather_cache(&mut self, cache: impl GatherCache + 'static) -> &mut Self {
        self.gather_cache = Some(Box::new(cache));
        self
    }

    #[must_use]
    pub fn with_gather_cache(mut self, cache: impl GatherCache + 'static) -> Self {
        self.set_gather_cache(cache);
        self
    }

    pub fn add_analyzer(&mut self, analyzer: impl Analyzer<D> + 'static) -> &mut Self {
        self.analyzers.push(Box::new(analyzer));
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
        self.brief_synthesizer = Some(Box::new(synth));
        self
    }

    #[must_use]
    pub fn with_brief_synthesizer(mut self, synth: impl BriefSynthesizer<D> + 'static) -> Self {
        self.set_brief_synthesizer(synth);
        self
    }

    pub fn set_action_planner(&mut self, planner: impl ActionPlanner<D> + 'static) -> &mut Self {
        self.action_planner = Some(Box::new(planner));
        self
    }

    #[must_use]
    pub fn with_action_planner(mut self, planner: impl ActionPlanner<D> + 'static) -> Self {
        self.set_action_planner(planner);
        self
    }

    pub fn set_improver(&mut self, improver: impl Improver<D> + 'static) -> &mut Self {
        self.improver = Some(Box::new(improver));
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

    /// Routes `trigger` under `policy` and executes every resulting review plan or action.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if routing, pre-flight validation, or any stage/hook fails.
    pub fn handle_trigger(
        &self,
        trigger: impl Borrow<D::Trigger>,
        policy: &Policy<D>,
    ) -> Result<TriggerDispatchReport<D>, StageError> {
        let snapshot = policy.snapshot();
        let route = self.router.route(trigger.borrow(), &snapshot)?;

        let mut reviews = Vec::new();
        let mut direct_outbound = Vec::new();
        let mut direct_shadowed = Vec::new();
        let mut direct_dry_run = Vec::new();
        let mut started_workflows = Vec::new();
        let mut ignored_reasons = Vec::new();

        for cmd in &route.commands {
            match cmd {
                RouteCommand::RunReview(plan) => {
                    reviews.push(self.run_review_pipeline(plan.clone(), snapshot.clone())?);
                }
                RouteCommand::EmitOutbound(action) => match policy.gate_mode {
                    GateMode::Active => direct_outbound.push(action.clone()),
                    GateMode::ShadowOnly => direct_shadowed.push(SuppressedAction {
                        action: action.clone(),
                        reason: SuppressionReason::GateShadowOnly,
                    }),
                    GateMode::DryRun => direct_dry_run.push(SuppressedAction {
                        action: action.clone(),
                        reason: SuppressionReason::GateDryRun,
                    }),
                },
                RouteCommand::StartWorkflow(wf) => started_workflows.push(wf.clone()),
                RouteCommand::Ignore { reason } => ignored_reasons.push(reason.clone()),
            }
        }

        Ok(TriggerDispatchReport {
            route,
            reviews,
            direct_outbound,
            direct_shadowed,
            direct_dry_run,
            started_workflows,
            ignored_reasons,
        })
    }

    fn run_review_pipeline(
        &self,
        plan: ReviewPlan<D>,
        policy_snapshot: PolicySnapshot<D>,
    ) -> Result<ReviewRunReport<D>, StageError> {
        self.validate_configuration()?;
        let (run_id, subject, revision) = (
            plan.run_id.clone(),
            plan.subject.clone(),
            plan.revision.clone(),
        );
        let policy_hash = policy_snapshot.hash.clone();
        let meta = RunMeta::from_plan(plan, policy_snapshot);

        let (gather, store) = self.execute_gather_plugins(&meta)?;
        let ro_ctx = ReadOnlyContext::new(meta, store);
        let analyze = self
            .analyze_hooks
            .run((), &ro_ctx, |(), ctx| self.execute_analyzers(ctx))?;

        let brief = if let Some(synth) = &self.brief_synthesizer {
            let input = BriefStageInput {
                findings: analyze.findings.clone(),
                ruled_out: analyze.ruled_out.clone(),
                verification: analyze.verification.clone(),
            };
            Some(
                self.brief_hooks
                    .run(input, &ro_ctx, |bin, ctx| synth.synthesize(bin, ctx))?,
            )
        } else {
            None
        };

        let action_gate = if let (Some(brief_val), Some(planner)) = (&brief, &self.action_planner) {
            let (visible_brief, shadow_findings, disabled_findings) =
                partition_brief_findings(brief_val, &ro_ctx.policy().policy);
            let visibility = planner.finding_visibility();
            let planner_brief = match visibility {
                ActionVisibility::VisibleOnly => &visible_brief,
                ActionVisibility::AllFindings => brief_val,
            };
            let plan = planner.plan_actions(planner_brief, &ro_ctx)?;
            Some(apply_policy_gate(
                plan,
                visibility,
                shadow_findings,
                disabled_findings,
                &ro_ctx.policy().policy,
            ))
        } else {
            None
        };

        Ok(ReviewRunReport {
            run_id,
            subject,
            revision,
            policy_hash,
            gather,
            analyze,
            brief,
            action_gate,
            artifacts: ro_ctx.view(ContextScope::Full).list_meta(),
        })
    }

    fn execute_gather_plugins(
        &self,
        meta: &RunMeta<D>,
    ) -> Result<(GatherStageOutput, TypedBlobStore), StageError> {
        let mut store = TypedBlobStore::new();
        let mut slots = Vec::with_capacity(self.gather_plugins.len());
        let mut pending = Vec::new();

        for (idx, plugin) in self.gather_plugins.iter().enumerate() {
            let plugin_id = plugin.id();
            let plugin_version = plugin.version();
            let declared = plugin.declares()?;
            let cache_key = plugin.cache_input_hash(meta).map(|input_hash| {
                CacheKey::derive_gather(
                    &meta.subject,
                    &meta.revision,
                    &plugin_id,
                    &plugin_version,
                    &meta.policy.hash,
                    &input_hash,
                )
            });

            if let (Some(cache), Some(key)) = (&self.gather_cache, &cache_key)
                && let Some(bundle) = cache.get(key)?
            {
                let produced = store.import_bundle(&bundle, Some(&plugin_id))?;
                validate_gather_contract(&plugin_id, &declared, &produced)?;
                slots.push(GatherSlot::Cached(GatherCallOutput {
                    plugin_id,
                    plugin_version,
                    produced,
                    from_cache: true,
                }));
                continue;
            }

            pending.push(idx);
            slots.push(GatherSlot::Pending {
                idx,
                plugin_id,
                plugin_version,
                declared,
                cache_key,
            });
        }

        let tasks: Vec<_> = pending
            .iter()
            .map(|&idx| {
                let plugin = self.gather_plugins.get(idx).map(Box::as_ref);
                move || -> Result<(usize, ArtifactBatch), StageError> {
                    let p = plugin.ok_or_else(|| {
                        StageError::execution("gather", "invalid pending gather plugin index")
                    })?;
                    Ok((idx, p.gather(meta)?))
                }
            })
            .collect();
        let mut results: BTreeMap<usize, Result<ArtifactBatch, StageError>> = BTreeMap::new();
        for (idx, res) in pending.into_iter().zip(run_parallel("gather", tasks)?) {
            results.insert(idx, res.map(|(_, batch)| batch));
        }

        let mut calls = Vec::with_capacity(slots.len());
        for slot in slots {
            match slot {
                GatherSlot::Cached(out) => calls.push(out),
                GatherSlot::Pending {
                    idx,
                    plugin_id,
                    plugin_version,
                    declared,
                    cache_key,
                } => {
                    let batch = results.remove(&idx).ok_or_else(|| {
                        StageError::execution("gather", "missing parallel gather result")
                    })??;
                    let produced = store.commit_batch(batch, &plugin_id)?;
                    validate_gather_contract(&plugin_id, &declared, &produced)?;
                    if let (Some(cache), Some(key)) = (&self.gather_cache, cache_key) {
                        let keys: Vec<_> = produced.iter().map(|m| m.key.clone()).collect();
                        cache.put(key, store.export_bundle(&keys)?)?;
                    }
                    calls.push(GatherCallOutput {
                        plugin_id,
                        plugin_version,
                        produced,
                        from_cache: false,
                    });
                }
            }
        }
        Ok((GatherStageOutput { calls }, store))
    }

    fn execute_analyzers(
        &self,
        ctx: &ReadOnlyContext<D>,
    ) -> Result<AnalyzeStageOutput<D>, StageError> {
        let meta = ctx.meta();
        let tasks: Vec<_> = self
            .analyzers
            .iter()
            .map(|a| {
                let analyzer = &**a;
                let artifacts = ctx.view(analyzer.context_scope());
                move || analyzer.analyze(meta, artifacts)
            })
            .collect();
        let raw_outputs: Vec<Result<AnalyzerOutput<D>, StageError>> =
            run_parallel("analyze", tasks)?;

        let mut per_analyzer = Vec::with_capacity(self.analyzers.len());
        let mut merged: BTreeMap<Fingerprint, Finding<D>> = BTreeMap::new();
        let mut order: Vec<Fingerprint> = Vec::new();
        let mut ruled_out = Vec::new();

        for (analyzer, out_res) in self.analyzers.iter().zip(raw_outputs) {
            let out = out_res?;
            let expected_id = analyzer.id();
            if out.plugin_id != expected_id {
                return Err(StageError::AnalyzerPluginIdMismatch {
                    expected: expected_id,
                    actual: out.plugin_id,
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

        let findings = order
            .into_iter()
            .filter_map(|fp| merged.remove(&fp))
            .collect();
        Ok(AnalyzeStageOutput {
            per_analyzer,
            findings,
            ruled_out,
            verification: VerificationStatus::NotRun,
        })
    }

    /// Runs Stage 6 Improve over historical `outcomes` against `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if no [`Improver`] is registered or if the improver fails.
    pub fn run_improve(
        &self,
        outcomes: &[OutcomeEvent],
        policy: &Policy<D>,
    ) -> Result<ImproveOutput<D>, StageError> {
        let Some(improver) = &self.improver else {
            return Err(StageError::execution(
                "improve",
                "no Improver registered on TriageEngine",
            ));
        };
        improver.propose(outcomes, &policy.snapshot())
    }
}

fn run_parallel<R, F>(
    stage: &'static str,
    tasks: Vec<F>,
) -> Result<Vec<Result<R, StageError>>, StageError>
where
    R: Send,
    F: FnOnce() -> Result<R, StageError> + Send,
{
    if tasks.len() <= 1 {
        return Ok(tasks.into_iter().map(|t| t()).collect());
    }
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(tasks.len());
        for task in tasks {
            let handle = std::thread::Builder::new()
                .spawn_scoped(scope, task)
                .map_err(|err| {
                    StageError::execution(stage, format!("failed to spawn worker thread: {err}"))
                })?;
            handles.push(handle);
        }
        Ok(handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(StageError::execution(stage, "worker thread panicked")))
            })
            .collect())
    })
}

fn validate_gather_contract(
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

fn partition_brief_findings<D: TriageDomain>(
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
        blocking: brief.blocking,
        outcome: brief.outcome.clone(),
        summary: brief.summary.clone(),
        findings: visible,
        open_questions: brief.open_questions.clone(),
        renderable_keys: brief.renderable_keys.clone(),
    };
    (visible_brief, shadow, disabled)
}

fn apply_policy_gate<D: TriageDomain>(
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
