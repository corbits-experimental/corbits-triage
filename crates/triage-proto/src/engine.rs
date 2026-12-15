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
use crate::hooks::{PreHookControl, StageError, StageHooks};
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

#[derive(Debug)]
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

/// Cache-missed Stage 2 Gather plugin task awaiting host execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatherTask {
    pub plugin_idx: usize,
    pub plugin_id: PluginId,
}

/// Host execution result for one [`GatherTask`] passed to [`ReviewSession::apply_gather_outputs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatherTaskOutput {
    pub plugin_idx: usize,
    pub batch: ArtifactBatch,
}

/// Stage 3 Analyzer task awaiting host execution against [`ReviewSession::context`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzeTask {
    pub analyzer_idx: usize,
    pub plugin_id: PluginId,
}

/// Host execution result for one [`AnalyzeTask`] passed to [`ReviewSession::apply_analyze_outputs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzeTaskOutput<D: TriageDomain> {
    pub analyzer_idx: usize,
    pub output: AnalyzerOutput<D>,
}

/// Next host action required to advance a [`ReviewSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewStep<D: TriageDomain> {
    /// Execute each cache-missed [`GatherTask`] and pass the batches to
    /// [`ReviewSession::apply_gather_outputs`].
    RunGather(Vec<GatherTask>),
    /// Execute each [`AnalyzeTask`] against [`ReviewSession::context`] and pass the outputs to
    /// [`ReviewSession::apply_analyze_outputs`].
    RunAnalyze(Vec<AnalyzeTask>),
    /// Stages 2 through 5 completed cleanly with the final [`ReviewRunReport`].
    Done(Box<ReviewRunReport<D>>),
}

#[derive(Debug)]
enum SessionPhase<D: TriageDomain> {
    Gathering {
        store: TypedBlobStore,
        slots: Vec<GatherSlot>,
    },
    Analyzing {
        gather: GatherStageOutput,
        context: ReadOnlyContext<D>,
    },
    Done {
        context: ReadOnlyContext<D>,
    },
    Failed,
}

/// Pure Sans-I/O step machine driving Stages 2 through 5 for a single review run.
///
/// Hosts (synchronous `std::thread::scope`, `tokio`, Cloudflare `workerd`, or Corbits Core)
/// inspect [`ReviewSession::next_step`], execute Gather or Analyze batches using their own
/// concurrency runtime, and feed outputs back through [`ReviewSession::apply_gather_outputs`]
/// and [`ReviewSession::apply_analyze_outputs`].
#[derive(Debug)]
pub struct ReviewSession<'a, D: TriageDomain> {
    engine: &'a TriageEngine<D>,
    meta: RunMeta<D>,
    phase: SessionPhase<D>,
    step: ReviewStep<D>,
}

impl<D: TriageDomain> ReviewSession<'_, D> {
    /// Returns immutable metadata for this review run.
    #[must_use]
    pub const fn meta(&self) -> &RunMeta<D> {
        &self.meta
    }

    /// Returns the frozen [`ReadOnlyContext`] once Stage 2 Gather has finished.
    #[must_use]
    pub const fn context(&self) -> Option<&ReadOnlyContext<D>> {
        match &self.phase {
            SessionPhase::Analyzing { context, .. } | SessionPhase::Done { context } => {
                Some(context)
            }
            SessionPhase::Gathering { .. } | SessionPhase::Failed => None,
        }
    }

    /// Returns the next host action required to advance this session.
    #[must_use]
    pub const fn next_step(&self) -> &ReviewStep<D> {
        &self.step
    }

    /// Executes one pending Gather plugin by index against [`Self::meta`].
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the session is not awaiting Gather, `plugin_idx` is not
    /// pending, or the plugin fails.
    pub fn execute_gather_task(&self, plugin_idx: usize) -> Result<GatherTaskOutput, StageError> {
        if !matches!(self.phase, SessionPhase::Gathering { .. }) {
            return Err(StageError::execution(
                "gather",
                "cannot execute gather task while session is not in gathering phase",
            ));
        }
        let ReviewStep::RunGather(tasks) = &self.step else {
            return Err(StageError::execution(
                "gather",
                "cannot execute gather task while session is not awaiting gather",
            ));
        };
        if !tasks.iter().any(|task| task.plugin_idx == plugin_idx) {
            return Err(StageError::execution(
                "gather",
                format!("gather plugin index {plugin_idx} is not pending in this session"),
            ));
        }
        let plugin = self.engine.gather_plugins.get(plugin_idx).ok_or_else(|| {
            StageError::execution(
                "gather",
                format!("invalid gather plugin index {plugin_idx}"),
            )
        })?;
        let batch = plugin.gather(&self.meta)?;
        Ok(GatherTaskOutput { plugin_idx, batch })
    }

    /// Executes one active Analyzer by index against the scope-enforced [`Self::context`].
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the session is not awaiting Analyze, `analyzer_idx` is not
    /// active, or the analyzer fails.
    pub fn execute_analyze_task(
        &self,
        analyzer_idx: usize,
    ) -> Result<AnalyzeTaskOutput<D>, StageError> {
        let SessionPhase::Analyzing { context, .. } = &self.phase else {
            return Err(StageError::execution(
                "analyze",
                "cannot execute analyze task while session is not in analyzing phase",
            ));
        };
        let ReviewStep::RunAnalyze(tasks) = &self.step else {
            return Err(StageError::execution(
                "analyze",
                "cannot execute analyze task while session is not awaiting analyze",
            ));
        };
        if !tasks.iter().any(|task| task.analyzer_idx == analyzer_idx) {
            return Err(StageError::execution(
                "analyze",
                format!("analyzer index {analyzer_idx} is not active in this session"),
            ));
        }
        let analyzer = self.engine.analyzers.get(analyzer_idx).ok_or_else(|| {
            StageError::execution("analyze", format!("invalid analyzer index {analyzer_idx}"))
        })?;
        let artifacts = context.view(analyzer.context_scope());
        let output = analyzer.analyze(context.meta(), artifacts)?;
        Ok(AnalyzeTaskOutput {
            analyzer_idx,
            output,
        })
    }

    /// Commits host-computed [`GatherTaskOutput`] batches, updates [`GatherCache`], freezes
    /// [`ReadOnlyContext`], and advances into Stage 3 Analyze (or straight to [`ReviewStep::Done`]
    /// on pre-hook short-circuit or zero analyzers).
    ///
    /// Outputs may arrive in any order; artifacts and call metadata are committed in plugin
    /// registration order.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the session is not awaiting Gather, any pending plugin index is
    /// missing, duplicated, or unexpected, artifact contract validation or caching fails, or a
    /// downstream hook/stage fails.
    pub fn apply_gather_outputs(
        &mut self,
        outputs: Vec<GatherTaskOutput>,
    ) -> Result<(), StageError> {
        if !matches!(self.phase, SessionPhase::Gathering { .. }) {
            return Err(StageError::execution(
                "gather",
                "cannot apply gather outputs while session is not in gathering phase",
            ));
        }
        let ReviewStep::RunGather(tasks) = &self.step else {
            return Err(StageError::execution(
                "gather",
                "cannot apply gather outputs while session is not awaiting gather",
            ));
        };
        let expected: BTreeSet<usize> = tasks.iter().map(|t| t.plugin_idx).collect();
        let mut results: BTreeMap<usize, ArtifactBatch> = BTreeMap::new();
        for out in outputs {
            if !expected.contains(&out.plugin_idx) {
                return Err(StageError::execution(
                    "gather",
                    format!(
                        "unexpected gather output for plugin index {}",
                        out.plugin_idx
                    ),
                ));
            }
            if results.insert(out.plugin_idx, out.batch).is_some() {
                return Err(StageError::execution(
                    "gather",
                    format!(
                        "duplicate gather output for plugin index {}",
                        out.plugin_idx
                    ),
                ));
            }
        }
        for idx in &expected {
            if !results.contains_key(idx) {
                return Err(StageError::execution(
                    "gather",
                    format!("missing gather output for plugin index {idx}"),
                ));
            }
        }

        let SessionPhase::Gathering { mut store, slots } =
            std::mem::replace(&mut self.phase, SessionPhase::Failed)
        else {
            return Err(StageError::execution(
                "gather",
                "review session is not in gathering phase",
            ));
        };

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
                        StageError::execution("gather", "missing gather output for pending slot")
                    })?;
                    let produced = store.commit_batch(batch, &plugin_id)?;
                    validate_gather_contract(&plugin_id, &declared, &produced)?;
                    if let (Some(cache), Some(key)) = (&self.engine.gather_cache, cache_key) {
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

        let context = ReadOnlyContext::new(self.meta.clone(), store);
        self.enter_analyze(GatherStageOutput { calls }, context)
    }

    /// Merges host-computed [`AnalyzeTaskOutput`] results, runs Stage 3 post-hooks, Stage 4
    /// Brief, and Stage 5 Action Gate, and advances to [`ReviewStep::Done`].
    ///
    /// Outputs may arrive in any order; findings and analyzer results are merged in analyzer
    /// registration order.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the session is not awaiting Analyze, any analyzer index is
    /// missing, duplicated, or unexpected, namespace validation fails, or any post-hook or
    /// downstream stage fails.
    pub fn apply_analyze_outputs(
        &mut self,
        outputs: Vec<AnalyzeTaskOutput<D>>,
    ) -> Result<(), StageError> {
        if !matches!(self.phase, SessionPhase::Analyzing { .. }) {
            return Err(StageError::execution(
                "analyze",
                "cannot apply analyze outputs while session is not in analyzing phase",
            ));
        }
        let ReviewStep::RunAnalyze(tasks) = &self.step else {
            return Err(StageError::execution(
                "analyze",
                "cannot apply analyze outputs while session is not awaiting analyze",
            ));
        };
        let expected: BTreeSet<usize> = tasks.iter().map(|t| t.analyzer_idx).collect();
        let mut results: BTreeMap<usize, AnalyzerOutput<D>> = BTreeMap::new();
        for out in outputs {
            if !expected.contains(&out.analyzer_idx) {
                return Err(StageError::execution(
                    "analyze",
                    format!(
                        "unexpected analyze output for analyzer index {}",
                        out.analyzer_idx
                    ),
                ));
            }
            if results.insert(out.analyzer_idx, out.output).is_some() {
                return Err(StageError::execution(
                    "analyze",
                    format!(
                        "duplicate analyze output for analyzer index {}",
                        out.analyzer_idx
                    ),
                ));
            }
        }
        for idx in &expected {
            if !results.contains_key(idx) {
                return Err(StageError::execution(
                    "analyze",
                    format!("missing analyze output for analyzer index {idx}"),
                ));
            }
        }

        let merged = self.engine.merge_analyze_outputs(results)?;
        let SessionPhase::Analyzing { gather, context } =
            std::mem::replace(&mut self.phase, SessionPhase::Failed)
        else {
            return Err(StageError::execution(
                "analyze",
                "review session is not in analyzing phase",
            ));
        };

        let analyze = self.engine.analyze_hooks.run_post(&(), merged, &context)?;
        self.finish_into_done(gather, analyze, context)
    }

    /// Consumes a completed session and returns its [`ReviewRunReport`] without cloning.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if the session has not yet reached [`ReviewStep::Done`].
    pub fn into_report(self) -> Result<ReviewRunReport<D>, StageError> {
        match self.step {
            ReviewStep::Done(report) => Ok(*report),
            ReviewStep::RunGather(_) | ReviewStep::RunAnalyze(_) => Err(StageError::execution(
                "review",
                "cannot take report before review session reaches Done",
            )),
        }
    }

    fn enter_analyze(
        &mut self,
        gather: GatherStageOutput,
        context: ReadOnlyContext<D>,
    ) -> Result<(), StageError> {
        match self.engine.analyze_hooks.run_pre(&mut (), &context)? {
            PreHookControl::ShortCircuitSkipPost(analyze) => {
                self.finish_into_done(gather, analyze, context)
            }
            PreHookControl::ShortCircuit(out) => {
                let analyze = self.engine.analyze_hooks.run_post(&(), out, &context)?;
                self.finish_into_done(gather, analyze, context)
            }
            PreHookControl::Continue => {
                if self.engine.analyzers.is_empty() {
                    let empty = AnalyzeStageOutput {
                        per_analyzer: Vec::new(),
                        findings: Vec::new(),
                        ruled_out: Vec::new(),
                        verification: VerificationStatus::NotRun,
                    };
                    let analyze = self.engine.analyze_hooks.run_post(&(), empty, &context)?;
                    return self.finish_into_done(gather, analyze, context);
                }
                let tasks = self
                    .engine
                    .analyzers
                    .iter()
                    .enumerate()
                    .map(|(analyzer_idx, analyzer)| AnalyzeTask {
                        analyzer_idx,
                        plugin_id: analyzer.id(),
                    })
                    .collect();
                self.phase = SessionPhase::Analyzing { gather, context };
                self.step = ReviewStep::RunAnalyze(tasks);
                Ok(())
            }
        }
    }

    fn finish_into_done(
        &mut self,
        gather: GatherStageOutput,
        analyze: AnalyzeStageOutput<D>,
        context: ReadOnlyContext<D>,
    ) -> Result<(), StageError> {
        let report = self.engine.finish_review(gather, analyze, &context)?;
        self.phase = SessionPhase::Done { context };
        self.step = ReviewStep::Done(Box::new(report));
        Ok(())
    }
}

/// Complete report for one review pipeline execution (Stages 2 through 5).
#[derive(Debug, Clone, PartialEq, Eq)]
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
                    reviews.push(self.run_review_with_snapshot(plan.clone(), snapshot.clone())?);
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

    /// Starts a pure Sans-I/O [`ReviewSession`] for `plan` under `policy`.
    ///
    /// Runs pre-flight configuration validation, checks [`GatherCache`] hits, and returns a
    /// session ready for the caller to drive step-by-step.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if configuration validation, cache import, contract validation, or
    /// any immediate hook/stage fails.
    pub fn start_review(
        &self,
        plan: ReviewPlan<D>,
        policy: &Policy<D>,
    ) -> Result<ReviewSession<'_, D>, StageError> {
        self.start_review_with_snapshot(plan, policy.snapshot())
    }

    /// Starts a pure Sans-I/O [`ReviewSession`] using a precomputed [`PolicySnapshot`].
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if configuration validation, cache import, contract validation, or
    /// any immediate hook/stage fails.
    pub fn start_review_with_snapshot(
        &self,
        plan: ReviewPlan<D>,
        policy_snapshot: PolicySnapshot<D>,
    ) -> Result<ReviewSession<'_, D>, StageError> {
        self.validate_configuration()?;
        let meta = RunMeta::from_plan(plan, policy_snapshot);
        let mut store = TypedBlobStore::new();
        let mut slots = Vec::with_capacity(self.gather_plugins.len());
        let mut pending = Vec::new();

        for (idx, plugin) in self.gather_plugins.iter().enumerate() {
            let plugin_id = plugin.id();
            let plugin_version = plugin.version();
            let declared = plugin.declares()?;
            let cache_key = plugin.cache_input_hash(&meta).map(|input_hash| {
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

            pending.push(GatherTask {
                plugin_idx: idx,
                plugin_id: plugin_id.clone(),
            });
            slots.push(GatherSlot::Pending {
                idx,
                plugin_id,
                plugin_version,
                declared,
                cache_key,
            });
        }

        if !pending.is_empty() {
            return Ok(ReviewSession {
                engine: self,
                meta,
                phase: SessionPhase::Gathering { store, slots },
                step: ReviewStep::RunGather(pending),
            });
        }

        let mut calls = Vec::with_capacity(slots.len());
        for slot in slots {
            if let GatherSlot::Cached(out) = slot {
                calls.push(out);
            }
        }
        let context = ReadOnlyContext::new(meta.clone(), store);
        let mut session = ReviewSession {
            engine: self,
            meta,
            phase: SessionPhase::Failed,
            step: ReviewStep::RunGather(Vec::new()),
        };
        session.enter_analyze(GatherStageOutput { calls }, context)?;
        Ok(session)
    }

    fn run_review_with_snapshot(
        &self,
        plan: ReviewPlan<D>,
        policy_snapshot: PolicySnapshot<D>,
    ) -> Result<ReviewRunReport<D>, StageError> {
        let mut session = self.start_review_with_snapshot(plan, policy_snapshot)?;
        loop {
            match session.next_step() {
                ReviewStep::RunGather(tasks) => {
                    let indices: Vec<usize> = tasks.iter().map(|t| t.plugin_idx).collect();
                    let session_ref = &session;
                    let jobs = indices
                        .into_iter()
                        .map(|idx| move || session_ref.execute_gather_task(idx))
                        .collect();
                    let outputs = run_parallel_indexed("gather", jobs)?;
                    session.apply_gather_outputs(outputs)?;
                }
                ReviewStep::RunAnalyze(tasks) => {
                    let indices: Vec<usize> = tasks.iter().map(|t| t.analyzer_idx).collect();
                    let session_ref = &session;
                    let jobs = indices
                        .into_iter()
                        .map(|idx| move || session_ref.execute_analyze_task(idx))
                        .collect();
                    let outputs = run_parallel_indexed("analyze", jobs)?;
                    session.apply_analyze_outputs(outputs)?;
                }
                ReviewStep::Done(_) => return session.into_report(),
            }
        }
    }

    fn merge_analyze_outputs(
        &self,
        mut outputs: BTreeMap<usize, AnalyzerOutput<D>>,
    ) -> Result<AnalyzeStageOutput<D>, StageError> {
        let mut per_analyzer = Vec::with_capacity(self.analyzers.len());
        let mut merged: BTreeMap<Fingerprint, Finding<D>> = BTreeMap::new();
        let mut order: Vec<Fingerprint> = Vec::new();
        let mut ruled_out = Vec::new();

        for (idx, analyzer) in self.analyzers.iter().enumerate() {
            let out = outputs.remove(&idx).ok_or_else(|| {
                StageError::execution("analyze", format!("missing analyze output for index {idx}"))
            })?;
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

    fn finish_review(
        &self,
        gather: GatherStageOutput,
        analyze: AnalyzeStageOutput<D>,
        ro_ctx: &ReadOnlyContext<D>,
    ) -> Result<ReviewRunReport<D>, StageError> {
        let brief = if let Some(synth) = &self.brief_synthesizer {
            let input = BriefStageInput {
                findings: analyze.findings.clone(),
                ruled_out: analyze.ruled_out.clone(),
                verification: analyze.verification.clone(),
            };
            Some(
                self.brief_hooks
                    .run(input, ro_ctx, |bin, ctx| synth.synthesize(bin, ctx))?,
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
            let plan = planner.plan_actions(planner_brief, ro_ctx)?;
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
            run_id: ro_ctx.run_id().clone(),
            subject: ro_ctx.subject().clone(),
            revision: ro_ctx.revision().clone(),
            policy_hash: ro_ctx.policy().hash.clone(),
            gather,
            analyze,
            brief,
            action_gate,
            artifacts: ro_ctx.view(ContextScope::Full).list_meta(),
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

#[cfg(not(target_arch = "wasm32"))]
fn run_parallel_indexed<R, F>(stage: &'static str, tasks: Vec<F>) -> Result<Vec<R>, StageError>
where
    R: Send,
    F: FnOnce() -> Result<R, StageError> + Send,
{
    if tasks.len() <= 1 {
        return tasks.into_iter().map(|t| t()).collect();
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
        let joined: Vec<Result<R, StageError>> = handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(StageError::execution(stage, "worker thread panicked")))
            })
            .collect();
        joined.into_iter().collect()
    })
}

#[cfg(target_arch = "wasm32")]
fn run_parallel_indexed<R, F>(_stage: &'static str, tasks: Vec<F>) -> Result<Vec<R>, StageError>
where
    R: Send,
    F: FnOnce() -> Result<R, StageError> + Send,
{
    tasks.into_iter().map(|t| t()).collect()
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
