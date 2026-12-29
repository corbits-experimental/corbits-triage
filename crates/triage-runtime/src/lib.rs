//! Core workflows for Triage. Plugins own review decisions. Core schedules
//! the work, records each result, and supplies those results on replay.
use std::sync::Arc;

use corbits_core::{
    Failure, Flow, LocalRuntime, Shape, Shaped, Tool, ToolName, Workflow, workflow::at_most,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use triage_proto::{
    artifact::{ArtifactBundle, TypedBlobStore},
    domain::{AnalyzerOutput, OutcomeEvent, Policy, TriageDomain},
    hooks::{PreHookControl, StageError},
    keys::{CacheKey, ContentHash},
    registry::{PluginRegistry, ReviewRunReport, validate_gather_contract},
    stages::{
        AnalyzeStageOutput, Brief, GatherCallOutput, GatherStageOutput, ImproveOutput,
        ReadOnlyContext, RunMeta,
    },
};

#[derive(Serialize, Deserialize)]
struct Input<T> {
    data: T,
}

impl<T> Shaped for Input<T> {
    fn shape() -> Shape {
        Shape::object().required("data", Shape::any()).into()
    }
}

fn failure(error: impl std::fmt::Display) -> Failure {
    Failure::new("triage", error.to_string())
}

// Tools implement synchronous plugin contracts. Keep their blocking IO off
// the Core executor, including when several analyzers run at once.
fn plugin<I, O>(
    name: &'static str,
    apply: impl Fn(I) -> Result<O, StageError> + Send + Sync + 'static,
) -> Tool
where
    I: Send + DeserializeOwned + 'static,
    O: Send + Serialize + 'static,
{
    let apply = Arc::new(apply);
    Tool::new(
        ToolName::<Input<I>, Result<O, StageError>>::new(name),
        name,
        move |input: Input<I>| {
            let apply = Arc::clone(&apply);
            async move {
                tokio::task::spawn_blocking(move || apply(input.data))
                    .await
                    .map_err(failure)
            }
        },
    )
}

// Keep typed values at the workflow boundary. Core stores large arguments
// and results in its blob store and rehomes them when a review is forked.
#[derive(Clone, Serialize, Deserialize)]
struct Evidence {
    call: GatherCallOutput,
    bundle: ArtifactBundle,
}

fn gather<D: TriageDomain>(
    registry: &PluginRegistry<D>,
    meta: &RunMeta<D>,
    idx: usize,
) -> Result<Evidence, StageError> {
    let source = registry
        .gather_plugins
        .get(idx)
        .ok_or_else(|| StageError::fatal("gather", "unknown plugin"))?;
    let plugin_id = source.id();
    let plugin_version = source.version();
    let cached = registry.gather_cache.as_ref().and_then(|cache| {
        source.cache_input_hash(meta).map(|hash| {
            (
                cache,
                CacheKey::derive_gather(
                    &meta.subject,
                    &meta.revision,
                    &plugin_id,
                    &plugin_version,
                    &meta.policy.hash,
                    &hash,
                ),
            )
        })
    });
    let declared = source.declares()?;
    let mut store = TypedBlobStore::new();
    let (produced, bundle, from_cache) = if let Some((cache, key)) = &cached
        && let Some(bundle) = cache.get(key)?
    {
        let produced = store.import_bundle(&bundle, Some(&plugin_id))?;
        validate_gather_contract(&plugin_id, &declared, &produced)?;
        (produced, bundle, true)
    } else {
        let produced = store.commit_batch(source.gather(meta)?, &plugin_id)?;
        validate_gather_contract(&plugin_id, &declared, &produced)?;
        let keys = produced.iter().map(|m| m.key.clone()).collect::<Vec<_>>();
        let bundle = store.export_bundle(&keys)?;
        if let Some((cache, key)) = cached {
            cache.put(key, bundle.clone())?;
        }
        (produced, bundle, false)
    };
    Ok(Evidence {
        call: GatherCallOutput {
            plugin_id,
            plugin_version,
            produced,
            from_cache,
        },
        bundle,
    })
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::ReviewContext: Serialize",
    deserialize = "D::ReviewContext: DeserializeOwned"
))]
struct ReviewInput<D: TriageDomain> {
    meta: RunMeta<D>,
    evidence: Vec<Evidence>,
}

impl<D: TriageDomain> ReviewInput<D> {
    fn context(&self) -> Result<ReadOnlyContext<D>, StageError> {
        let mut store = TypedBlobStore::new();
        for e in &self.evidence {
            store.import_bundle(&e.bundle, Some(&e.call.plugin_id))?;
        }
        Ok(ReadOnlyContext::new(self.meta.clone(), store))
    }
}

/// Core commits the last analyzer result and the next tool request in one
/// batch. A signal creates a durable fork point with no tools in flight.
pub const VERIFY: corbits_core::SignalName<()> =
    corbits_core::SignalName::new("verification-ready");

/// Resume the review at its verification checkpoint and read the outcome.
///
/// # Errors
/// Returns the domain rejection or Core failure for this run.
pub async fn finish<D: TriageDomain>(
    run: &corbits_core::Run,
) -> Result<ReviewRunReport<D>, StageError>
where
    D::BriefOutcome: DeserializeOwned,
    D::OutboundAction: DeserializeOwned,
{
    let mut report = run.settled().await.map_err(runtime_error)?;
    if report.waiting_on == Some(corbits_core::WaitingOn::Signal) {
        run.signal(VERIFY, ()).await.map_err(runtime_error)?;
        report = run.settled().await.map_err(runtime_error)?;
    }
    if let Some(waiting) = report.waiting_on {
        return Err(runtime_error(format!(
            "Review {} is waiting for {waiting:?}. Check the recorded workflow before resuming.",
            run.id()
        )));
    }
    run.output::<Result<_, StageError>>()
        .await
        .map_err(runtime_error)?
}

/// Register one durable review workflow. Call [`finish`] to drive verification. The input is a routed review plan
/// and its policy snapshot. A new registry version must identify new plugins.
#[must_use]
pub fn review<D>(name: &str, registry: &Arc<PluginRegistry<D>>) -> Workflow
where
    D: TriageDomain + Send + Sync,
    D::ReviewContext: Serialize + DeserializeOwned,
    D::BriefOutcome: Serialize + DeserializeOwned,
    D::OutboundAction: Serialize + DeserializeOwned,
{
    let sources = Arc::clone(registry);
    let pre = Arc::clone(registry);
    let analyzers = Arc::clone(registry);
    let verifier = Arc::clone(registry);
    let brief = Arc::clone(registry);
    let planner = Arc::clone(registry);
    let modules = Arc::clone(registry);
    Workflow::new(name, "1", move |flow, meta| {
        let modules = Arc::clone(&modules);
        async move {
            match pipeline(flow, meta, modules).await {
                Ok(report) => Ok(Ok(report)),
                Err(ReviewError::Rejected(reason)) => Ok(Err(reason)),
                Err(ReviewError::Core(error)) => Err(error),
            }
        }
    })
    .tool(plugin("gather", move |(meta, idx)| {
        gather(&sources, &meta, idx)
    }))
    .tool(plugin("prepare", move |input: ReviewInput<D>| {
        pre.analyze_hooks.run_pre(&mut (), &input.context()?)
    }))
    .tool(plugin(
        "analyze",
        move |(input, idx): (ReviewInput<D>, usize)| {
            let analyzer = analyzers
                .analyzers
                .get(idx)
                .ok_or_else(|| StageError::fatal("analyze", "unknown analyzer"))?;
            let context = input.context()?;
            analyzer.analyze(context.meta(), context.view(analyzer.context_scope()))
        },
    ))
    .tool(plugin(
        "verify",
        move |(input, raw): (ReviewInput<D>, AnalyzeStageOutput<D>)| {
            verifier.analyze_hooks.run_post(&(), raw, &input.context()?)
        },
    ))
    .tool(plugin(
        "brief",
        move |(input, findings): (ReviewInput<D>, AnalyzeStageOutput<D>)| {
            brief.synthesize_brief(&findings, &input.context()?)
        },
    ))
    .tool(plugin(
        "plan",
        move |(input, summary): (ReviewInput<D>, Option<Brief<D>>)| {
            planner.plan_actions(summary.as_ref(), &input.context()?)
        },
    ))
}

enum ReviewError {
    Rejected(StageError),
    Core(Failure),
}
impl From<StageError> for ReviewError {
    fn from(e: StageError) -> Self {
        Self::Rejected(e)
    }
}
impl From<Failure> for ReviewError {
    fn from(e: Failure) -> Self {
        Self::Core(e)
    }
}

async fn pipeline<D>(
    flow: Flow,
    meta: RunMeta<D>,
    modules: Arc<PluginRegistry<D>>,
) -> Result<ReviewRunReport<D>, ReviewError>
where
    D: TriageDomain + Send + Sync,
    D::ReviewContext: Serialize + DeserializeOwned,
    D::BriefOutcome: Serialize + DeserializeOwned,
    D::OutboundAction: Serialize + DeserializeOwned,
{
    let sources = modules
        .gather_plugins
        .iter()
        .enumerate()
        .map(|(i, source)| {
            flow.call_tool("gather", &Input { data: (&meta, i) })
                .named(format!("gather/{}", source.id()))
        });
    let evidence = at_most(sources.len(), sources)
        .await
        .into_iter()
        .collect::<Result<Vec<Result<Evidence, StageError>>, _>>()?
        .into_iter()
        .collect::<Result<_, _>>()?;
    let input = ReviewInput { meta, evidence };
    let prepared: PreHookControl<AnalyzeStageOutput<D>> = flow
        .call_tool::<_, Result<_, StageError>>("prepare", &Input { data: &input })
        .await??;
    let skip_verify = matches!(prepared, PreHookControl::ShortCircuitSkipPost(_));
    let raw = match prepared {
        PreHookControl::Continue => {
            let tasks = modules.analyzers.iter().enumerate().map(|(i, lens)| {
                flow.call_tool("analyze", &Input { data: (&input, i) })
                    .named(format!("analyze/{}", lens.id()))
            });
            let results: Vec<Result<Result<AnalyzerOutput<D>, StageError>, _>> =
                at_most(tasks.len(), tasks).await;
            let outputs = results
                .into_iter()
                .enumerate()
                .map(|(i, result)| result.map(|value| (i, value)))
                .collect::<Result<_, Failure>>()?;
            modules.merge_analyze_outcomes(outputs)?
        }
        PreHookControl::ShortCircuit(out) | PreHookControl::ShortCircuitSkipPost(out) => out,
    };
    flow.signal(VERIFY).await?;
    let analyze = if skip_verify {
        raw
    } else {
        flow.call_tool::<_, Result<_, StageError>>(
            "verify",
            &Input {
                data: (&input, raw),
            },
        )
        .await??
    };
    let brief = flow
        .call_tool::<_, Result<_, StageError>>(
            "brief",
            &Input {
                data: (&input, &analyze),
            },
        )
        .await??;
    let action_gate = flow
        .call_tool::<_, Result<_, StageError>>(
            "plan",
            &Input {
                data: (&input, &brief),
            },
        )
        .await??;
    let mut artifacts: Vec<_> = input
        .evidence
        .iter()
        .flat_map(|e| e.call.produced.iter().cloned())
        .collect();
    artifacts.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(ReviewRunReport {
        run_id: input.meta.run_id,
        subject: input.meta.subject,
        revision: input.meta.revision,
        policy_hash: input.meta.policy.hash,
        gather: GatherStageOutput {
            calls: input.evidence.into_iter().map(|e| e.call).collect(),
        },
        analyze,
        brief,
        action_gate,
        artifacts,
    })
}

use std::borrow::Borrow;
use triage_proto::{
    domain::GateMode,
    registry::TriggerDispatchReport,
    stages::{RouteCommand, SuppressedAction, SuppressionReason},
};

/// Feedback is submitted separately, once a reviewer has acted on a review.
/// The workflow proposes policy updates. Only the caller can accept one.
#[must_use]
pub fn improve<D>(registry: &PluginRegistry<D>) -> Workflow
where
    D: TriageDomain + Send + Sync,
    D::PolicyPatch: Serialize + DeserializeOwned,
{
    let improver = registry.improver.clone();
    Workflow::new(
        "improve",
        "1",
        |flow, input: (Vec<OutcomeEvent>, Policy<D>)| async move {
            flow.call_tool::<_, Result<ImproveOutput<D>, StageError>>(
                "improve",
                &Input { data: input },
            )
            .await
        },
    )
    .tool(plugin(
        "improve",
        move |(outcomes, policy): (Vec<OutcomeEvent>, Policy<D>)| {
            improver
                .as_ref()
                .ok_or_else(|| StageError::execution("improve", "no Improver registered"))?
                .propose(&outcomes, &policy.snapshot())
        },
    ))
}

fn runtime_error(error: impl std::fmt::Display) -> StageError {
    StageError::fatal("workflow", error.to_string())
}

/// Native entry points for plugins and applications running a review in memory.
pub trait Review<D: TriageDomain> {
    /// # Errors
    /// Returns validation, routing or Core execution failures.
    fn handle_trigger(
        &self,
        trigger: impl Borrow<D::Trigger>,
        policy: &Policy<D>,
    ) -> Result<TriggerDispatchReport<D>, StageError>;
    /// # Errors
    /// Returns the failure of the Core feedback workflow.
    fn run_improve(
        &self,
        outcomes: &[OutcomeEvent],
        policy: &Policy<D>,
    ) -> Result<ImproveOutput<D>, StageError>;
}

fn local<T>(
    task: impl AsyncFnOnce(&LocalRuntime) -> Result<T, StageError>,
) -> Result<T, StageError> {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .map_err(runtime_error)?
        .block_on(async {
            let runtime = LocalRuntime::builder().build().map_err(runtime_error)?;
            let output = task(&runtime).await;
            runtime.shutdown().await;
            output
        })
}

impl<D> Review<D> for PluginRegistry<D>
where
    D: TriageDomain + Send + Sync,
    D::ReviewContext: Serialize + DeserializeOwned,
    D::BriefOutcome: Serialize + DeserializeOwned,
    D::OutboundAction: Serialize + DeserializeOwned,
    D::PolicyPatch: Serialize + DeserializeOwned,
{
    fn handle_trigger(
        &self,
        trigger: impl Borrow<D::Trigger>,
        policy: &Policy<D>,
    ) -> Result<TriggerDispatchReport<D>, StageError> {
        local(async |runtime| dispatch(runtime, self, trigger.borrow(), policy, Start::Fresh).await)
    }

    fn run_improve(
        &self,
        outcomes: &[OutcomeEvent],
        policy: &Policy<D>,
    ) -> Result<ImproveOutput<D>, StageError> {
        let job = improve(self);
        local(async |runtime| {
            let run = runtime
                .start(&job, (outcomes, policy))
                .await
                .map_err(runtime_error)?;
            run.output().await.map_err(runtime_error)?
        })
    }
}

/// The host chooses persistence. Only an explicit resume can reopen a workflow.
#[derive(Debug)]
pub enum Start {
    Fresh,
    Record {
        revision: ContentHash,
        settings: String,
    },
    Resume {
        revision: ContentHash,
    },
}

fn fingerprint<D: TriageDomain>(
    registry: &PluginRegistry<D>,
    meta: &RunMeta<D>,
    revision: &ContentHash,
) -> Result<Option<String>, StageError>
where
    D::ReviewContext: Serialize,
{
    let inputs = registry
        .gather_plugins
        .iter()
        .map(|plugin| {
            Some((
                plugin.id(),
                plugin.version(),
                plugin.cache_input_hash(meta)?,
            ))
        })
        .collect::<Option<Vec<_>>>();
    inputs
        .map(|inputs| {
            serde_json::to_vec(&(revision, meta, inputs))
                .map(|bytes| ContentHash::from_bytes(&bytes).to_string())
                .map_err(runtime_error)
        })
        .transpose()
}

/// Route a trigger on the supplied Core host.
///
/// # Errors
/// Returns routing, validation or workflow errors.
pub async fn dispatch<D>(
    runtime: &LocalRuntime,
    registry: &PluginRegistry<D>,
    trigger: &D::Trigger,
    policy: &Policy<D>,
    start: Start,
) -> Result<TriggerDispatchReport<D>, StageError>
where
    D: TriageDomain + Send + Sync,
    D::ReviewContext: Serialize + DeserializeOwned,
    D::BriefOutcome: Serialize + DeserializeOwned,
    D::OutboundAction: Serialize + DeserializeOwned,
{
    let snapshot = policy.snapshot();
    let route = registry.router.route(trigger, &snapshot)?;
    let mut report = TriggerDispatchReport {
        route,
        reviews: Vec::new(),
        direct_outbound: Vec::new(),
        direct_shadowed: Vec::new(),
        direct_dry_run: Vec::new(),
        started_workflows: Vec::new(),
        ignored_reasons: Vec::new(),
    };
    let registry = Arc::new(registry.clone());
    for cmd in &report.route.commands {
        match cmd {
            RouteCommand::RunReview(plan) => {
                registry.validate_configuration()?;
                let meta = RunMeta::from_plan(plan.clone(), snapshot.clone());
                let id = meta.run_id.to_string();
                let job = review(&format!("review/{id}"), &registry);
                let run = match &start {
                    Start::Fresh => runtime
                        .start(&job, meta)
                        .run_id(&id)
                        .await
                        .map_err(runtime_error)?,
                    Start::Record { revision, settings } => {
                        let key = fingerprint(&registry, &meta, revision)?;
                        let mut request = runtime
                            .start(&job, meta)
                            .run_id(&id)
                            .label("settings", settings);
                        if let Some(key) = key {
                            request = request.label("snapshot", key);
                        }
                        request.await.map_err(runtime_error)?
                    }
                    Start::Resume { revision } => {
                        let run = runtime.open(&id).await.map_err(runtime_error)?;
                        let state = run.state().await.map_err(runtime_error)?;
                        let key = fingerprint(&registry, &meta, revision)?.ok_or_else(|| {
                            runtime_error(
                                "Cannot verify the original gather inputs. Start a new review.",
                            )
                        })?;
                        if state
                            .status
                            .labels
                            .as_ref()
                            .and_then(|l| l.get("snapshot"))
                            .is_none_or(|saved| saved.as_str() != key)
                        {
                            return Err(runtime_error(
                                "The checkout, inputs or runtime changed. Restore them or start a new review.",
                            ));
                        }
                        runtime.serving().director(job).map_err(runtime_error)?;
                        run
                    }
                };
                report.reviews.push(finish::<D>(&run).await?);
            }
            RouteCommand::EmitOutbound(action) => match policy.gate_mode {
                GateMode::Active => report.direct_outbound.push(action.clone()),
                GateMode::ShadowOnly => report.direct_shadowed.push(SuppressedAction {
                    action: action.clone(),
                    reason: SuppressionReason::GateShadowOnly,
                }),
                GateMode::DryRun => report.direct_dry_run.push(SuppressedAction {
                    action: action.clone(),
                    reason: SuppressionReason::GateDryRun,
                }),
            },
            RouteCommand::StartWorkflow(request) => report.started_workflows.push(request.clone()),
            RouteCommand::Ignore { reason } => report.ignored_reasons.push(reason.clone()),
        }
    }
    Ok(report)
}
