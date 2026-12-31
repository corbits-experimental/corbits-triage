//! Core workflows for Triage. Plugins own review decisions. Core schedules
//! the work, records each result, and supplies those results on replay.
use std::sync::Arc;

use corbits_core::{
    Failure, Flow, Gate, GateAnswer, LocalRuntime, Shape, Shaped, Tool, ToolName, ToolUse,
    Workflow, ports::driven::Bytes, workflow::at_most,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use triage_proto::{
    artifact::{ArtifactBundle, TypedBlobStore},
    domain::{AnalyzerOutput, OutcomeEvent, Policy, TriageDomain},
    hooks::{PreHookControl, StageError},
    keys::{CacheKey, ContentHash, PluginId},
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
    apply: impl Fn(I, &Bytes) -> Result<O, ReviewError> + Send + Sync + 'static,
) -> Tool
where
    I: Send + DeserializeOwned + 'static,
    O: Send + Serialize + 'static,
{
    let apply = Arc::new(apply);
    Tool::new(
        ToolName::<Input<I>, Result<O, StageError>>::new(name),
        name,
        move |input: Input<I>, given: ToolUse| {
            let apply = Arc::clone(&apply);
            async move {
                tokio::task::spawn_blocking(move || {
                    core_result(apply(input.data, &given.context.bytes))
                })
                .await
                .map_err(failure)?
            }
        },
    )
}

// Keep the bundle in the run's blob store. Core carries its descriptor
// through the workflow and rehomes it on a fork.
#[derive(Clone, Serialize, Deserialize)]
struct Evidence {
    call: GatherCallOutput,
    bundle: Value,
}

fn gather<D: TriageDomain>(
    registry: &PluginRegistry<D>,
    meta: &RunMeta<D>,
    idx: usize,
    bytes: &Bytes,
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
        bundle: save(bytes, &bundle)?,
    })
}

fn artifact_error(error: impl std::fmt::Display) -> StageError {
    StageError::fatal("evidence", error.to_string())
}

fn save(bytes: &Bytes, value: &impl Serialize) -> Result<Value, StageError> {
    Ok(bytes.hand(
        serde_json::to_vec(value).map_err(artifact_error)?,
        "application/json",
    ))
}

fn load<T: DeserializeOwned>(bytes: &Bytes, descriptor: &Value) -> Result<T, ReviewError> {
    let blob = descriptor["blob"]
        .as_str()
        .ok_or_else(|| artifact_error("missing artifact reference"))?;
    let data = tokio::runtime::Handle::current()
        .block_on(bytes.open(blob, None))
        .map_err(|e| match e.code() {
            Some("port-error") => ReviewError::Core(Failure::new(READ_ERROR, e.message)),
            _ => ReviewError::Rejected(artifact_error(e)),
        })?;
    Ok(serde_json::from_slice(&data).map_err(artifact_error)?)
}

#[derive(Serialize, Deserialize)]
struct ReviewInput {
    meta: Value,
    bundles: Vec<(PluginId, Value)>,
}

impl ReviewInput {
    fn context<D: TriageDomain>(&self, bytes: &Bytes) -> Result<ReadOnlyContext<D>, ReviewError>
    where
        D::ReviewContext: DeserializeOwned,
    {
        let mut store = TypedBlobStore::new();
        for (producer, descriptor) in &self.bundles {
            let bundle: ArtifactBundle = load(bytes, descriptor)?;
            store
                .import_bundle(&bundle, Some(producer))
                .map_err(artifact_error)?;
        }
        Ok(ReadOnlyContext::new(load(bytes, &self.meta)?, store))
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
    if let Some(reason) = report
        .gates
        .iter()
        .find_map(|g| read_failure(g.request.as_ref()))
    {
        return Err(runtime_error(format!(
            "{reason}. Restore evidence access. Resume review {} if it has a saved input fingerprint, otherwise start a new review.",
            run.id()
        )));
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
    Workflow::new(name, "2", move |flow, meta| {
        let modules = Arc::clone(&modules);
        async move { core_result(pipeline(flow, meta, modules).await) }
    })
    .tool(plugin("snapshot", |meta: RunMeta<D>, bytes| {
        save(bytes, &meta).map_err(Into::into)
    }))
    .tool(plugin(
        "gather",
        move |(meta, idx): (Value, usize), bytes| {
            gather(&sources, &load(bytes, &meta)?, idx, bytes).map_err(Into::into)
        },
    ))
    .tool(plugin("prepare", move |input: ReviewInput, bytes| {
        pre.analyze_hooks
            .run_pre(&mut (), &input.context(bytes)?)
            .map_err(Into::into)
    }))
    .tool(plugin(
        "analyze",
        move |(input, idx): (ReviewInput, usize), bytes| {
            let analyzer = analyzers
                .analyzers
                .get(idx)
                .ok_or_else(|| StageError::fatal("analyze", "unknown analyzer"))?;
            let context = input.context(bytes)?;
            analyzer
                .analyze(context.meta(), context.view(analyzer.context_scope()))
                .map_err(Into::into)
        },
    ))
    .tool(plugin(
        "verify",
        move |(input, raw): (ReviewInput, AnalyzeStageOutput<D>), bytes| {
            verifier
                .analyze_hooks
                .run_post(&(), raw, &input.context(bytes)?)
                .map_err(Into::into)
        },
    ))
    .tool(plugin(
        "brief",
        move |(input, findings): (ReviewInput, AnalyzeStageOutput<D>), bytes| {
            brief
                .synthesize_brief(&findings, &input.context(bytes)?)
                .map_err(Into::into)
        },
    ))
    .tool(plugin(
        "plan",
        move |(input, summary): (ReviewInput, Option<Brief<D>>), bytes| {
            planner
                .plan_actions(summary.as_ref(), &input.context(bytes)?)
                .map_err(Into::into)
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

fn core_result<T>(result: Result<T, ReviewError>) -> Result<Result<T, StageError>, Failure> {
    match result {
        Ok(value) => Ok(Ok(value)),
        Err(ReviewError::Rejected(reason)) => Ok(Err(reason)),
        Err(ReviewError::Core(error)) => Err(error),
    }
}

const READ_ERROR: &str = "evidence-read";

fn read_failure(request: Option<&Value>) -> Option<&str> {
    request?.get(READ_ERROR)?.as_str()
}

// Only load() can return READ_ERROR, before the plugin has run. Each blocked
// reader waits for an explicit resume. Core replays completed siblings.
async fn call<O: DeserializeOwned>(
    flow: &Flow,
    name: &'static str,
    plugin: Option<PluginId>,
    data: impl Serialize,
) -> Result<Result<O, StageError>, Failure> {
    let input = Input { data };
    let step = plugin.map_or_else(|| name.to_owned(), |id| format!("{name}/{id}"));
    loop {
        match flow.call_tool(name, &input).named(&step).await {
            Err(e) if e.code() == Some(READ_ERROR) => {
                let reason = format!("Cannot read evidence for {step}: {}", e.message);
                flow.ask(
                    Gate::approval(READ_ERROR).request(serde_json::json!({(READ_ERROR):reason})),
                )
                .approved()
                .await?;
            }
            result => return result,
        }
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
    let snapshot: Value = flow
        .call_tool::<_, Result<_, StageError>>("snapshot", &Input { data: &meta })
        .await??;
    let sources = modules
        .gather_plugins
        .iter()
        .enumerate()
        .map(|(i, source)| call(&flow, "gather", Some(source.id()), (&snapshot, i)));
    let evidence: Vec<_> = at_most(sources.len(), sources)
        .await
        .into_iter()
        .collect::<Result<Vec<Result<Evidence, StageError>>, _>>()?
        .into_iter()
        .collect::<Result<_, _>>()?;
    let (calls, bundles): (Vec<_>, Vec<_>) = evidence
        .into_iter()
        .map(|e| {
            let producer = e.call.plugin_id.clone();
            (e.call, (producer, e.bundle))
        })
        .unzip();
    let input = ReviewInput {
        meta: snapshot,
        bundles,
    };
    let prepared: PreHookControl<AnalyzeStageOutput<D>> =
        call(&flow, "prepare", None, &input).await??;
    let skip_verify = matches!(prepared, PreHookControl::ShortCircuitSkipPost(_));
    let raw = match prepared {
        PreHookControl::Continue => {
            let tasks = modules
                .analyzers
                .iter()
                .enumerate()
                .map(|(i, lens)| call(&flow, "analyze", Some(lens.id()), (&input, i)));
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
        call(&flow, "verify", None, (&input, raw)).await??
    };
    let brief = call(&flow, "brief", None, (&input, &analyze)).await??;
    let action_gate = call(&flow, "plan", None, (&input, &brief)).await??;
    let mut artifacts: Vec<_> = calls
        .iter()
        .flat_map(|e| e.produced.iter().cloned())
        .collect();
    artifacts.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(ReviewRunReport {
        run_id: meta.run_id,
        subject: meta.subject,
        revision: meta.revision,
        policy_hash: meta.policy.hash,
        gather: GatherStageOutput { calls },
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
        move |(outcomes, policy): (Vec<OutcomeEvent>, Policy<D>), _| {
            improver
                .as_ref()
                .ok_or_else(|| StageError::execution("improve", "no Improver registered"))?
                .propose(&outcomes, &policy.snapshot())
                .map_err(Into::into)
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
                        for gate in state.gates.iter().map(|g| &g.gate) {
                            if read_failure(gate.request.as_ref()).is_some() {
                                run.answer(gate.gate_id.as_str(), GateAnswer::approved())
                                    .await
                                    .map_err(runtime_error)?;
                            }
                        }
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
