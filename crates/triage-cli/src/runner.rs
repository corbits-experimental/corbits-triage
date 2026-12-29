//! L3 composition root, runtime wiring, inference/sandbox metrics accounting, and review execution.

mod storage;
use crate::cli::SavedReview;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use storage::{Session, failed};

use plugin_code_graph::CodeGraphPluginPack;
use plugin_dep_delta::DepDeltaPluginPack;
use plugin_docs::DocsPluginPack;
use plugin_git::GitPluginPack;
use plugin_github::GitHubPluginPack;
use plugin_isolation_seatbelt::MacOsSeatbeltIsolation;
use plugin_isolation_shell::Shell;
use plugin_review_pack::{AnalyzerSpec, ReasoningStrategy, ReviewPluginPack};
use triage_git::CodePrDomain;
use triage_git::domain::{
    PrEvent, PrOutboundAction, PrOutcome, PrPolicyExt, PrReviewContext, PrTrigger,
};
use triage_git::git::{git_has_tracked_changes, git_resolve_diff_base, git_rev_parse};
use triage_llm::agent::{AgentLoopConfig, default_turn_milestones};
use triage_llm::client::{
    ChatRequest, ChatResponse, DEFAULT_TIMEOUT_SECS, LlmClient, OpenAiCompatClient,
};
use triage_llm::error::LlmError;
use triage_proto::domain::{GateMode, Policy};
use triage_proto::hooks::StageError;
use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy,
};
use triage_proto::keys::{ContentHash, KeyError, PolicyHash, RevisionKey, RunId};
use triage_proto::registry::{PluginRegistry, ReviewRunReport};
use triage_proto::stages::{
    ActionGateOutput, ActionVisibility, AnalyzeStageOutput, Brief, GatherStageOutput,
    SuppressedAction, VerificationStatus,
};
use triage_runtime::Review as _;

use crate::cli::{
    TurnOverride, parse_turn_override, resolve_analyzer_specs, resolve_reasoning_strategy,
};
use crate::docs::{format_local_repo_slug, load_docs_dir, read_utf8_file};
use crate::report::{RunTelemetry, render_cli_report};

pub use crate::cli::{
    CliCommand, GatherPacksConfig, OutputFormat, ReviewConfig, SandboxBackend, parse_args,
};

/// Aggregated LLM call and token usage counters collected across one review run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InferenceMetrics {
    /// Completed LLM inference requests.
    pub calls: u64,
    /// Total prompt/input tokens processed (including cached tokens).
    pub prompt_tokens: u64,
    /// Prompt tokens served from the provider KV cache.
    pub cached_tokens: u64,
    /// Completion/output tokens generated.
    pub completion_tokens: u64,
}

impl InferenceMetrics {
    /// Returns the KV-cache hit percentage in tenths (`800` = `80.0%`).
    #[must_use]
    pub fn cache_hit_tenths_pct(self) -> u64 {
        u128::from(self.cached_tokens)
            .saturating_mul(1_000)
            .checked_div(u128::from(self.prompt_tokens))
            .map_or(0, |scaled| u64::try_from(scaled).unwrap_or(1_000))
    }
}

/// Full result returned by [`run_review`].
#[derive(Debug)]
pub struct CliReviewOutput {
    /// Complete Stage 2-5 report produced by [`PluginRegistry`].
    pub report: ReviewRunReport<CodePrDomain>,
    /// Total wall-clock elapsed duration for the review run.
    pub duration: Duration,
    /// Aggregated LLM call and KV-cache metrics.
    pub metrics: InferenceMetrics,
    /// Total isolated shell commands executed across all analyzers and the skeptic verifier.
    pub executed_commands: u64,
    /// Formatted Markdown or JSON report ready for stdout.
    pub rendered: String,
}

/// Error returned during CLI parsing, configuration, or review execution.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CliError {
    /// Invalid CLI arguments or flags.
    #[error("{0}")]
    Args(String),
    /// Invalid environment or runtime configuration.
    #[error("{0}")]
    Config(String),
    /// Filesystem, git, sandbox, serialization, or pipeline execution failure.
    #[error("{0}")]
    Runtime(String),
}

impl From<StageError> for CliError {
    fn from(err: StageError) -> Self {
        Self::Runtime(err.to_string())
    }
}

impl From<KeyError> for CliError {
    fn from(err: KeyError) -> Self {
        Self::Runtime(err.to_string())
    }
}

impl From<serde_json::Error> for CliError {
    fn from(err: serde_json::Error) -> Self {
        Self::Runtime(format!("failed to serialize JSON report: {err}"))
    }
}

/// Delegating [`LlmClient`] that records atomic call and token usage counters.
#[derive(Debug)]
pub struct CountingLlmClient {
    inner: Arc<dyn LlmClient>,
    calls: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    completion_tokens: AtomicU64,
}

impl CountingLlmClient {
    /// Wraps `inner` with zeroed inference counters.
    #[must_use]
    pub fn new(inner: Arc<dyn LlmClient>) -> Self {
        Self {
            inner,
            calls: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
        }
    }

    /// Captures a snapshot of accumulated [`InferenceMetrics`].
    #[must_use]
    pub fn snapshot(&self) -> InferenceMetrics {
        InferenceMetrics {
            calls: self.calls.load(Ordering::Relaxed),
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            cached_tokens: self.cached_tokens.load(Ordering::Relaxed),
            completion_tokens: self.completion_tokens.load(Ordering::Relaxed),
        }
    }
}

impl LlmClient for CountingLlmClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        let response = self.inner.complete(request)?;
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens
            .fetch_add(response.usage.input_tokens, Ordering::Relaxed);
        self.cached_tokens
            .fetch_add(response.usage.cached_input_tokens, Ordering::Relaxed);
        self.completion_tokens
            .fetch_add(response.usage.output_tokens, Ordering::Relaxed);
        Ok(response)
    }
}

#[derive(Debug)]
struct CountingIsolation {
    inner: Arc<dyn Isolation>,
    executed_commands: AtomicU64,
}

impl Isolation for CountingIsolation {
    fn policy(&self) -> IsolationPolicy {
        self.inner.policy()
    }

    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        let output = self.inner.exec(request)?;
        self.executed_commands.fetch_add(1, Ordering::Relaxed);
        Ok(output)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
struct TurnBudget {
    max_turns: Option<usize>,
    soft_steer_turn: Option<usize>,
    wrap_up_turn: Option<usize>,
    verifier_max_turns: Option<usize>,
}

impl TurnBudget {
    fn into_agent_config(self, model: String) -> AgentLoopConfig {
        let mut config = AgentLoopConfig::new(model);
        config.max_turns = self.max_turns;
        config.soft_steer_turn = self.soft_steer_turn;
        config.wrap_up_turn = self.wrap_up_turn;
        config
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct TurnBudgetEnv<'a> {
    max_turns: Option<&'a str>,
    steer_turn: Option<&'a str>,
    wrap_up_turn: Option<&'a str>,
    verifier_max_turns: Option<&'a str>,
}

struct RuntimeWiring {
    llm: Arc<CountingLlmClient>,
    isolation: Arc<CountingIsolation>,
    model: String,
    turn_budget: TurnBudget,
    reasoning: ReasoningStrategy,
    analyzer_specs: Option<Vec<AnalyzerSpec>>,
    endpoint: Option<ContentHash>,
}

impl RuntimeWiring {
    fn new(
        client: Arc<dyn LlmClient>,
        isolation: Arc<dyn Isolation>,
        model: String,
        reasoning: ReasoningStrategy,
    ) -> Self {
        Self {
            llm: Arc::new(CountingLlmClient::new(client)),
            isolation: Arc::new(CountingIsolation {
                inner: isolation,
                executed_commands: AtomicU64::new(0),
            }),
            model,
            turn_budget: TurnBudget::default(),
            reasoning,
            analyzer_specs: None,
            endpoint: None,
        }
    }

    const fn with_turn_budget(mut self, turn_budget: TurnBudget) -> Self {
        self.turn_budget = turn_budget;
        self
    }

    fn with_analyzer_specs(mut self, specs: Vec<AnalyzerSpec>) -> Self {
        self.analyzer_specs = Some(specs);
        self
    }

    fn executed_commands(&self) -> u64 {
        self.isolation.executed_commands.load(Ordering::Relaxed)
    }
}

/// Runs the CLI from process arguments, writing report output to stdout and errors to stderr.
#[must_use]
pub fn run_from_env() -> ExitCode {
    match parse_args(env::args().skip(1)).and_then(execute) {
        Ok(code) => code,
        Err(CliError::Args(msg)) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn execute(command: CliCommand) -> Result<ExitCode, CliError> {
    let (output, allow_partial) = match command {
        CliCommand::Help(usage) => {
            print!("{usage}");
            return Ok(ExitCode::SUCCESS);
        }
        CliCommand::Review(config) => (run_review(&config)?, config.allow_partial),
        CliCommand::Resume(saved) => resume(&saved)?,
        CliCommand::Show(saved) => {
            println!("{}", show(&saved)?.rendered);
            return Ok(ExitCode::SUCCESS);
        }
    };
    println!("{}", output.rendered);
    Ok(exit_code_for_review(allow_partial, &output))
}

pub(crate) fn exit_code_for_review(allow_partial: bool, output: &CliReviewOutput) -> ExitCode {
    let has_failed = matches!(
        output.report.analyze.verification,
        VerificationStatus::FallbackPreservedRaw { .. }
    ) || !output.report.analyze.failed_analyzers.is_empty()
        || output
            .report
            .brief
            .as_ref()
            .is_some_and(|b| b.incomplete.is_some() || !b.failed_analyzers.is_empty());
    if has_failed && !allow_partial {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// Executes a full end-to-end local PR review across all L2 plugin packs.
///
/// # Errors
///
/// Returns [`CliError`] if repository paths, git refs, docs files, environment
/// variables, OS isolation setup, or pipeline execution fail.
pub fn run_review(config: &ReviewConfig) -> Result<CliReviewOutput, CliError> {
    let started = Instant::now();
    let repo_root = prepare_review(config)?;
    let session = Session::fresh(config, &repo_root)?;
    drive(config, &session, &repo_root, started, build_runtime)
}

fn resume(saved: &SavedReview) -> Result<(CliReviewOutput, bool), CliError> {
    let started = Instant::now();
    let session = Session::existing(saved)?;
    let config = session.config(saved)?;
    let repo_root = prepare_review(&config)?;
    let output = drive(&config, &session, &repo_root, started, build_runtime)?;
    Ok((output, config.allow_partial))
}

/// Render the saved Core output. This never starts a director or reads a checkout.
///
/// # Errors
/// Returns an error if the review is missing, unfinished or unreadable.
pub fn show(saved: &SavedReview) -> Result<CliReviewOutput, CliError> {
    let started = Instant::now();
    let session = Session::existing(saved)?;
    let run = session.run()?;
    let report = session.host.block_on(run.report()).map_err(failed)?;
    let value = report
        .output
        .ok_or_else(|| failed("No completed result. Use resume for an interrupted review."))?;
    let report = serde_json::from_value::<Result<ReviewRunReport<CodePrDomain>, StageError>>(value)
        .map_err(failed)??;
    finalize_review_output(
        if saved.json {
            OutputFormat::Json
        } else {
            OutputFormat::Markdown
        },
        report,
        RunTelemetry {
            duration: started.elapsed(),
            metrics: InferenceMetrics::default(),
            executed_commands: 0,
        },
    )
}

fn drive(
    config: &ReviewConfig,
    session: &Session,
    repo_root: &Path,
    started: Instant,
    make_runtime: impl FnOnce(&ReviewConfig, &Path) -> Result<RuntimeWiring, CliError>,
) -> Result<CliReviewOutput, CliError> {
    let trigger = build_trigger(config, repo_root.to_owned(), session)?;
    let policy = build_policy(config);
    if config
        .max_review_rounds
        .is_some_and(|cap| config.review_round > cap)
    {
        let router_only = PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router());
        let dispatch = router_only.handle_trigger(&trigger, &policy)?;
        let report = build_handoff_report(
            &trigger,
            policy.hash(),
            dispatch.direct_outbound,
            dispatch.direct_shadowed,
        )?;
        session.handoff(&report)?;
        return finalize_review_output(
            config.output_format,
            report,
            RunTelemetry {
                duration: started.elapsed(),
                metrics: InferenceMetrics::default(),
                executed_commands: 0,
            },
        );
    }
    let runtime = make_runtime(config, repo_root)?;
    execute_review(config, &trigger, &policy, &runtime, started, session)
}

/// Executes a local PR review using caller-supplied [`LlmClient`] and [`Isolation`] adapters.
///
/// # Errors
///
/// Returns [`CliError`] if configuration validation, repository paths, git refs,
/// docs files, or pipeline execution fail.
pub fn run_review_with_clients(
    config: &ReviewConfig,
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    model: impl Into<String>,
) -> Result<CliReviewOutput, CliError> {
    let started = Instant::now();
    let repo_root = prepare_review(config)?;
    let session = Session::fresh(config, &repo_root)?;
    drive(config, &session, &repo_root, started, |config, _| {
        let reasoning = config
            .reasoning_effort
            .unwrap_or(ReasoningStrategy::Adaptive);
        let turn_budget = resolve_turn_budget(config, TurnBudgetEnv::default())?;
        let analyzer_specs = resolve_analyzer_specs(config, None, None)?;
        Ok(
            RuntimeWiring::new(client, isolation, model.into(), reasoning)
                .with_turn_budget(turn_budget)
                .with_analyzer_specs(analyzer_specs),
        )
    })
}

fn build_policy(config: &ReviewConfig) -> Policy<CodePrDomain> {
    Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: config.delivery,
        blocking_policy: config.blocking_policy,
        auto_merge_on_clean: config.auto_merge_on_clean,
        max_review_rounds: config.max_review_rounds,
        ..PrPolicyExt::default()
    })
}

fn prepare_review(config: &ReviewConfig) -> Result<PathBuf, CliError> {
    if config.review_round == 0 {
        return Err(CliError::Config(
            "invalid review_round '0'; expected >= 1".to_owned(),
        ));
    }
    if config.max_review_rounds == Some(0) {
        return Err(CliError::Config(
            "invalid max_review_rounds 'Some(0)'; use None or >= 1".to_owned(),
        ));
    }
    let repo_root = fs::canonicalize(&config.repo_root).map_err(|err| {
        CliError::Runtime(format!(
            "failed to resolve repo '{}': {err}",
            config.repo_root.display()
        ))
    })?;
    require_head_checkout(&repo_root, &config.head_ref)?;
    Ok(repo_root)
}

/// Analyzers read files from the working tree, so it must match the commit under review.
fn require_head_checkout(repo_root: &Path, head_ref: &str) -> Result<(), CliError> {
    let resolve = |rev: &str| {
        git_rev_parse(repo_root, &format!("{rev}^{{commit}}"))
            .map_err(|err| CliError::Runtime(format!("failed to resolve '{rev}': {err}")))
    };
    if resolve(head_ref)? != resolve("HEAD")? {
        return Err(CliError::Config(format!(
            "--head '{head_ref}' is not checked out; check it out before reviewing"
        )));
    }
    let dirty = git_has_tracked_changes(repo_root)
        .map_err(|err| CliError::Runtime(format!("failed to check working tree: {err}")))?;
    if dirty {
        return Err(CliError::Config(
            "working tree has uncommitted changes; commit or stash them before reviewing"
                .to_owned(),
        ));
    }
    Ok(())
}

fn finalize_review_output(
    format: OutputFormat,
    report: ReviewRunReport<CodePrDomain>,
    telemetry: RunTelemetry,
) -> Result<CliReviewOutput, CliError> {
    let rendered = render_cli_report(format, &report, telemetry)?;
    Ok(CliReviewOutput {
        report,
        duration: telemetry.duration,
        metrics: telemetry.metrics,
        executed_commands: telemetry.executed_commands,
        rendered,
    })
}

fn execute_review(
    config: &ReviewConfig,
    trigger: &PrTrigger,
    policy: &Policy<CodePrDomain>,
    runtime: &RuntimeWiring,
    started: Instant,
    session: &Session,
) -> Result<CliReviewOutput, CliError> {
    // Verify both commits are available from inside the selected shell.
    let base = git_resolve_diff_base(&config.repo_root, &config.base_ref, &config.head_ref)
        .replace('\'', "'\\''");
    let head = config.head_ref.replace('\'', "'\\''");
    let probe = IsolatedCommand::new(format!(
        "triage --help >/dev/null && git rev-parse --verify --end-of-options '{base}^{{commit}}' && git rev-parse --verify --end-of-options '{head}^{{commit}}'"
    ));
    let result = runtime
        .isolation
        .exec(&probe)
        .map_err(|err| CliError::Runtime(err.to_string()))?;
    if result.exit_code != 0 || result.timed_out {
        return Err(CliError::Runtime(format!(
            "Check that the sandbox can run triage and read both Git revisions. {}",
            result.stderr.trim()
        )));
    }

    let host = &session.host;
    let engine = build_engine(config, runtime, host)?;
    let start = session.start(config, runtime)?;
    let dispatch = host.block_on(triage_runtime::dispatch(
        &host.runtime,
        &engine,
        trigger,
        policy,
        start,
    ));
    let dispatch = dispatch.map_err(|err| {
        let metrics = runtime.llm.snapshot();
        let executed_commands = runtime.executed_commands();
        CliError::Runtime(format!(
            "review pipeline failed (llm_calls={}, executed_commands={executed_commands}): {err}",
            metrics.calls
        ))
    })?;
    let report = dispatch
        .reviews
        .into_iter()
        .next()
        .ok_or_else(|| CliError::Runtime("Expected a review from the PR router.".into()))?;

    finalize_review_output(
        config.output_format,
        report,
        RunTelemetry {
            duration: started.elapsed(),
            metrics: runtime.llm.snapshot(),
            executed_commands: runtime.executed_commands(),
        },
    )
}

impl SandboxBackend {
    /// Open the selected backend without falling back to host execution.
    ///
    /// # Errors
    /// Returns an error when the requested isolation is unavailable.
    pub fn open(self, repo_root: &Path) -> Result<Arc<dyn Isolation>, CliError> {
        let binary = env::current_exe()
            .map_err(|err| CliError::Runtime(err.to_string()))?
            .with_file_name("triage");
        self.open_with_cli(repo_root, &binary)
    }

    /// # Errors
    /// Fails before inference when the packaged CLI or selected sandbox is missing.
    pub fn open_with_cli(
        self,
        repo_root: &Path,
        binary: &Path,
    ) -> Result<Arc<dyn Isolation>, CliError> {
        let binary = binary.canonicalize().map_err(|err| {
            CliError::Runtime(format!("Install triage alongside triage-cli. {err}"))
        })?;
        let socket = triage_llm::agent_cli::socket;
        Ok(match self {
            Self::Seatbelt => Arc::new(
                MacOsSeatbeltIsolation::new(repo_root)
                    .map_err(|err| {
                        CliError::Runtime(format!("failed to initialize OS sandbox: {err}"))
                    })?
                    .with_cli(binary, socket),
            ),
            Self::Bubblewrap => Arc::new(
                Shell::bubblewrap(repo_root)
                    .map_err(|err| {
                        CliError::Runtime(format!("failed to initialize Bubblewrap: {err}"))
                    })?
                    .with_cli(binary, socket),
            ),
            Self::Off => {
                eprintln!(
                    "Warning: --sandbox off allows model commands to write host files and use the network."
                );
                Arc::new(Shell::unrestricted(repo_root).with_cli(binary, socket))
            }
        })
    }
}

fn build_runtime(config: &ReviewConfig, repo_root: &Path) -> Result<RuntimeWiring, CliError> {
    let base_url = env_first(&["TRIAGE_API_BASE_URL", "OPENAI_BASE_URL"]).ok_or_else(|| {
        CliError::Config("missing TRIAGE_API_BASE_URL or OPENAI_BASE_URL".to_owned())
    })?;
    let api_key = env_first(&["TRIAGE_API_KEY", "OPENAI_API_KEY"]);
    let model = env_first(&["TRIAGE_MODEL", "OPENAI_MODEL"])
        .ok_or_else(|| CliError::Config("missing TRIAGE_MODEL or OPENAI_MODEL".to_owned()))?;
    let timeout_secs = match env_first(&["TRIAGE_TIMEOUT_SECS"]) {
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| CliError::Config(format!("invalid TRIAGE_TIMEOUT_SECS '{raw}'")))?,
        None => DEFAULT_TIMEOUT_SECS,
    };
    let env_max_turns = env::var("TRIAGE_MAX_TURNS").ok();
    let env_steer_turn = env::var("TRIAGE_STEER_TURN").ok();
    let env_wrap_up_turn = env::var("TRIAGE_WRAP_UP_TURN").ok();
    let env_verifier_max_turns = env::var("TRIAGE_VERIFIER_MAX_TURNS").ok();
    let turn_budget = resolve_turn_budget(
        config,
        TurnBudgetEnv {
            max_turns: env_max_turns.as_deref(),
            steer_turn: env_steer_turn.as_deref(),
            wrap_up_turn: env_wrap_up_turn.as_deref(),
            verifier_max_turns: env_verifier_max_turns.as_deref(),
        },
    )?;
    let reasoning = resolve_reasoning_strategy(
        config.reasoning_effort,
        env::var("TRIAGE_REASONING_EFFORT").ok().as_deref(),
    )?;
    let analyzer_specs = resolve_analyzer_specs(
        config,
        env::var("TRIAGE_LENSES").ok().as_deref(),
        env::var("TRIAGE_DISABLE_LENSES").ok().as_deref(),
    )?;

    let mut client = OpenAiCompatClient::new(&base_url, api_key.as_deref())
        .map_err(|err| CliError::Config(format!("invalid LLM client config: {err}")))?
        .with_timeout_secs(timeout_secs);
    if let Some(ca_path) = env_non_empty("TRIAGE_CA_CERT") {
        client = client
            .with_ca_cert(ca_path)
            .map_err(|err| CliError::Config(format!("invalid TRIAGE_CA_CERT: {err}")))?;
    }
    let isolation = config.sandbox.open(repo_root)?;

    let mut runtime = RuntimeWiring::new(Arc::new(client), isolation, model, reasoning)
        .with_turn_budget(turn_budget)
        .with_analyzer_specs(analyzer_specs);
    runtime.endpoint = Some(ContentHash::from_bytes(base_url.as_bytes()));
    Ok(runtime)
}

fn build_engine(
    config: &ReviewConfig,
    runtime: &RuntimeWiring,
    host: &Arc<triage_llm::agent::ReviewHost>,
) -> Result<PluginRegistry<CodePrDomain>, CliError> {
    let mut agent_config = runtime.turn_budget.into_agent_config(runtime.model.clone());
    agent_config.host = Some(Arc::downgrade(host));
    let mut review_pack = ReviewPluginPack::new(
        Arc::clone(&runtime.llm) as Arc<dyn LlmClient>,
        Arc::clone(&runtime.isolation) as Arc<dyn Isolation>,
        runtime.model.clone(),
    )
    .with_allow_network(config.sandbox == SandboxBackend::Off)
    .with_agent_config(agent_config)
    .with_verifier_max_turns(runtime.turn_budget.verifier_max_turns)
    .with_reasoning_strategy(runtime.reasoning);
    if let Some(specs) = &runtime.analyzer_specs {
        review_pack = review_pack.with_specs(specs.clone());
    }
    if !config.enable_verifier {
        review_pack = review_pack.without_verifier();
    }

    let mut github_pack = GitHubPluginPack::new();
    if config.visibility == ActionVisibility::AllFindings {
        github_pack = github_pack.with_all_findings();
    }

    let mut engine = PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(DocsPluginPack::new())?;
    if config.gather_packs.dep_delta {
        let probe_host = !matches!(config.sandbox, SandboxBackend::Bubblewrap);
        engine =
            engine.with_pack(DepDeltaPluginPack::new().with_probe_host_runtimes(probe_host))?;
    }
    if config.gather_packs.code_graph {
        engine = engine.with_pack(CodeGraphPluginPack::new())?;
    }
    Ok(engine.with_pack(review_pack)?.with_pack(github_pack)?)
}

fn build_handoff_report(
    trigger: &PrTrigger,
    policy_hash: PolicyHash,
    direct_outbound: Vec<PrOutboundAction>,
    direct_shadowed: Vec<SuppressedAction<CodePrDomain>>,
) -> Result<ReviewRunReport<CodePrDomain>, CliError> {
    let Some((outcome, summary)) = direct_outbound.iter().find_map(|action| match action {
        PrOutboundAction::SummaryComment {
            outcome: outcome @ PrOutcome::RouteToPerson { .. },
            body,
            ..
        } => Some((outcome.clone(), body.clone())),
        _ => None,
    }) else {
        return Err(CliError::Runtime(
            "engine produced no review report".to_owned(),
        ));
    };
    let (PrTrigger::PrOpened(ev) | PrTrigger::PrSynchronized(ev)) = trigger else {
        return Err(CliError::Runtime(
            "engine produced no review report".to_owned(),
        ));
    };
    Ok(ReviewRunReport {
        run_id: ev.run_id.clone(),
        subject: plugin_github::format_pr_subject(&ev.repo, ev.pr_number)?,
        revision: ev.head_sha.clone(),
        policy_hash,
        gather: GatherStageOutput { calls: Vec::new() },
        analyze: AnalyzeStageOutput {
            per_analyzer: Vec::new(),
            findings: Vec::new(),
            ruled_out: Vec::new(),
            verification: VerificationStatus::NotRun,
            failed_analyzers: Vec::new(),
        },
        brief: Some(Brief {
            incomplete: None,
            blocking: false,
            outcome,
            summary,
            findings: Vec::new(),
            open_questions: Vec::new(),
            renderable_keys: Vec::new(),
            failed_analyzers: Vec::new(),
        }),
        action_gate: Some(ActionGateOutput {
            emitted: direct_outbound,
            pending_approval: Vec::new(),
            shadowed: direct_shadowed,
            dropped: Vec::new(),
            shadow_findings: Vec::new(),
            disabled_findings: Vec::new(),
        }),
        artifacts: Vec::new(),
    })
}

fn build_trigger(
    config: &ReviewConfig,
    repo_root: PathBuf,
    session: &Session,
) -> Result<PrTrigger, CliError> {
    let _ = git_rev_parse(&repo_root, &config.base_ref)
        .map_err(|err| CliError::Runtime(format!("failed to resolve --base ref: {err}")))?;
    let head_sha = git_rev_parse(&repo_root, &config.head_ref)
        .map_err(|err| CliError::Runtime(format!("failed to resolve --head ref: {err}")))?;
    let pr_body = config
        .pr_body_file
        .as_deref()
        .map(|path| read_utf8_file(path, "--pr-body-file"))
        .transpose()?
        .unwrap_or_default();
    let linked_docs = load_docs_dir(config.docs_dir.as_deref())?;
    Ok(PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse(session.host.review.as_str())?,
        repo: format_local_repo_slug(&repo_root),
        pr_number: 1,
        head_sha: RevisionKey::parse(head_sha)?,
        author: "local".to_owned(),
        context: PrReviewContext {
            repo_root,
            base_ref: config.base_ref.clone(),
            head_ref: config.head_ref.clone(),
            pr_title: config
                .pr_title
                .clone()
                .unwrap_or_else(|| "Local PR review".to_owned()),
            pr_body,
            linked_docs,
            changed_paths_override: None,
            review_round: config.review_round,
        },
    })))
}

fn resolve_turn_budget(
    config: &ReviewConfig,
    env: TurnBudgetEnv<'_>,
) -> Result<TurnBudget, CliError> {
    let max_turns = match parse_turn_override(config.max_turns, env.max_turns, "TRIAGE_MAX_TURNS")?
    {
        TurnOverride::Unset | TurnOverride::Disabled => None,
        TurnOverride::Value(limit) => Some(limit),
    };
    let (default_steer, default_wrap_up) = max_turns.map_or((None, None), default_turn_milestones);
    let soft_steer_turn =
        match parse_turn_override(config.steer_turn, env.steer_turn, "TRIAGE_STEER_TURN")? {
            TurnOverride::Unset => default_steer,
            TurnOverride::Disabled => None,
            TurnOverride::Value(turn) => Some(turn),
        };
    let wrap_up_turn =
        match parse_turn_override(config.wrap_up_turn, env.wrap_up_turn, "TRIAGE_WRAP_UP_TURN")? {
            TurnOverride::Unset => default_wrap_up,
            TurnOverride::Disabled => None,
            TurnOverride::Value(turn) => Some(turn),
        };
    if max_turns.is_none() && wrap_up_turn.is_some() {
        return Err(CliError::Config(
            "cannot set --wrap-up-turn or TRIAGE_WRAP_UP_TURN when --max-turns is unbounded (0)"
                .to_owned(),
        ));
    }
    let verifier_max_turns = match parse_turn_override(
        config.verifier_max_turns,
        env.verifier_max_turns,
        "TRIAGE_VERIFIER_MAX_TURNS",
    )? {
        TurnOverride::Unset => max_turns,
        TurnOverride::Disabled => None,
        TurnOverride::Value(limit) => Some(limit),
    };
    Ok(TurnBudget {
        max_turns,
        soft_steer_turn,
        wrap_up_turn,
        verifier_max_turns,
    })
}

fn env_first(keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        env::var(key)
            .ok()
            .map(|val| val.trim().to_owned())
            .filter(|val| !val.is_empty())
    })
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key).ok().filter(|val| !val.is_empty())
}

#[cfg(test)]
mod tests {
    use triage_llm::shell::MockIsolation;

    use super::*;

    fn turn_env<'a>(
        max_turns: Option<&'a str>,
        steer_turn: Option<&'a str>,
        wrap_up_turn: Option<&'a str>,
        verifier_max_turns: Option<&'a str>,
    ) -> TurnBudgetEnv<'a> {
        TurnBudgetEnv {
            max_turns,
            steer_turn,
            wrap_up_turn,
            verifier_max_turns,
        }
    }

    #[test]
    fn turn_limits_are_opt_in_and_cli_overrides_env() {
        let cfg = ReviewConfig::default();
        assert_eq!(
            resolve_turn_budget(&cfg, TurnBudgetEnv::default()),
            Ok(TurnBudget::default())
        );
        assert_eq!(
            resolve_turn_budget(&cfg, turn_env(Some("   "), None, None, None)),
            Ok(TurnBudget::default())
        );
        assert_eq!(
            resolve_turn_budget(&cfg, turn_env(Some("0"), None, None, None)),
            Ok(TurnBudget {
                max_turns: None,
                soft_steer_turn: None,
                wrap_up_turn: None,
                verifier_max_turns: None,
            })
        );
        assert_eq!(
            resolve_turn_budget(&cfg, turn_env(Some("100"), None, None, Some("40"))),
            Ok(TurnBudget {
                max_turns: Some(100),
                soft_steer_turn: Some(50),
                wrap_up_turn: Some(95),
                verifier_max_turns: Some(40),
            })
        );
        let cli_override = ReviewConfig {
            max_turns: Some(80),
            steer_turn: Some(0),
            wrap_up_turn: Some(72),
            verifier_max_turns: Some(30),
            ..ReviewConfig::default()
        };
        assert_eq!(
            resolve_turn_budget(
                &cli_override,
                turn_env(Some("100"), Some("40"), Some("90"), Some("20")),
            ),
            Ok(TurnBudget {
                max_turns: Some(80),
                soft_steer_turn: None,
                wrap_up_turn: Some(72),
                verifier_max_turns: Some(30),
            })
        );
        // An explicit limit applies to the verifier too.
        assert_eq!(
            resolve_turn_budget(&cfg, turn_env(Some("5"), None, None, None)),
            Ok(TurnBudget {
                max_turns: Some(5),
                soft_steer_turn: None,
                wrap_up_turn: Some(3),
                verifier_max_turns: Some(5),
            })
        );
        // Reject wrap-up-turn > 0 symmetrically whenever max-turns is unbounded (0),
        // whether configured via TRIAGE_MAX_TURNS=0 or --max-turns 0.
        assert!(matches!(
            resolve_turn_budget(&cfg, turn_env(Some("0"), None, Some("10"), None)),
            Err(CliError::Config(msg)) if msg.contains("unbounded")
        ));
        let cli_unbounded = ReviewConfig {
            max_turns: Some(0),
            ..ReviewConfig::default()
        };
        assert!(matches!(
            resolve_turn_budget(&cli_unbounded, turn_env(None, None, Some("45"), None)),
            Err(CliError::Config(msg)) if msg.contains("unbounded")
        ));
        let cli_unbounded_wrap_off = ReviewConfig {
            max_turns: Some(0),
            wrap_up_turn: Some(0),
            ..ReviewConfig::default()
        };
        assert_eq!(
            resolve_turn_budget(
                &cli_unbounded_wrap_off,
                turn_env(None, None, Some("45"), None),
            ),
            Ok(TurnBudget {
                max_turns: None,
                soft_steer_turn: None,
                wrap_up_turn: None,
                verifier_max_turns: None,
            })
        );
        for invalid in [
            turn_env(Some("abc"), None, None, None),
            turn_env(None, Some("abc"), None, None),
            turn_env(None, None, Some("abc"), None),
            turn_env(None, None, None, Some("abc")),
        ] {
            assert!(resolve_turn_budget(&cfg, invalid).is_err());
        }
    }

    #[test]
    fn unbounded_cli_turn_budget_preserves_soft_steer_and_clears_legacy_steer()
    -> Result<(), Box<dyn std::error::Error>> {
        let CliCommand::Review(unbounded_no_steer) = parse_args(["review", "--max-turns", "0"])?
        else {
            return Err("expected Review command".into());
        };
        let budget_none = resolve_turn_budget(&unbounded_no_steer, TurnBudgetEnv::default())?;
        assert_eq!(
            budget_none,
            TurnBudget {
                max_turns: None,
                soft_steer_turn: None,
                wrap_up_turn: None,
                verifier_max_turns: None,
            }
        );
        let cfg_none = budget_none.into_agent_config("test-model".to_owned());
        assert_eq!(cfg_none.max_turns, None);
        assert_eq!(cfg_none.soft_steer_turn, None);
        assert_eq!(cfg_none.wrap_up_turn, None);

        let CliCommand::Review(unbounded_steer_40) =
            parse_args(["review", "--max-turns", "0", "--steer-turn", "40"])?
        else {
            return Err("expected Review command".into());
        };
        let budget_40 = resolve_turn_budget(&unbounded_steer_40, TurnBudgetEnv::default())?;
        assert_eq!(
            budget_40,
            TurnBudget {
                max_turns: None,
                soft_steer_turn: Some(40),
                wrap_up_turn: None,
                verifier_max_turns: None,
            }
        );
        let cfg_40 = budget_40.into_agent_config("test-model".to_owned());
        assert_eq!(cfg_40.max_turns, None);
        assert_eq!(cfg_40.soft_steer_turn, Some(40));
        assert_eq!(cfg_40.wrap_up_turn, None);
        Ok(())
    }

    #[test]
    fn counting_isolation_forwards_inner_policy() {
        let custom = IsolationPolicy {
            writable_scratch: true,
            network: triage_proto::isolation::NetworkPolicy::PublicNoPrivateIps,
        };
        let counting = CountingIsolation {
            inner: Arc::new(MockIsolation::new(Vec::new()).with_policy(custom.clone())),
            executed_commands: AtomicU64::new(0),
        };
        assert_eq!(counting.policy(), custom);
    }

    #[test]
    fn exit_code_for_review_fails_closed_on_partial_analyzers_unless_allowed()
    -> Result<(), Box<dyn std::error::Error>> {
        use triage_proto::keys::{PluginId, SubjectKey};
        use triage_proto::stages::AnalyzerFailure;

        let policy_hash = Policy::<CodePrDomain>::new(GateMode::Active)
            .snapshot()
            .hash;
        let failed = vec![AnalyzerFailure {
            plugin_id: PluginId::parse("triage.review.security")?,
            error: "timed out".to_owned(),
        }];
        let output = CliReviewOutput {
            report: ReviewRunReport {
                run_id: RunId::parse("run-partial-exit")?,
                subject: SubjectKey::parse("github:acme/repo#1")?,
                revision: RevisionKey::parse("deadbeef")?,
                policy_hash,
                gather: GatherStageOutput { calls: Vec::new() },
                analyze: AnalyzeStageOutput {
                    per_analyzer: Vec::new(),
                    findings: Vec::new(),
                    ruled_out: Vec::new(),
                    verification: VerificationStatus::NotRun,
                    failed_analyzers: failed.clone(),
                },
                brief: Some(Brief {
                    incomplete: None,
                    blocking: false,
                    outcome: PrOutcome::partial_review_handoff(&["triage.review.security"]),
                    summary: "Partial review.".to_owned(),
                    findings: Vec::new(),
                    open_questions: Vec::new(),
                    renderable_keys: Vec::new(),
                    failed_analyzers: failed,
                }),
                action_gate: None,
                artifacts: Vec::new(),
            },
            duration: Duration::from_millis(10),
            metrics: InferenceMetrics::default(),
            executed_commands: 0,
            rendered: "# Partial".to_owned(),
        };

        let strict_cfg = ReviewConfig::default();
        assert_eq!(
            exit_code_for_review(strict_cfg.allow_partial, &output),
            ExitCode::from(1)
        );

        let allow_partial_cfg = ReviewConfig {
            allow_partial: true,
            ..ReviewConfig::default()
        };
        assert_eq!(
            exit_code_for_review(allow_partial_cfg.allow_partial, &output),
            ExitCode::SUCCESS
        );
        Ok(())
    }
}
