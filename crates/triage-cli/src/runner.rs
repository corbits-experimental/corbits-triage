//! CLI argument parsing, composition root, metrics accounting, and report rendering.

use std::collections::BTreeSet;
use std::env;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use clap::builder::{BoolValueParser, PossibleValuesParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::{ArgAction, Args, CommandFactory as _, Parser, Subcommand};
use plugin_code_graph::CodeGraphPluginPack;
use plugin_dep_delta::DepDeltaPluginPack;
use plugin_docs::DocsPluginPack;
use plugin_git::{GitGatherConfig, GitPluginPack};
use plugin_github::GitHubPluginPack;
use plugin_isolation_apple_container::{AppleContainerIsolation, DEFAULT_CONTAINER_IMAGE};
use plugin_isolation_seatbelt::MacOsSeatbeltIsolation;
use plugin_review_pack::{
    AnalyzerSpec, ReasoningStrategy, ReviewPluginPack, default_analyzer_specs,
    filter_analyzer_specs,
};
use serde::Serialize;
use serde_json::json;
use triage_git::CodePrDomain;
use triage_git::domain::{
    LinkedDoc, PrBlockingPolicy, PrDeliveryMode, PrEvent, PrOutboundAction, PrOutcome, PrPolicyExt,
    PrReviewContext, PrSignalKind, PrTrigger,
};
use triage_git::git::git_rev_parse;
use triage_llm::agent::{AgentLoopConfig, default_turn_milestones};
use triage_llm::client::{
    ChatRequest, ChatResponse, DEFAULT_TIMEOUT_SECS, LlmClient, OpenAiCompatClient, ReasoningEffort,
};
use triage_llm::error::LlmError;
use triage_proto::domain::{GateMode, Policy};
use triage_proto::engine::{ReviewRunReport, TriageEngine};
use triage_proto::hooks::StageError;
use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy,
};
use triage_proto::keys::{KeyError, PolicyHash, RevisionKey, RunId};
use triage_proto::stages::{
    ActionGateOutput, ActionVisibility, AnalyzeStageOutput, Brief, BriefFinding, GatherStageOutput,
    SuppressedAction, VerificationStatus,
};

const DEFAULT_MAX_TURNS: usize = 50;
const DEFAULT_VERIFIER_MAX_TURNS: usize = 25;
const MAX_CODE_GRAPH_CALLERS: usize = 60;
const MAX_CODE_GRAPH_CALLERS_PER_SYMBOL: usize = 6;
const MAX_CODE_GRAPH_MARKDOWN_BYTES: usize = 24_000;
const MAX_CODE_GRAPH_MATCHES_PER_FILE: usize = 2;
const MAX_DOC_FILE_BYTES: usize = 2 * 1024 * 1024;
const MAX_DOC_FILES: usize = 64;
const MAX_DOCS_TOTAL_BYTES: usize = 8 * 1024 * 1024;
const MAX_FLOWCHART_NODES: usize = 40;
const MAX_PROMPT_DOC_BYTES: usize = 128 * 1024;

/// Output format for the rendered CLI review report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    /// Human-readable Markdown summary report.
    #[default]
    Markdown,
    /// Structured JSON summary report.
    Json,
}

/// L2 command isolation backend for executing analyzer shell commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SandboxBackend {
    /// macOS `/usr/bin/sandbox-exec` (`Seatbelt`) profile isolation.
    #[default]
    Seatbelt,
    /// Ephemeral Linux microVM managed via Apple's `container` CLI.
    AppleContainer,
}

/// Optional Stage 2 gather-pack toggles for [`ReviewConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Args)]
pub struct GatherPacksConfig {
    /// Disable Stage 2 dependency manifest delta gatherer.
    #[arg(long = "no-dep-delta", action = ArgAction::SetFalse)]
    pub dep_delta: bool,
    /// Disable Stage 2 tree-sitter code graph gatherer.
    #[arg(long = "no-code-graph", action = ArgAction::SetFalse)]
    pub code_graph: bool,
}

impl Default for GatherPacksConfig {
    fn default() -> Self {
        Self {
            dep_delta: true,
            code_graph: true,
        }
    }
}

/// Configuration for executing one local PR review via `triage-cli review`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct ReviewConfig {
    /// Local git repository root.
    #[arg(long = "repo", default_value = ".")]
    pub repo_root: PathBuf,
    /// Base git ref or commit SHA.
    #[arg(long = "base", default_value = "HEAD~1")]
    pub base_ref: String,
    /// Head git ref or commit SHA.
    #[arg(long = "head", default_value = "HEAD")]
    pub head_ref: String,
    /// Optional pull request title.
    #[arg(long, allow_hyphen_values = true)]
    pub pr_title: Option<String>,
    /// Optional path to a file containing the pull request body.
    #[arg(long)]
    pub pr_body_file: Option<PathBuf>,
    /// Optional directory containing `.md` or `.txt` specification files.
    #[arg(long)]
    pub docs_dir: Option<PathBuf>,
    /// Comment delivery mode (`both`, `inline`, `summary`, or `none`).
    #[arg(
        long,
        default_value = "both",
        value_parser = PossibleValuesParser::new(["both", "inline", "summary", "none"])
            .try_map(|raw| parse_delivery_mode(&raw)),
    )]
    pub delivery: PrDeliveryMode,
    /// Reasoning effort: `adaptive` | `low` | `medium` | `high` | `xhigh` | `default`.
    #[arg(long, value_name = "MODE", value_parser = parse_reasoning_cli)]
    pub reasoning_effort: Option<ReasoningStrategy>,
    /// Use advisory-only blocking policy (never fail check runs).
    #[arg(
        long = "advisory-only",
        num_args = 0,
        default_value = "false",
        default_missing_value = "true",
        value_parser = bool_flag_parser(
            PrBlockingPolicy::AdvisoryOnly,
            PrBlockingPolicy::EscalateCritical,
        ),
    )]
    pub blocking_policy: PrBlockingPolicy,
    /// Request automatic merge when the review finishes clean.
    #[arg(long)]
    pub auto_merge_on_clean: bool,
    /// Pass all findings (including shadow/disabled) to the action planner.
    #[arg(
        long = "all-findings",
        num_args = 0,
        default_value = "false",
        default_missing_value = "true",
        value_parser = bool_flag_parser(
            ActionVisibility::AllFindings,
            ActionVisibility::VisibleOnly,
        ),
    )]
    pub visibility: ActionVisibility,
    /// Disable Stage 3 Skeptic Verifier post-hook.
    #[arg(long = "no-verifier", action = ArgAction::SetFalse)]
    pub enable_verifier: bool,
    /// Comma-separated review lenses to enable (e.g. `logic,contracts,security`).
    #[arg(long = "lenses", value_name = "LIST", value_delimiter = ',')]
    pub lenses: Option<Vec<String>>,
    /// Comma-separated review lenses to disable (e.g. `simplicity,busywork`).
    #[arg(long = "disable-lenses", value_name = "LIST", value_delimiter = ',')]
    pub disable_lenses: Option<Vec<String>>,
    /// Optional Stage 2 gather-pack toggles (`dep-delta`, `code-graph`).
    #[command(flatten)]
    pub gather_packs: GatherPacksConfig,
    /// Command isolation backend (`seatbelt` or `apple-container`).
    #[arg(
        long = "sandbox",
        default_value = "seatbelt",
        value_parser = PossibleValuesParser::new(["seatbelt", "apple-container"])
            .try_map(|raw| parse_sandbox_backend(&raw)),
    )]
    pub sandbox: SandboxBackend,
    /// OCI container image used when `--sandbox apple-container` is selected.
    #[arg(
        long = "container-image",
        value_name = "IMAGE",
        default_value = DEFAULT_CONTAINER_IMAGE
    )]
    pub container_image: String,
    /// Pull-request review round number (`>= 1`).
    #[arg(
        long = "review-round",
        value_name = "N",
        default_value_t = 1,
        value_parser = parse_review_round,
    )]
    pub review_round: u32,
    /// Maximum automatic review rounds before human handoff (`0` = unlimited).
    #[arg(long = "max-review-rounds", value_name = "N", default_value = "2")]
    pub max_review_rounds: Option<u32>,
    /// Maximum shell tool turns per analyzer run (`0` = unlimited, default `50`).
    #[arg(long = "max-turns", value_name = "N")]
    pub max_turns: Option<u32>,
    /// Completed-turn milestone for the soft check-in prompt (`0` = disabled, default `25` on `50`).
    #[arg(long = "steer-turn", value_name = "N")]
    pub steer_turn: Option<u32>,
    /// Completed-turn milestone for the wrap-up warning prompt (`0` = disabled, default `45` on `50`).
    #[arg(long = "wrap-up-turn", value_name = "N")]
    pub wrap_up_turn: Option<u32>,
    /// Maximum shell tool turns for the skeptic verifier (`0` = unlimited, default `25`).
    #[arg(long = "verifier-max-turns", value_name = "N")]
    pub verifier_max_turns: Option<u32>,
    /// Emit structured JSON report instead of Markdown.
    #[arg(
        long = "json",
        num_args = 0,
        default_value = "false",
        default_missing_value = "true",
        value_parser = bool_flag_parser(OutputFormat::Json, OutputFormat::Markdown),
    )]
    pub output_format: OutputFormat,
}

impl Default for ReviewConfig {
    fn default() -> Self {
        Self {
            repo_root: PathBuf::from("."),
            base_ref: "HEAD~1".to_owned(),
            head_ref: "HEAD".to_owned(),
            pr_title: None,
            pr_body_file: None,
            docs_dir: None,
            delivery: PrDeliveryMode::Both,
            reasoning_effort: None,
            blocking_policy: PrBlockingPolicy::EscalateCritical,
            auto_merge_on_clean: false,
            visibility: ActionVisibility::VisibleOnly,
            enable_verifier: true,
            lenses: None,
            disable_lenses: None,
            gather_packs: GatherPacksConfig::default(),
            sandbox: SandboxBackend::Seatbelt,
            container_image: DEFAULT_CONTAINER_IMAGE.to_owned(),
            review_round: 1,
            max_review_rounds: Some(2),
            max_turns: None,
            steer_turn: None,
            wrap_up_turn: None,
            verifier_max_turns: None,
            output_format: OutputFormat::Markdown,
        }
    }
}

/// Parsed top-level CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    /// Display usage instructions.
    Help(String),
    /// Execute a local pull-request review.
    Review(Box<ReviewConfig>),
}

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
        if self.prompt_tokens == 0 {
            return 0;
        }
        let scaled =
            u128::from(self.cached_tokens).saturating_mul(1_000) / u128::from(self.prompt_tokens);
        u64::try_from(scaled).unwrap_or(1_000)
    }
}

/// Full result returned by [`run_review`].
#[derive(Debug)]
pub struct CliReviewOutput {
    /// Complete Stage 2-5 report produced by [`TriageEngine`].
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

#[derive(Debug, Parser)]
#[command(name = "triage-cli", about = "Run modular Triage pull-request reviews")]
struct Cli {
    #[command(subcommand)]
    command: Option<CliSubcommand>,
}

#[derive(Debug, Subcommand)]
enum CliSubcommand {
    /// Execute a local pull-request review
    Review(Box<ReviewConfig>),
}

fn bool_flag_parser<T: Clone + Send + Sync + 'static>(
    when_true: T,
    when_false: T,
) -> impl TypedValueParser<Value = T> {
    BoolValueParser::new().map(move |flag| {
        if flag {
            when_true.clone()
        } else {
            when_false.clone()
        }
    })
}

fn parse_delivery_mode(raw: &str) -> Result<PrDeliveryMode, String> {
    match raw {
        "both" => Ok(PrDeliveryMode::Both),
        "inline" => Ok(PrDeliveryMode::InlineOnly),
        "summary" => Ok(PrDeliveryMode::SummaryOnly),
        "none" => Ok(PrDeliveryMode::None),
        other => Err(format!(
            "invalid --delivery '{other}'; expected both, inline, summary, or none"
        )),
    }
}

fn parse_sandbox_backend(raw: &str) -> Result<SandboxBackend, String> {
    match raw {
        "seatbelt" => Ok(SandboxBackend::Seatbelt),
        "apple-container" => Ok(SandboxBackend::AppleContainer),
        other => Err(format!(
            "invalid --sandbox '{other}'; expected seatbelt or apple-container"
        )),
    }
}

fn parse_review_round(raw: &str) -> Result<u32, String> {
    let parsed = raw
        .parse::<u32>()
        .map_err(|_| format!("invalid --review-round '{raw}'; expected integer >= 1"))?;
    if parsed == 0 {
        return Err("invalid --review-round '0'; expected integer >= 1".to_owned());
    }
    Ok(parsed)
}

/// Parses CLI arguments (excluding `argv[0]`) into a [`CliCommand`].
///
/// # Errors
///
/// Returns [`CliError::Args`] on unknown subcommands, unknown flags, missing flag values,
/// or invalid `--delivery` / `--reasoning-effort` / `--sandbox` values.
pub fn parse_args<I, S>(args: I) -> Result<CliCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let tokens = std::iter::once("triage-cli".to_owned())
        .chain(args.into_iter().map(|s| s.as_ref().to_owned()));
    match Cli::try_parse_from(tokens) {
        Ok(Cli {
            command: Some(CliSubcommand::Review(mut config)),
        }) => {
            if config.max_review_rounds == Some(0) {
                config.max_review_rounds = None;
            }
            Ok(CliCommand::Review(config))
        }
        Ok(Cli { command: None }) => Ok(CliCommand::Help(Cli::command().render_help().to_string())),
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) =>
        {
            Ok(CliCommand::Help(err.to_string()))
        }
        Err(err) => Err(CliError::Args(err.to_string().trim_end().to_owned())),
    }
}

fn parse_reasoning_cli(raw: &str) -> Result<ReasoningStrategy, String> {
    parse_reasoning_strategy(raw, "--reasoning-effort").map_err(|err| err.to_string())
}

fn parse_reasoning_strategy(raw: &str, source: &str) -> Result<ReasoningStrategy, CliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "adaptive" => Ok(ReasoningStrategy::Adaptive),
        "default" => Ok(ReasoningStrategy::Explicit),
        other => ReasoningEffort::parse(other)
            .map(ReasoningStrategy::Uniform)
            .map_err(|_| {
                CliError::Config(format!(
                    "invalid {source} '{raw}'; expected adaptive, low, medium, high, xhigh, or default"
                ))
            }),
    }
}

fn resolve_reasoning_strategy(
    cli_override: Option<ReasoningStrategy>,
    env_raw: Option<&str>,
) -> Result<ReasoningStrategy, CliError> {
    if let Some(strategy) = cli_override {
        return Ok(strategy);
    }
    match env_raw {
        Some(raw) if !raw.trim().is_empty() => {
            parse_reasoning_strategy(raw, "TRIAGE_REASONING_EFFORT")
        }
        _ => Ok(ReasoningStrategy::Adaptive),
    }
}

/// Runs the CLI from process arguments, writing report output to stdout and errors to stderr.
pub fn run_from_env() -> ExitCode {
    match parse_args(env::args().skip(1)) {
        Ok(CliCommand::Help(usage)) => {
            print!("{usage}");
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Review(config)) => match run_review(&config) {
            Ok(output) => {
                println!("{}", output.rendered);
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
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

/// Executes a full end-to-end local PR review across all L2 plugin packs.
///
/// # Errors
///
/// Returns [`CliError`] if repository paths, git refs, docs files, environment
/// variables, OS isolation setup, or pipeline execution fail.
pub fn run_review(config: &ReviewConfig) -> Result<CliReviewOutput, CliError> {
    let started = Instant::now();
    let repo_root = prepare_review(config)?;
    let trigger = build_trigger(config, repo_root.clone())?;
    let policy = build_policy(config);
    if config
        .max_review_rounds
        .is_some_and(|cap| config.review_round > cap)
    {
        let router_only = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router());
        let dispatch = router_only.handle_trigger(&trigger, &policy)?;
        let report = build_handoff_report(
            &trigger,
            policy.hash(),
            dispatch.direct_outbound,
            dispatch.direct_shadowed,
        )?;
        let duration = started.elapsed();
        let metrics = InferenceMetrics::default();
        let rendered = render_cli_report(config.output_format, &report, duration, metrics, 0)?;
        return Ok(CliReviewOutput {
            report,
            duration,
            metrics,
            executed_commands: 0,
            rendered,
        });
    }
    let runtime = build_runtime(config, &repo_root)?;
    execute_review(config, &trigger, &policy, &runtime, started)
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
    let trigger = build_trigger(config, repo_root)?;
    let policy = build_policy(config);
    let reasoning = config
        .reasoning_effort
        .unwrap_or(ReasoningStrategy::Adaptive);
    let turn_budget = resolve_turn_budget(config, None, None, None, None)?;
    let analyzer_specs = resolve_analyzer_specs(config, None, None)?;
    let runtime = RuntimeWiring::new(client, isolation, model.into(), reasoning)
        .with_turn_budget(turn_budget)
        .with_analyzer_specs(analyzer_specs);
    execute_review(config, &trigger, &policy, &runtime, started)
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

fn render_cli_report(
    format: OutputFormat,
    report: &ReviewRunReport<CodePrDomain>,
    duration: Duration,
    metrics: InferenceMetrics,
    executed_commands: u64,
) -> Result<String, CliError> {
    match format {
        OutputFormat::Markdown => Ok(render_markdown_report(
            report,
            duration,
            metrics,
            executed_commands,
        )),
        OutputFormat::Json => render_json_report(report, duration, metrics, executed_commands),
    }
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
    fs::canonicalize(&config.repo_root).map_err(|err| {
        CliError::Runtime(format!(
            "failed to resolve repo '{}': {err}",
            config.repo_root.display()
        ))
    })
}

fn execute_review(
    config: &ReviewConfig,
    trigger: &PrTrigger,
    policy: &Policy<CodePrDomain>,
    runtime: &RuntimeWiring,
    started: Instant,
) -> Result<CliReviewOutput, CliError> {
    let engine = build_engine(config, runtime)?;

    let dispatch = engine.handle_trigger(trigger, policy).map_err(|err| {
        let metrics = runtime.llm.snapshot();
        let executed_commands = runtime.executed_commands();
        CliError::Runtime(format!(
            "review pipeline failed (llm_calls={}, executed_commands={executed_commands}): {err}",
            metrics.calls
        ))
    })?;
    let report = match dispatch.reviews.into_iter().next() {
        Some(report) => report,
        None => build_handoff_report(
            trigger,
            policy.hash(),
            dispatch.direct_outbound,
            dispatch.direct_shadowed,
        )?,
    };

    let duration = started.elapsed();
    let metrics = runtime.llm.snapshot();
    let executed_commands = runtime.executed_commands();
    let rendered = render_cli_report(
        config.output_format,
        &report,
        duration,
        metrics,
        executed_commands,
    )?;

    Ok(CliReviewOutput {
        report,
        duration,
        metrics,
        executed_commands,
        rendered,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

impl Default for TurnBudget {
    fn default() -> Self {
        let (soft_steer_turn, wrap_up_turn) = default_turn_milestones(DEFAULT_MAX_TURNS);
        Self {
            max_turns: Some(DEFAULT_MAX_TURNS),
            soft_steer_turn,
            wrap_up_turn,
            verifier_max_turns: Some(DEFAULT_VERIFIER_MAX_TURNS),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnOverride {
    Unset,
    Disabled,
    Value(usize),
}

struct RuntimeWiring {
    llm: Arc<CountingLlmClient>,
    isolation: Arc<CountingIsolation>,
    model: String,
    turn_budget: TurnBudget,
    reasoning: ReasoningStrategy,
    analyzer_specs: Option<Vec<AnalyzerSpec>>,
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
    let turn_budget = resolve_turn_budget(
        config,
        env::var("TRIAGE_MAX_TURNS").ok().as_deref(),
        env::var("TRIAGE_STEER_TURN").ok().as_deref(),
        env::var("TRIAGE_WRAP_UP_TURN").ok().as_deref(),
        env::var("TRIAGE_VERIFIER_MAX_TURNS").ok().as_deref(),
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
    let isolation: Arc<dyn Isolation> = match config.sandbox {
        SandboxBackend::Seatbelt => {
            Arc::new(MacOsSeatbeltIsolation::new(repo_root).map_err(|err| {
                CliError::Runtime(format!("failed to initialize OS sandbox: {err}"))
            })?)
        }
        SandboxBackend::AppleContainer => Arc::new(
            AppleContainerIsolation::new(
                repo_root,
                &config.container_image,
                AppleContainerIsolation::default_policy(),
            )
            .map_err(|err| {
                CliError::Runtime(format!(
                    "failed to initialize Apple container sandbox: {err}"
                ))
            })?,
        ),
    };

    Ok(
        RuntimeWiring::new(Arc::new(client), isolation, model, reasoning)
            .with_turn_budget(turn_budget)
            .with_analyzer_specs(analyzer_specs),
    )
}

fn build_engine(
    config: &ReviewConfig,
    runtime: &RuntimeWiring,
) -> Result<TriageEngine<CodePrDomain>, CliError> {
    let agent_config = runtime.turn_budget.into_agent_config(runtime.model.clone());
    let mut review_pack = ReviewPluginPack::new(
        Arc::clone(&runtime.llm) as Arc<dyn LlmClient>,
        Arc::clone(&runtime.isolation) as Arc<dyn Isolation>,
        runtime.model.clone(),
    )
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

    let mut engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new().with_config(
            GitGatherConfig::new().with_max_flowchart_nodes(Some(MAX_FLOWCHART_NODES)),
        ))?
        .with_pack(DocsPluginPack::new().with_max_doc_bytes(Some(MAX_PROMPT_DOC_BYTES)))?;
    if config.gather_packs.dep_delta {
        engine = engine.with_pack(DepDeltaPluginPack::new())?;
    }
    if config.gather_packs.code_graph {
        engine = engine.with_pack(
            CodeGraphPluginPack::new()
                .with_max_callers(Some(MAX_CODE_GRAPH_CALLERS))
                .with_max_callers_per_symbol(Some(MAX_CODE_GRAPH_CALLERS_PER_SYMBOL))
                .with_max_matches_per_file(Some(MAX_CODE_GRAPH_MATCHES_PER_FILE))
                .with_max_markdown_bytes(Some(MAX_CODE_GRAPH_MARKDOWN_BYTES)),
        )?;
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

fn build_trigger(config: &ReviewConfig, repo_root: PathBuf) -> Result<PrTrigger, CliError> {
    let _ = git_rev_parse(&repo_root, &config.base_ref)
        .map_err(|err| CliError::Runtime(format!("failed to resolve --base ref: {err}")))?;
    let head_sha = git_rev_parse(&repo_root, &config.head_ref)
        .map_err(|err| CliError::Runtime(format!("failed to resolve --head ref: {err}")))?;
    if let Ok(worktree_head) = git_rev_parse(&repo_root, "HEAD")
        && worktree_head != head_sha
    {
        let wt_short = worktree_head.get(..12).unwrap_or(&worktree_head);
        let head_short = head_sha.get(..12).unwrap_or(&head_sha);
        eprintln!(
            "warning: working tree HEAD ({wt_short}) differs from --head '{}' ({head_short}); \
             shell file reads inspect the checked-out working tree unless using `git show {head_short}:<path>`",
            config.head_ref
        );
    }
    let pr_body = config
        .pr_body_file
        .as_deref()
        .map(|path| read_bounded_utf8_file(path, "--pr-body-file"))
        .transpose()?
        .unwrap_or_default();
    let linked_docs = load_docs_dir(config.docs_dir.as_deref())?;
    Ok(PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse("local-cli-run")?,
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

fn parse_lens_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_owned)
        .collect()
}

fn resolve_lens_list(cli: Option<&[String]>, env_raw: Option<&str>) -> Option<Vec<String>> {
    if let Some(values) = cli {
        return Some(
            values
                .iter()
                .flat_map(|item| parse_lens_list(item))
                .collect(),
        );
    }
    env_raw
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
        .map(parse_lens_list)
}

fn resolve_analyzer_specs(
    config: &ReviewConfig,
    env_lenses: Option<&str>,
    env_disable_lenses: Option<&str>,
) -> Result<Vec<AnalyzerSpec>, CliError> {
    let include = resolve_lens_list(config.lenses.as_deref(), env_lenses);
    let exclude =
        resolve_lens_list(config.disable_lenses.as_deref(), env_disable_lenses).unwrap_or_default();
    let specs = default_analyzer_specs()?;
    filter_analyzer_specs(specs, include.as_deref(), &exclude).map_err(CliError::Config)
}

fn parse_turn_override(
    cli: Option<u32>,
    env_raw: Option<&str>,
    env_name: &str,
) -> Result<TurnOverride, CliError> {
    if let Some(value) = cli {
        return Ok(if value == 0 {
            TurnOverride::Disabled
        } else {
            TurnOverride::Value(usize::try_from(value).unwrap_or(usize::MAX))
        });
    }
    let Some(raw) = env_raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(TurnOverride::Unset);
    };
    let parsed = raw
        .parse::<usize>()
        .map_err(|_| CliError::Config(format!("invalid {env_name} '{raw}'")))?;
    Ok(if parsed == 0 {
        TurnOverride::Disabled
    } else {
        TurnOverride::Value(parsed)
    })
}

fn resolve_turn_budget(
    config: &ReviewConfig,
    env_max: Option<&str>,
    env_steer: Option<&str>,
    env_wrap_up: Option<&str>,
    env_verifier: Option<&str>,
) -> Result<TurnBudget, CliError> {
    let max_turns = match parse_turn_override(config.max_turns, env_max, "TRIAGE_MAX_TURNS")? {
        TurnOverride::Unset => Some(DEFAULT_MAX_TURNS),
        TurnOverride::Disabled => None,
        TurnOverride::Value(limit) => Some(limit),
    };
    let (default_steer, default_wrap_up) = max_turns.map_or((None, None), default_turn_milestones);
    let soft_steer_turn =
        match parse_turn_override(config.steer_turn, env_steer, "TRIAGE_STEER_TURN")? {
            TurnOverride::Unset => default_steer,
            TurnOverride::Disabled => None,
            TurnOverride::Value(turn) => Some(turn),
        };
    let effective_env_wrap_up = if config.max_turns == Some(0) && config.wrap_up_turn.is_none() {
        None
    } else {
        env_wrap_up
    };
    let wrap_up_turn = match parse_turn_override(
        config.wrap_up_turn,
        effective_env_wrap_up,
        "TRIAGE_WRAP_UP_TURN",
    )? {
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
        env_verifier,
        "TRIAGE_VERIFIER_MAX_TURNS",
    )? {
        TurnOverride::Unset => max_turns.map(|limit| limit.min(DEFAULT_VERIFIER_MAX_TURNS)),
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

fn read_bounded_utf8_file(path: &Path, label: &str) -> Result<String, CliError> {
    read_bounded_utf8_file_with_cap(path, label, MAX_DOC_FILE_BYTES)
}

fn read_bounded_utf8_file_with_cap(
    path: &Path,
    label: &str,
    max_bytes: usize,
) -> Result<String, CliError> {
    let file = fs::File::open(path).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })?;
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })?;
    if bytes.len() > max_bytes {
        return Err(CliError::Runtime(format!(
            "{label} '{}' exceeds {max_bytes} byte limit",
            path.display()
        )));
    }
    String::from_utf8(bytes).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })
}

fn read_truncated_utf8_file(
    path: &Path,
    label: &str,
    max_bytes: usize,
) -> Result<(String, bool), CliError> {
    let file = fs::File::open(path).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })?;
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read {label} '{}': {err}",
            path.display()
        ))
    })?;
    let truncated = bytes.len() > max_bytes;
    if truncated {
        bytes.truncate(max_bytes);
    }
    let text = match String::from_utf8(bytes) {
        Ok(valid) => valid,
        Err(err) if truncated && err.utf8_error().error_len().is_none() => {
            let valid_up_to = err.utf8_error().valid_up_to();
            let raw = err.into_bytes();
            String::from_utf8_lossy(raw.get(..valid_up_to).unwrap_or(&raw)).into_owned()
        }
        Err(err) => {
            return Err(CliError::Runtime(format!(
                "failed to read {label} '{}': {err}",
                path.display()
            )));
        }
    };
    Ok((text, truncated))
}

fn collect_docs_dir_entries(
    docs_dir: &Path,
    canonical_dir: &Path,
) -> Result<Vec<(PathBuf, PathBuf)>, CliError> {
    let read_dir = fs::read_dir(canonical_dir).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read --docs-dir '{}': {err}",
            docs_dir.display()
        ))
    })?;
    let mut raw_entries = Vec::new();
    for entry_res in read_dir {
        let path = entry_res
            .map_err(|err| CliError::Runtime(format!("failed iterating --docs-dir: {err}")))?
            .path();
        let is_doc_ext = path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("txt"));
        if !is_doc_ext {
            continue;
        }
        let canonical_path = match fs::canonicalize(&path) {
            Ok(resolved) => resolved,
            Err(err) => {
                eprintln!(
                    "warning: skipping unreadable doc entry '{}': {err}",
                    path.display()
                );
                continue;
            }
        };
        if !canonical_path.starts_with(canonical_dir) {
            eprintln!(
                "warning: skipping doc entry '{}' that resolves outside --docs-dir",
                path.display()
            );
            continue;
        }
        if fs::metadata(&canonical_path).is_ok_and(|meta| meta.is_file()) {
            raw_entries.push((path, canonical_path));
        }
    }
    raw_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut seen_targets = BTreeSet::new();
    let mut entries = Vec::with_capacity(raw_entries.len());
    for (entry_path, canonical_path) in raw_entries {
        if seen_targets.insert(canonical_path.clone()) {
            entries.push((entry_path, canonical_path));
        }
    }
    Ok(entries)
}

fn load_docs_dir(dir: Option<&Path>) -> Result<Vec<LinkedDoc>, CliError> {
    let Some(docs_dir) = dir else {
        return Ok(Vec::new());
    };
    let canonical_dir = fs::canonicalize(docs_dir).map_err(|err| {
        CliError::Runtime(format!(
            "failed to resolve --docs-dir '{}': {err}",
            docs_dir.display()
        ))
    })?;
    let mut entries = collect_docs_dir_entries(docs_dir, &canonical_dir)?;

    if entries.len() > MAX_DOC_FILES {
        eprintln!(
            "warning: --docs-dir '{}' contains {} doc files; loading first {MAX_DOC_FILES}",
            docs_dir.display(),
            entries.len()
        );
        entries.truncate(MAX_DOC_FILES);
    }

    let mut total_bytes: usize = 0;
    let mut docs = Vec::with_capacity(entries.len());
    for (entry_path, canonical_path) in entries {
        if total_bytes >= MAX_DOCS_TOTAL_BYTES {
            eprintln!(
                "warning: --docs-dir '{}' reached total {MAX_DOCS_TOTAL_BYTES} byte limit; skipping remaining doc files",
                docs_dir.display()
            );
            break;
        }
        let remaining = MAX_DOCS_TOTAL_BYTES.saturating_sub(total_bytes);
        let limit = MAX_DOC_FILE_BYTES.min(remaining);
        let (content, truncated) = read_truncated_utf8_file(&canonical_path, "doc file", limit)?;
        if truncated {
            eprintln!(
                "warning: truncated doc file '{}' to {} bytes",
                entry_path.display(),
                content.len()
            );
        }
        total_bytes = total_bytes.saturating_add(content.len());
        let stem = entry_path
            .file_stem()
            .and_then(OsStr::to_str)
            .unwrap_or("doc")
            .to_owned();
        let source = entry_path
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or("doc.md")
            .to_owned();
        docs.push(LinkedDoc {
            id: stem.clone(),
            title: stem,
            source,
            content,
        });
    }
    Ok(docs)
}

fn format_local_repo_slug(repo_root: &Path) -> String {
    let raw = repo_root
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("repo");
    let mut name: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch
            } else {
                '-'
            }
        })
        .collect();
    if name.is_empty() || name == "." || name == ".." {
        "repo".clone_into(&mut name);
    }
    format!("local/{name}")
}

#[derive(Default, Serialize)]
struct ActionCounts {
    inline_comments: usize,
    summary_comments: usize,
    check_runs: usize,
    auto_merge: usize,
}

#[derive(Default, Serialize)]
struct FindingKindCounts {
    intent_drift: usize,
    product_risk: usize,
    churn_bloat: usize,
    defect: usize,
}

fn count_finding_kinds(findings: &[BriefFinding<CodePrDomain>]) -> FindingKindCounts {
    let mut counts = FindingKindCounts::default();
    for bf in findings {
        match bf.finding.ext.kind {
            PrSignalKind::IntentDrift => counts.intent_drift += 1,
            PrSignalKind::ProductRisk => counts.product_risk += 1,
            PrSignalKind::ChurnBloat => counts.churn_bloat += 1,
            PrSignalKind::Defect => counts.defect += 1,
        }
    }
    counts
}

fn count_actions(report: &ReviewRunReport<CodePrDomain>) -> ActionCounts {
    let mut counts = ActionCounts::default();
    let Some(gate) = &report.action_gate else {
        return counts;
    };
    for action in &gate.emitted {
        match action {
            PrOutboundAction::InlineComment { .. } => counts.inline_comments += 1,
            PrOutboundAction::SummaryComment { .. } => counts.summary_comments += 1,
            PrOutboundAction::CheckRun { .. } => counts.check_runs += 1,
            PrOutboundAction::AutoMerge { .. } => counts.auto_merge += 1,
            PrOutboundAction::DirectReply { .. } => {}
        }
    }
    counts
}

fn outcome_label(brief: Option<&Brief<CodePrDomain>>) -> &'static str {
    match brief.map(|b| &b.outcome) {
        Some(PrOutcome::Pass) => "Pass",
        Some(PrOutcome::AuthorFix) => "AuthorFix",
        Some(PrOutcome::RouteToPerson { .. }) => "RouteToPerson",
        None => "NoBrief",
    }
}

fn append_markdown_finding_section(
    out: &mut String,
    findings: &[BriefFinding<CodePrDomain>],
    kind: PrSignalKind,
) {
    let mut matching = findings
        .iter()
        .filter(|bf| bf.finding.ext.kind == kind)
        .peekable();
    if matching.peek().is_none() {
        return;
    }
    let _ = writeln!(out, "\n## {}", kind.heading());
    for bf in matching {
        let anchor = bf.finding.anchor.as_ref().map_or_else(
            || "unanchored".to_owned(),
            |a| format!("{}:{}-{}", a.path, a.start_line, a.end_line),
        );
        let _ = writeln!(
            out,
            "- [{}] {} ({anchor}) {}: {}",
            bf.finding.ext.severity.as_str(),
            bf.finding.rule_id,
            bf.finding.title,
            bf.finding.summary
        );
    }
}

fn render_markdown_report(
    report: &ReviewRunReport<CodePrDomain>,
    duration: Duration,
    metrics: InferenceMetrics,
    executed_commands: u64,
) -> String {
    let brief = report.brief.as_ref();
    let blocking = brief.is_some_and(|b| b.blocking);
    let findings = brief.map_or(&[][..], |b| b.findings.as_slice());
    let actions = count_actions(report);
    let duration_ms = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
    let hit_tenths = metrics.cache_hit_tenths_pct();

    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "# Triage Review Report\n");
    let _ = writeln!(
        out,
        "- Outcome: {} (blocking: {blocking})",
        outcome_label(brief)
    );
    if let Some(PrOutcome::RouteToPerson { owner, reason }) = brief.map(|b| &b.outcome) {
        let _ = writeln!(out, "- Route to: {owner} ({reason})");
    }
    let _ = writeln!(out, "- Findings: {}", findings.len());
    match &report.analyze.verification {
        VerificationStatus::NotRun => {
            let _ = writeln!(out, "- Verification: not run");
        }
        VerificationStatus::Verified { kept, dismissed } => {
            let _ = writeln!(
                out,
                "- Verification: verified ({kept} kept, {dismissed} dismissed)"
            );
        }
        VerificationStatus::FallbackPreservedRaw { reason, raw_count } => {
            let _ = writeln!(
                out,
                "- Verification: fallback preserved {raw_count} raw finding(s) ({reason})"
            );
        }
    }
    if let Some(b) = brief
        && !b.summary.is_empty()
    {
        let _ = writeln!(out, "- Summary: {}", b.summary);
    }
    if !report.analyze.failed_analyzers.is_empty() {
        let _ = writeln!(out, "\n## Failed Analyzers (Partial Review)");
        for fail in &report.analyze.failed_analyzers {
            let _ = writeln!(out, "- {}: {}", fail.plugin_id, fail.error);
        }
    }

    append_markdown_finding_section(&mut out, findings, PrSignalKind::IntentDrift);
    append_markdown_finding_section(&mut out, findings, PrSignalKind::ProductRisk);
    append_markdown_finding_section(&mut out, findings, PrSignalKind::ChurnBloat);

    if let Some(b) = brief
        && !b.open_questions.is_empty()
    {
        let _ = writeln!(out, "\n## Open Questions");
        for question in &b.open_questions {
            let _ = writeln!(out, "- {question}");
        }
    }

    append_markdown_finding_section(&mut out, findings, PrSignalKind::Defect);

    let _ = writeln!(
        out,
        "\n## Planned Actions\n\
         - Inline comments: {}\n\
         - Summary comments: {}\n\
         - Check runs: {}\n\
         - Auto-merge: {}\n\n\
         ## Timing & Inference Metrics\n\
         - Wall-clock duration: {duration_ms} ms\n\
         - LLM calls: {}\n\
         - Executed commands: {executed_commands}\n\
         - Prompt tokens: {}\n\
         - Cached tokens: {} ({}.{}%)\n\
         - Completion tokens: {}",
        actions.inline_comments,
        actions.summary_comments,
        actions.check_runs,
        actions.auto_merge,
        metrics.calls,
        metrics.prompt_tokens,
        metrics.cached_tokens,
        hit_tenths / 10,
        hit_tenths % 10,
        metrics.completion_tokens,
    );
    out.trim_end().to_owned()
}

fn verification_json(status: &VerificationStatus) -> serde_json::Value {
    match status {
        VerificationStatus::NotRun => json!({
            "status": "not_run",
            "kept": null,
            "dismissed": null,
            "raw_count": null,
            "reason": null,
        }),
        VerificationStatus::Verified { kept, dismissed } => json!({
            "status": "verified",
            "kept": kept,
            "dismissed": dismissed,
            "raw_count": kept.saturating_add(*dismissed),
            "reason": null,
        }),
        VerificationStatus::FallbackPreservedRaw { reason, raw_count } => json!({
            "status": "fallback_preserved_raw",
            "kept": null,
            "dismissed": null,
            "raw_count": raw_count,
            "reason": reason,
        }),
    }
}

fn render_json_findings(findings_slice: &[BriefFinding<CodePrDomain>]) -> Vec<serde_json::Value> {
    findings_slice
        .iter()
        .map(|bf| {
            let (path, start_line, end_line) = bf
                .finding
                .anchor
                .as_ref()
                .map_or(("", 0, 0), |a| (a.path.as_str(), a.start_line, a.end_line));
            json!({
                "kind": bf.finding.ext.kind.as_str(),
                "rule": bf.finding.rule_id.as_str(),
                "plugin": bf.finding.rule_id.plugin_prefix(),
                "severity": bf.finding.ext.severity.as_str(),
                "confidence_bps": bf.finding.confidence_bps,
                "title": &bf.finding.title,
                "summary": &bf.finding.summary,
                "path": path,
                "start_line": start_line,
                "end_line": end_line,
                "evidence": &bf.finding.ext.evidence,
                "fixes": &bf.finding.ext.fixes,
            })
        })
        .collect()
}

fn render_json_report(
    report: &ReviewRunReport<CodePrDomain>,
    duration: Duration,
    metrics: InferenceMetrics,
    executed_commands: u64,
) -> Result<String, CliError> {
    let brief = report.brief.as_ref();
    let findings_slice = brief.map_or(&[][..], |b| b.findings.as_slice());
    let verification = verification_json(&report.analyze.verification);
    let route_to_person = match brief.map(|b| &b.outcome) {
        Some(PrOutcome::RouteToPerson { owner, reason }) => {
            Some(json!({ "owner": owner, "reason": reason }))
        }
        _ => None,
    };
    let findings = render_json_findings(findings_slice);
    let per_analyzer: Vec<_> = report
        .analyze
        .per_analyzer
        .iter()
        .map(|out| {
            json!({
                "plugin": out.plugin_id.as_str(),
                "findings_count": out.findings.len(),
                "ruled_out_count": out.ruled_out.len(),
                "notes": &out.notes,
            })
        })
        .collect();
    let ruled_out: Vec<_> = report
        .analyze
        .ruled_out
        .iter()
        .map(|ro| {
            let (path, start_line, end_line) = ro
                .anchor
                .as_ref()
                .map_or(("", 0, 0), |a| (a.path.as_str(), a.start_line, a.end_line));
            json!({
                "plugin": ro.rule_id.plugin_prefix(),
                "rule": ro.rule_id.as_str(),
                "path": path,
                "start_line": start_line,
                "end_line": end_line,
                "reason": &ro.reason,
            })
        })
        .collect();
    let failed_analyzers: Vec<_> = report
        .analyze
        .failed_analyzers
        .iter()
        .map(|fail| {
            json!({
                "plugin": fail.plugin_id.as_str(),
                "error": &fail.error,
            })
        })
        .collect();
    let hit_tenths = u32::try_from(metrics.cache_hit_tenths_pct()).unwrap_or(1_000);
    let payload = json!({
        "outcome": outcome_label(brief),
        "blocking": brief.is_some_and(|b| b.blocking),
        "verification": verification,
        "summary": brief.map_or("", |b| b.summary.as_str()),
        "route_to_person": route_to_person,
        "open_questions": brief.map_or(&[][..], |b| b.open_questions.as_slice()),
        "findings_count": findings_slice.len(),
        "findings_by_kind": count_finding_kinds(findings_slice),
        "findings": findings,
        "per_analyzer": per_analyzer,
        "failed_analyzers": failed_analyzers,
        "ruled_out": ruled_out,
        "actions": count_actions(report),
        "metrics": {
            "duration_ms": u64::try_from(duration.as_millis()).unwrap_or(u64::MAX),
            "llm_calls": metrics.calls,
            "executed_commands": executed_commands,
            "prompt_tokens": metrics.prompt_tokens,
            "cached_tokens": metrics.cached_tokens,
            "cache_hit_pct": f64::from(hit_tenths) / 10.0,
            "completion_tokens": metrics.completion_tokens,
        },
    });
    Ok(serde_json::to_string_pretty(&payload)?)
}

#[cfg(test)]
mod tests {
    use triage_llm::shell::MockIsolation;

    use super::*;

    #[test]
    fn resolve_turn_budget_defaults_to_25_45_50_and_25_honors_cli_env_zero_and_rejects_garbage() {
        assert_eq!(DEFAULT_MAX_TURNS, 50);
        assert_eq!(DEFAULT_VERIFIER_MAX_TURNS, 25);
        let cfg = ReviewConfig::default();
        assert_eq!(
            resolve_turn_budget(&cfg, None, None, None, None),
            Ok(TurnBudget {
                max_turns: Some(50),
                soft_steer_turn: Some(25),
                wrap_up_turn: Some(45),
                verifier_max_turns: Some(25),
            })
        );
        assert_eq!(
            resolve_turn_budget(&cfg, Some("   "), None, None, None),
            Ok(TurnBudget::default())
        );
        assert_eq!(
            resolve_turn_budget(&cfg, Some("0"), None, None, None),
            Ok(TurnBudget {
                max_turns: None,
                soft_steer_turn: None,
                wrap_up_turn: None,
                verifier_max_turns: None,
            })
        );
        assert_eq!(
            resolve_turn_budget(&cfg, Some("100"), None, None, Some("40")),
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
                Some("100"),
                Some("40"),
                Some("90"),
                Some("20")
            ),
            Ok(TurnBudget {
                max_turns: Some(80),
                soft_steer_turn: None,
                wrap_up_turn: Some(72),
                verifier_max_turns: Some(30),
            })
        );
        // Small --max-turns caps unset verifier_max_turns instead of giving the verifier 25 turns.
        assert_eq!(
            resolve_turn_budget(&cfg, Some("5"), None, None, None),
            Ok(TurnBudget {
                max_turns: Some(5),
                soft_steer_turn: None,
                wrap_up_turn: Some(3),
                verifier_max_turns: Some(5),
            })
        );
        // Reject --wrap-up-turn > 0 when --max-turns is unbounded (0) from env,
        // but ignore inherited TRIAGE_WRAP_UP_TURN when CLI explicitly passes --max-turns 0.
        assert!(matches!(
            resolve_turn_budget(&cfg, Some("0"), None, Some("10"), None),
            Err(CliError::Config(msg)) if msg.contains("unbounded")
        ));
        let cli_unbounded = ReviewConfig {
            max_turns: Some(0),
            ..ReviewConfig::default()
        };
        assert_eq!(
            resolve_turn_budget(&cli_unbounded, None, None, Some("45"), None),
            Ok(TurnBudget {
                max_turns: None,
                soft_steer_turn: None,
                wrap_up_turn: None,
                verifier_max_turns: None,
            })
        );
        assert!(resolve_turn_budget(&cfg, Some("abc"), None, None, None).is_err());
        assert!(resolve_turn_budget(&cfg, None, Some("abc"), None, None).is_err());
        assert!(resolve_turn_budget(&cfg, None, None, Some("abc"), None).is_err());
        assert!(resolve_turn_budget(&cfg, None, None, None, Some("abc")).is_err());
    }

    #[test]
    fn resolve_reasoning_strategy_defaults_to_adaptive_and_honors_cli_precedence() {
        assert_eq!(
            resolve_reasoning_strategy(None, None),
            Ok(ReasoningStrategy::Adaptive)
        );
        assert_eq!(
            resolve_reasoning_strategy(None, Some("   ")),
            Ok(ReasoningStrategy::Adaptive)
        );
        assert_eq!(
            resolve_reasoning_strategy(None, Some("high")),
            Ok(ReasoningStrategy::Uniform(ReasoningEffort::High))
        );
        assert_eq!(
            resolve_reasoning_strategy(None, Some("xhigh")),
            Ok(ReasoningStrategy::Uniform(ReasoningEffort::XHigh))
        );
        assert_eq!(
            resolve_reasoning_strategy(None, Some("default")),
            Ok(ReasoningStrategy::Explicit)
        );
        assert_eq!(
            resolve_reasoning_strategy(
                Some(ReasoningStrategy::Uniform(ReasoningEffort::Low)),
                Some("high")
            ),
            Ok(ReasoningStrategy::Uniform(ReasoningEffort::Low))
        );
        assert!(resolve_reasoning_strategy(None, Some("bogus")).is_err());
    }

    #[test]
    fn parse_args_handles_help_defaults_and_invalid_inputs()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(parse_args(["review"])?, CliCommand::Review(Box::default()));
        assert!(
            matches!(parse_args(std::iter::empty::<&str>())?, CliCommand::Help(h) if h.contains("review"))
        );
        assert!(matches!(parse_args(["--help"])?, CliCommand::Help(h) if h.contains("review")));
        assert!(matches!(
            parse_args(["review", "--help"])?,
            CliCommand::Help(h)
                if h.contains("--reasoning-effort")
                    && h.contains("--lenses")
                    && h.contains("--disable-lenses")
        ));
        assert!(matches!(parse_args(["unknown"]), Err(CliError::Args(_))));
        assert!(matches!(
            parse_args(["review", "--pr-title", "- Fix leading hyphen title"])?,
            CliCommand::Review(cfg) if cfg.pr_title.as_deref() == Some("- Fix leading hyphen title")
        ));
        for (raw, expected) in [
            ("both", PrDeliveryMode::Both),
            ("inline", PrDeliveryMode::InlineOnly),
            ("summary", PrDeliveryMode::SummaryOnly),
            ("none", PrDeliveryMode::None),
        ] {
            assert!(matches!(
                parse_args(["review", "--delivery", raw])?,
                CliCommand::Review(cfg) if cfg.delivery == expected
            ));
        }
        assert!(matches!(
            parse_args(["review", "--delivery", "invalid"]),
            Err(CliError::Args(_))
        ));
        assert!(matches!(
            parse_args([
                "review",
                "--sandbox",
                "apple-container",
                "--container-image",
                "rust:slim"
            ])?,
            CliCommand::Review(cfg)
                if cfg.sandbox == SandboxBackend::AppleContainer
                    && cfg.container_image == "rust:slim"
        ));
        assert!(matches!(
            parse_args(["review", "--sandbox", "seatbelt"])?,
            CliCommand::Review(cfg)
                if cfg.sandbox == SandboxBackend::Seatbelt
                    && cfg.container_image == DEFAULT_CONTAINER_IMAGE
        ));
        assert!(matches!(
            parse_args(["review", "--sandbox", "docker"]),
            Err(CliError::Args(_))
        ));
        assert!(matches!(
            parse_args(["review", "--review-round", "2", "--max-review-rounds", "0"])?,
            CliCommand::Review(cfg) if cfg.review_round == 2 && cfg.max_review_rounds.is_none()
        ));
        assert!(matches!(
            parse_args(["review", "--review-round", "0"]),
            Err(CliError::Args(_))
        ));
        assert!(matches!(
            parse_args([
                "review",
                "--max-turns",
                "100",
                "--steer-turn",
                "50",
                "--wrap-up-turn",
                "95",
                "--verifier-max-turns",
                "40",
            ])?,
            CliCommand::Review(cfg)
                if cfg.max_turns == Some(100)
                    && cfg.steer_turn == Some(50)
                    && cfg.wrap_up_turn == Some(95)
                    && cfg.verifier_max_turns == Some(40)
        ));
        Ok(())
    }

    #[test]
    fn render_reports_include_route_to_person_and_open_questions()
    -> Result<(), Box<dyn std::error::Error>> {
        let policy_hash = Policy::<CodePrDomain>::new(GateMode::Active)
            .snapshot()
            .hash;
        let report = ReviewRunReport {
            run_id: RunId::parse("run-route-render")?,
            subject: triage_proto::keys::SubjectKey::parse("github:acme/repo#1")?,
            revision: RevisionKey::parse("deadbeef")?,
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
                blocking: false,
                outcome: PrOutcome::RouteToPerson {
                    owner: "Legal & Compliance".to_owned(),
                    reason: "Shortens audit retention without approval.".to_owned(),
                },
                summary: "Needs legal sign-off.".to_owned(),
                findings: Vec::new(),
                open_questions: vec!["Did Legal approve the new 7-day retention?".to_owned()],
                renderable_keys: Vec::new(),
                failed_analyzers: Vec::new(),
            }),
            action_gate: None,
            artifacts: Vec::new(),
        };

        let metrics = InferenceMetrics::default();
        let md = render_markdown_report(&report, Duration::from_millis(50), metrics, 0);
        assert!(md.contains("- Outcome: RouteToPerson (blocking: false)"));
        assert!(md.contains("- Verification: not run"));
        assert!(md.contains(
            "- Route to: Legal & Compliance (Shortens audit retention without approval.)"
        ));
        assert!(md.contains("## Open Questions\n- Did Legal approve the new 7-day retention?"));

        let json_raw = render_json_report(&report, Duration::from_millis(50), metrics, 0)?;
        let parsed: serde_json::Value = serde_json::from_str(&json_raw)?;
        for (ptr, expected) in [
            ("/outcome", "RouteToPerson"),
            ("/verification/status", "not_run"),
            ("/route_to_person/owner", "Legal & Compliance"),
            (
                "/route_to_person/reason",
                "Shortens audit retention without approval.",
            ),
            (
                "/open_questions/0",
                "Did Legal approve the new 7-day retention?",
            ),
        ] {
            assert_eq!(
                parsed.pointer(ptr).and_then(serde_json::Value::as_str),
                Some(expected)
            );
        }
        assert!(
            parsed
                .pointer("/verification/reason")
                .is_some_and(serde_json::Value::is_null)
        );

        let mut fallback_report = report;
        fallback_report.analyze.verification = VerificationStatus::FallbackPreservedRaw {
            reason: "verifier error: invalid JSON".to_owned(),
            raw_count: 2,
        };
        let fallback_md =
            render_markdown_report(&fallback_report, Duration::from_millis(50), metrics, 0);
        assert!(fallback_md.contains(
            "- Verification: fallback preserved 2 raw finding(s) (verifier error: invalid JSON)"
        ));
        let fallback_json =
            render_json_report(&fallback_report, Duration::from_millis(50), metrics, 0)?;
        let fallback: serde_json::Value = serde_json::from_str(&fallback_json)?;
        assert_eq!(
            fallback
                .pointer("/verification/status")
                .and_then(serde_json::Value::as_str),
            Some("fallback_preserved_raw")
        );
        assert_eq!(
            fallback
                .pointer("/verification/reason")
                .and_then(serde_json::Value::as_str),
            Some("verifier error: invalid JSON")
        );
        assert_eq!(
            fallback
                .pointer("/verification/raw_count")
                .and_then(serde_json::Value::as_u64),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn read_bounded_utf8_file_and_load_docs_dir_handle_large_files_gracefully()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = env::temp_dir().join(format!("triage-cli-body-limit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        let ok_path = dir.join("ok.md");
        let big_path = dir.join("oversized.md");
        fs::write(&ok_path, "valid body")?;
        fs::write(&big_path, vec![b'a'; MAX_DOC_FILE_BYTES + 1])?;

        let ok_res = read_bounded_utf8_file(&ok_path, "--pr-body-file");
        let big_res = read_bounded_utf8_file(&big_path, "--pr-body-file");
        let docs = load_docs_dir(Some(&dir))?;

        // Invalid UTF-8 bytes earlier in an oversized file must still error instead of truncating.
        let mut corrupt_bytes = vec![b'a', b'a', b'a', b'a', 0xFF];
        corrupt_bytes.resize(MAX_DOC_FILE_BYTES + 16, b'a');
        let corrupt_path = dir.join("corrupt.md");
        fs::write(&corrupt_path, &corrupt_bytes)?;
        let corrupt_res = read_truncated_utf8_file(&corrupt_path, "doc file", MAX_DOC_FILE_BYTES);

        // Truncating mid-codepoint at the boundary must still succeed cleanly.
        let mut split_utf8 = vec![b'a'; MAX_DOC_FILE_BYTES - 1];
        split_utf8.extend_from_slice("é".as_bytes());
        let split_path = dir.join("split-utf8.md");
        fs::write(&split_path, &split_utf8)?;
        let (split_text, split_truncated) =
            read_truncated_utf8_file(&split_path, "doc file", MAX_DOC_FILE_BYTES)?;
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(ok_res?, "valid body");
        assert!(matches!(big_res, Err(CliError::Runtime(msg)) if msg.contains("exceeds")));
        assert!(corrupt_res.is_err());
        assert!(split_truncated);
        assert_eq!(split_text.len(), MAX_DOC_FILE_BYTES - 1);
        assert_eq!(docs.len(), 2);
        let oversized = docs
            .iter()
            .find(|d| d.id == "oversized")
            .ok_or("missing truncated oversized doc")?;
        assert_eq!(oversized.content.len(), MAX_DOC_FILE_BYTES);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn load_docs_dir_allows_internal_symlinks_skips_escapes_and_caps_counts_gracefully()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::symlink;

        let base = env::temp_dir().join(format!("triage-cli-docs-security-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let outside = base.join("outside.md");
        let symlink_dir = base.join("with-symlink");
        let nested_dir = symlink_dir.join("nested");
        let count_dir = base.join("too-many-files");
        let total_dir = base.join("too-many-bytes");
        fs::create_dir_all(&nested_dir)?;
        fs::create_dir_all(&count_dir)?;
        fs::create_dir_all(&total_dir)?;

        fs::write(&outside, "secret outside docs_dir")?;
        let internal_target = nested_dir.join("spec.md");
        fs::write(&internal_target, "safe internal spec")?;
        symlink(&outside, symlink_dir.join("escape.md"))?;
        symlink(Path::new("nested/spec.md"), symlink_dir.join("internal.md"))?;
        let symlink_docs = load_docs_dir(Some(&symlink_dir))?;

        for idx in 0..=MAX_DOC_FILES {
            fs::write(count_dir.join(format!("doc-{idx:03}.md")), "ok")?;
        }
        let count_docs = load_docs_dir(Some(&count_dir))?;

        // 5 files of 2 MiB each = 10 MiB > MAX_DOCS_TOTAL_BYTES (8 MiB).
        let chunk = vec![b'x'; MAX_DOC_FILE_BYTES];
        for idx in 0..5 {
            fs::write(total_dir.join(format!("big-{idx}.md")), &chunk)?;
        }
        let total_docs = load_docs_dir(Some(&total_dir))?;
        let _ = fs::remove_dir_all(&base);

        assert_eq!(symlink_docs.len(), 1);
        assert_eq!(
            symlink_docs.first().map(|d| d.content.as_str()),
            Some("safe internal spec")
        );
        assert_eq!(count_docs.len(), MAX_DOC_FILES);
        let loaded_total: usize = total_docs.iter().map(|d| d.content.len()).sum();
        assert_eq!(loaded_total, MAX_DOCS_TOTAL_BYTES);
        assert_eq!(total_docs.len(), 4);
        Ok(())
    }

    #[test]
    fn runtime_wiring_uses_unified_default_turn_limits() {
        let client: Arc<dyn LlmClient> =
            Arc::new(triage_llm::client::MockLlmClient::new(Vec::new()));
        let isolation: Arc<dyn Isolation> = Arc::new(MockIsolation::new(Vec::new()));
        let wiring = RuntimeWiring::new(
            client,
            isolation,
            "test-model".to_owned(),
            ReasoningStrategy::Adaptive,
        );
        assert_eq!(wiring.turn_budget.max_turns, Some(DEFAULT_MAX_TURNS));
        assert_eq!(wiring.turn_budget.soft_steer_turn, Some(25));
        assert_eq!(wiring.turn_budget.wrap_up_turn, Some(45));
        assert_eq!(
            wiring.turn_budget.verifier_max_turns,
            Some(DEFAULT_VERIFIER_MAX_TURNS)
        );
        assert_eq!(wiring.reasoning, ReasoningStrategy::Adaptive);
    }

    fn make_test_brief_finding(
        rule: &str,
        kind: PrSignalKind,
        title: &str,
    ) -> Result<BriefFinding<CodePrDomain>, Box<dyn std::error::Error>> {
        use triage_git::domain::{PrFindingExt, PrSeverity};
        use triage_proto::domain::{Finding, RuleMode};
        use triage_proto::keys::{Fingerprint, RuleId};
        use triage_proto::stages::AnchorPlacement;

        let rule_id = RuleId::parse(rule)?;
        Ok(BriefFinding {
            finding: Finding {
                fingerprint: Fingerprint::derive(&rule_id, "src/lib.rs", title),
                rule_id,
                title: title.to_owned(),
                summary: format!("detail for {title}"),
                anchor: None,
                confidence_bps: 8_500,
                ext: PrFindingExt {
                    kind,
                    severity: PrSeverity::Medium,
                    evidence: String::new(),
                    fixes: Vec::new(),
                },
            },
            effective_mode: RuleMode::Comment,
            weight_bps: 10_000,
            placement: AnchorPlacement::Unanchored,
        })
    }

    #[test]
    fn render_reports_order_signal_sections_and_emit_findings_by_kind()
    -> Result<(), Box<dyn std::error::Error>> {
        let policy_hash = Policy::<CodePrDomain>::new(GateMode::Active)
            .snapshot()
            .hash;
        let report = ReviewRunReport {
            run_id: RunId::parse("run-signal-order")?,
            subject: triage_proto::keys::SubjectKey::parse("github:acme/repo#2")?,
            revision: RevisionKey::parse("deadbeef")?,
            policy_hash,
            gather: GatherStageOutput { calls: Vec::new() },
            analyze: AnalyzeStageOutput {
                per_analyzer: Vec::new(),
                findings: Vec::new(),
                ruled_out: Vec::new(),
                verification: VerificationStatus::Verified {
                    kept: 4,
                    dismissed: 0,
                },
                failed_analyzers: Vec::new(),
            },
            brief: Some(Brief {
                blocking: false,
                outcome: PrOutcome::AuthorFix,
                summary: "Drift and risk detected.".to_owned(),
                findings: vec![
                    make_test_brief_finding(
                        "triage.review.logic/nil",
                        PrSignalKind::Defect,
                        "Null bug",
                    )?,
                    make_test_brief_finding(
                        "triage.review.busywork/knob",
                        PrSignalKind::ChurnBloat,
                        "Unused knob",
                    )?,
                    make_test_brief_finding(
                        "triage.review.architecture/mig",
                        PrSignalKind::ProductRisk,
                        "Drops table",
                    )?,
                    make_test_brief_finding(
                        "triage.review.intent/claim",
                        PrSignalKind::IntentDrift,
                        "Breaks web mode",
                    )?,
                ],
                open_questions: vec!["Confirm default mode for existing installs?".to_owned()],
                renderable_keys: Vec::new(),
                failed_analyzers: Vec::new(),
            }),
            action_gate: None,
            artifacts: Vec::new(),
        };

        let md = render_markdown_report(
            &report,
            Duration::from_millis(10),
            InferenceMetrics::default(),
            0,
        );
        let idx_intent = md
            .find("## Intent & Drift")
            .ok_or("missing Intent & Drift")?;
        let idx_product = md
            .find("## Product & Migration Risk")
            .ok_or("missing Product & Migration Risk")?;
        let idx_churn = md
            .find("## Churn & Bloat Flags")
            .ok_or("missing Churn & Bloat Flags")?;
        let idx_questions = md
            .find("## Open Questions")
            .ok_or("missing Open Questions")?;
        let idx_defects = md
            .find("## Verified Defects")
            .ok_or("missing Verified Defects")?;
        assert!(idx_intent < idx_product);
        assert!(idx_product < idx_churn);
        assert!(idx_churn < idx_questions);
        assert!(idx_questions < idx_defects);

        let json_raw = render_json_report(
            &report,
            Duration::from_millis(10),
            InferenceMetrics::default(),
            0,
        )?;
        let parsed: serde_json::Value = serde_json::from_str(&json_raw)?;
        for kind in ["intent_drift", "product_risk", "churn_bloat", "defect"] {
            assert_eq!(
                parsed
                    .pointer(&format!("/findings_by_kind/{kind}"))
                    .and_then(serde_json::Value::as_u64),
                Some(1)
            );
        }
        assert_eq!(
            parsed
                .pointer("/findings/0/kind")
                .and_then(serde_json::Value::as_str),
            Some("defect")
        );
        Ok(())
    }

    #[test]
    fn unbounded_cli_turn_budget_preserves_soft_steer_and_clears_legacy_steer()
    -> Result<(), Box<dyn std::error::Error>> {
        let CliCommand::Review(unbounded_no_steer) = parse_args(["review", "--max-turns", "0"])?
        else {
            return Err("expected Review command".into());
        };
        let budget_none = resolve_turn_budget(&unbounded_no_steer, None, None, None, None)?;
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
        let budget_40 = resolve_turn_budget(&unbounded_steer_40, None, None, None, None)?;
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
    fn resolve_analyzer_specs_honors_cli_flags_env_precedence_and_validation()
    -> Result<(), Box<dyn std::error::Error>> {
        let CliCommand::Review(include_cfg) =
            parse_args(["review", "--lenses", "logic,contracts,security"])?
        else {
            return Err("expected Review command".into());
        };
        let included = resolve_analyzer_specs(&include_cfg, Some("intent"), None)?;
        let included_ids: Vec<&str> = included.iter().map(|spec| spec.plugin_id).collect();
        assert_eq!(
            included_ids,
            vec![
                plugin_review_pack::PLUGIN_ID_LOGIC,
                plugin_review_pack::PLUGIN_ID_CONTRACTS,
                plugin_review_pack::PLUGIN_ID_SECURITY,
            ]
        );

        let CliCommand::Review(disable_cfg) =
            parse_args(["review", "--disable-lenses", "simplicity,busywork"])?
        else {
            return Err("expected Review command".into());
        };
        let excluded = resolve_analyzer_specs(&disable_cfg, None, Some("intent"))?;
        assert_eq!(excluded.len(), 5);
        assert!(excluded.iter().all(|spec| {
            spec.plugin_id != plugin_review_pack::PLUGIN_ID_SIMPLICITY
                && spec.plugin_id != plugin_review_pack::PLUGIN_ID_BUSYWORK
        }));

        let from_env = resolve_analyzer_specs(
            &ReviewConfig::default(),
            Some("logic, security"),
            Some("triage.review.security"),
        )?;
        assert_eq!(from_env.len(), 1);
        assert_eq!(
            from_env.first().map(|spec| spec.plugin_id),
            Some(plugin_review_pack::PLUGIN_ID_LOGIC)
        );

        let unknown = resolve_analyzer_specs(&ReviewConfig::default(), Some("unknown"), None);
        assert!(matches!(unknown, Err(CliError::Config(msg)) if msg.contains("unknown")));

        let CliCommand::Review(empty_cfg) = parse_args(["review", "--lenses", ""])? else {
            return Err("expected Review command".into());
        };
        let empty = resolve_analyzer_specs(&empty_cfg, None, None);
        assert!(matches!(
            empty,
            Err(CliError::Config(msg)) if msg.contains("at least one review lens must remain enabled")
        ));
        Ok(())
    }
}
