//! CLI argument parsing, composition root, metrics accounting, and report rendering.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use clap::error::ErrorKind;
use clap::{ArgAction, Args, CommandFactory as _, Parser, Subcommand, ValueEnum};
use plugin_code_graph::CodeGraphPluginPack;
use plugin_dep_delta::DepDeltaPluginPack;
use plugin_docs::DocsPluginPack;
use plugin_git::GitPluginPack;
use plugin_github::GitHubPluginPack;
use plugin_review_pack::{ReasoningStrategy, ReviewPluginPack};
use serde::Serialize;
use triage_git::CodePrDomain;
use triage_git::domain::{
    LinkedDoc, PrBlockingPolicy, PrDeliveryMode, PrEvent, PrOutboundAction, PrOutcome, PrPolicyExt,
    PrReviewContext, PrTrigger,
};
use triage_git::git::{git_diff_parsed, git_rev_parse};
use triage_llm::agent::AgentLoopConfig;
use triage_llm::client::{
    ChatRequest, ChatResponse, DEFAULT_TIMEOUT_SECS, LlmClient, OpenAiCompatClient, ReasoningEffort,
};
use triage_llm::error::LlmError;
use triage_llm::shell::MockIsolation;
use triage_proto::domain::{GateMode, Policy};
use triage_proto::engine::{ReviewRunReport, TriageEngine};
use triage_proto::hooks::StageError;
use triage_proto::isolation::{IsolatedCommand, IsolatedOutput, Isolation, IsolationError};
use triage_proto::keys::{KeyError, RevisionKey, RunId};
use triage_proto::stages::{ActionVisibility, Brief, BriefFinding, VerificationStatus};

use crate::mock::{MOCK_MODEL_NAME, ScriptedMockClient};
use crate::seatbelt::MacOsSeatbeltIsolation;

const DEFAULT_MAX_TURNS: usize = 12;
const DEFAULT_VERIFIER_MAX_TURNS: usize = 8;
const MAX_CODE_GRAPH_CALLERS: usize = 60;
const MAX_CODE_GRAPH_CALLERS_PER_SYMBOL: usize = 6;
const MAX_CODE_GRAPH_MARKDOWN_BYTES: usize = 24_000;
const MAX_CODE_GRAPH_MATCHES_PER_FILE: usize = 2;
const MAX_DOC_FILE_BYTES: usize = 2 * 1024 * 1024;

/// Output format for the rendered CLI review report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    /// Human-readable Markdown summary report.
    #[default]
    Markdown,
    /// Structured JSON summary report.
    Json,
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewConfig {
    /// Local git repository root (default `.`).
    pub repo_root: PathBuf,
    /// Base git ref or commit SHA (default `HEAD~1`).
    pub base_ref: String,
    /// Head git ref or commit SHA (default `HEAD`).
    pub head_ref: String,
    /// Optional pull-request title.
    pub pr_title: Option<String>,
    /// Optional path to a file containing the pull-request body.
    pub pr_body_file: Option<PathBuf>,
    /// Optional directory containing `.md` or `.txt` specification files.
    pub docs_dir: Option<PathBuf>,
    /// Comment delivery mode (default [`PrDeliveryMode::Both`]).
    pub delivery: PrDeliveryMode,
    /// Blocking escalation policy (default [`PrBlockingPolicy::BlockRulesOnly`]).
    pub blocking_policy: PrBlockingPolicy,
    /// Requests automatic merge when the review finishes clean.
    pub auto_merge_on_clean: bool,
    /// Controls Stage 5 finding visibility (`VisibleOnly` vs `AllFindings`).
    pub visibility: ActionVisibility,
    /// Enables the Stage 3 Skeptic Verifier post-hook.
    pub enable_verifier: bool,
    /// Optional Stage 2 gather-pack toggles (`dep-delta`, `code-graph`).
    pub gather_packs: GatherPacksConfig,
    /// Optional CLI reasoning-strategy override (`None` falls back to `TRIAGE_REASONING_EFFORT`
    /// or [`ReasoningStrategy::Adaptive`]).
    pub reasoning_effort: Option<ReasoningStrategy>,
    /// Runs offline smoke mode with deterministic scripted responses and mock isolation.
    pub mock: bool,
    /// Output report format (`Markdown` or `Json`).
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
            blocking_policy: PrBlockingPolicy::BlockRulesOnly,
            auto_merge_on_clean: false,
            visibility: ActionVisibility::VisibleOnly,
            enable_verifier: true,
            gather_packs: GatherPacksConfig::default(),
            reasoning_effort: None,
            mock: false,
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
    Review(ReviewConfig),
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

impl CountingIsolation {
    fn new(inner: Arc<dyn Isolation>) -> Self {
        Self {
            inner,
            executed_commands: AtomicU64::new(0),
        }
    }

    fn executed_commands(&self) -> u64 {
        self.executed_commands.load(Ordering::Relaxed)
    }
}

impl Isolation for CountingIsolation {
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
    Review(Box<ReviewArgs>),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DeliveryArg {
    Both,
    Inline,
    Summary,
    None,
}

impl From<DeliveryArg> for PrDeliveryMode {
    fn from(value: DeliveryArg) -> Self {
        match value {
            DeliveryArg::Both => Self::Both,
            DeliveryArg::Inline => Self::InlineOnly,
            DeliveryArg::Summary => Self::SummaryOnly,
            DeliveryArg::None => Self::None,
        }
    }
}

#[derive(Debug, Args)]
struct PolicyArgs {
    /// Use `PrBlockingPolicy::AdvisoryOnly`
    #[arg(long)]
    advisory_only: bool,
    /// Plan `AutoMerge` when review finishes clean
    #[arg(long)]
    auto_merge_on_clean: bool,
    /// Pass all findings to `ActionPlanner` (`ActionVisibility::AllFindings`)
    #[arg(long)]
    all_findings: bool,
}

#[derive(Debug, Args)]
struct ReviewArgs {
    /// Repository root directory
    #[arg(long, default_value = ".")]
    repo: PathBuf,
    /// Base git ref
    #[arg(long, default_value = "HEAD~1")]
    base: String,
    /// Head git ref
    #[arg(long, default_value = "HEAD")]
    head: String,
    /// Pull request title
    #[arg(long, allow_hyphen_values = true)]
    pr_title: Option<String>,
    /// Path to pull request description file
    #[arg(long)]
    pr_body_file: Option<PathBuf>,
    /// Directory containing .md/.txt linked docs
    #[arg(long)]
    docs_dir: Option<PathBuf>,
    /// Comment delivery mode
    #[arg(long, value_enum, default_value_t = DeliveryArg::Both)]
    delivery: DeliveryArg,
    /// Reasoning effort: adaptive | low | medium | high | xhigh | default
    #[arg(long, value_name = "MODE", value_parser = parse_reasoning_cli)]
    reasoning_effort: Option<ReasoningStrategy>,
    #[command(flatten)]
    policy: PolicyArgs,
    /// Disable Stage 3 Skeptic Verifier post-hook
    #[arg(long = "no-verifier", action = ArgAction::SetFalse)]
    enable_verifier: bool,
    #[command(flatten)]
    gather_packs: GatherPacksConfig,
    /// Offline smoke mode using `MockLlmClient` + `MockIsolation`
    #[arg(long)]
    mock: bool,
    /// Emit structured JSON report instead of Markdown
    #[arg(long)]
    json: bool,
}

impl From<ReviewArgs> for ReviewConfig {
    fn from(args: ReviewArgs) -> Self {
        Self {
            repo_root: args.repo,
            base_ref: args.base,
            head_ref: args.head,
            pr_title: args.pr_title,
            pr_body_file: args.pr_body_file,
            docs_dir: args.docs_dir,
            delivery: args.delivery.into(),
            blocking_policy: if args.policy.advisory_only {
                PrBlockingPolicy::AdvisoryOnly
            } else {
                PrBlockingPolicy::BlockRulesOnly
            },
            auto_merge_on_clean: args.policy.auto_merge_on_clean,
            visibility: if args.policy.all_findings {
                ActionVisibility::AllFindings
            } else {
                ActionVisibility::VisibleOnly
            },
            enable_verifier: args.enable_verifier,
            gather_packs: args.gather_packs,
            reasoning_effort: args.reasoning_effort,
            mock: args.mock,
            output_format: if args.json {
                OutputFormat::Json
            } else {
                OutputFormat::Markdown
            },
        }
    }
}

/// Parses CLI arguments (excluding `argv[0]`) into a [`CliCommand`].
///
/// # Errors
///
/// Returns [`CliError::Args`] on unknown subcommands, unknown flags, missing flag values,
/// or invalid `--delivery` / `--reasoning-effort` values.
pub fn parse_args<I, S>(args: I) -> Result<CliCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let tokens = std::iter::once("triage-cli".to_owned())
        .chain(args.into_iter().map(|s| s.as_ref().to_owned()));
    match Cli::try_parse_from(tokens) {
        Ok(Cli {
            command: Some(CliSubcommand::Review(review)),
        }) => Ok(CliCommand::Review((*review).into())),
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
    let repo_root = fs::canonicalize(&config.repo_root).map_err(|err| {
        CliError::Runtime(format!(
            "failed to resolve repo '{}': {err}",
            config.repo_root.display()
        ))
    })?;
    let runtime = if config.mock {
        let diff =
            git_diff_parsed(&repo_root, &config.base_ref, &config.head_ref).map_err(|err| {
                CliError::Runtime(format!("failed to inspect git diff for mock: {err}"))
            })?;
        RuntimeWiring {
            client: Arc::new(ScriptedMockClient::for_diff(&diff)),
            isolation: Arc::new(MockIsolation::new(Vec::new())),
            model: MOCK_MODEL_NAME.to_owned(),
            max_turns: None,
            verifier_max_turns: None,
        }
    } else {
        build_live_runtime(&repo_root)?
    };
    let trigger = build_trigger(config, repo_root)?;

    let counting = Arc::new(CountingLlmClient::new(runtime.client));
    let counting_isolation = Arc::new(CountingIsolation::new(runtime.isolation));
    let engine = build_engine(
        config,
        &runtime.model,
        runtime.max_turns,
        runtime.verifier_max_turns,
        Arc::clone(&counting),
        Arc::clone(&counting_isolation),
    )?;

    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: config.delivery,
        blocking_policy: config.blocking_policy,
        auto_merge_on_clean: config.auto_merge_on_clean,
        ..PrPolicyExt::default()
    });

    let dispatch = engine.handle_trigger(trigger, &policy).map_err(|err| {
        let metrics = counting.snapshot();
        let executed_commands = counting_isolation.executed_commands();
        CliError::Runtime(format!(
            "review pipeline failed (llm_calls={}, executed_commands={executed_commands}): {err}",
            metrics.calls
        ))
    })?;
    let report = dispatch
        .reviews
        .into_iter()
        .next()
        .ok_or_else(|| CliError::Runtime("engine produced no review report".to_owned()))?;

    let duration = started.elapsed();
    let metrics = counting.snapshot();
    let executed_commands = counting_isolation.executed_commands();
    let rendered = match config.output_format {
        OutputFormat::Markdown => {
            render_markdown_report(&report, duration, metrics, executed_commands)
        }
        OutputFormat::Json => render_json_report(&report, duration, metrics, executed_commands)?,
    };

    Ok(CliReviewOutput {
        report,
        duration,
        metrics,
        executed_commands,
        rendered,
    })
}

fn build_engine(
    config: &ReviewConfig,
    model: &str,
    max_turns: Option<usize>,
    verifier_max_turns: Option<usize>,
    counting: Arc<CountingLlmClient>,
    counting_isolation: Arc<CountingIsolation>,
) -> Result<TriageEngine<CodePrDomain>, CliError> {
    let reasoning = resolve_reasoning_strategy(
        config.reasoning_effort,
        env::var("TRIAGE_REASONING_EFFORT").ok().as_deref(),
    )?;
    let mut review_pack = ReviewPluginPack::new(
        counting as Arc<dyn LlmClient>,
        counting_isolation as Arc<dyn Isolation>,
        model.to_owned(),
    )
    .with_reasoning_strategy(reasoning);
    if let Some(limit) = max_turns {
        let mut agent_config = AgentLoopConfig::new(model.to_owned());
        agent_config.max_turns = Some(limit);
        review_pack = review_pack.with_agent_config(agent_config);
    }
    if verifier_max_turns.is_some() {
        review_pack = review_pack.with_verifier_max_turns(verifier_max_turns);
    }
    if !config.enable_verifier {
        review_pack = review_pack.without_verifier();
    }

    let mut github_pack = GitHubPluginPack::new();
    if config.visibility == ActionVisibility::AllFindings {
        github_pack = github_pack.with_all_findings();
    }

    let mut engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(DocsPluginPack::new())?;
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

fn build_trigger(config: &ReviewConfig, repo_root: PathBuf) -> Result<PrTrigger, CliError> {
    let head_sha = git_rev_parse(&repo_root, &config.head_ref)
        .map_err(|err| CliError::Runtime(format!("failed to resolve --head ref: {err}")))?;
    let pr_body = read_optional_body(config.pr_body_file.as_deref())?;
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
        },
    })))
}

struct RuntimeWiring {
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    model: String,
    max_turns: Option<usize>,
    verifier_max_turns: Option<usize>,
}

fn build_live_runtime(repo_root: &Path) -> Result<RuntimeWiring, CliError> {
    let base_url = env_first(&["TRIAGE_API_BASE_URL", "OPENAI_BASE_URL"]).ok_or_else(|| {
        CliError::Config("missing TRIAGE_API_BASE_URL or OPENAI_BASE_URL for live mode".to_owned())
    })?;
    let api_key = env_first(&["TRIAGE_API_KEY", "OPENAI_API_KEY"]);
    let model = env_first(&["TRIAGE_MODEL", "OPENAI_MODEL"]).ok_or_else(|| {
        CliError::Config("missing TRIAGE_MODEL or OPENAI_MODEL for live mode".to_owned())
    })?;
    let timeout_secs = match env::var("TRIAGE_TIMEOUT_SECS") {
        Ok(raw) if !raw.trim().is_empty() => raw
            .trim()
            .parse::<u64>()
            .map_err(|_| CliError::Config(format!("invalid TRIAGE_TIMEOUT_SECS '{raw}'")))?,
        _ => DEFAULT_TIMEOUT_SECS,
    };
    let (max_turns, verifier_max_turns) =
        resolve_max_turns(env::var("TRIAGE_MAX_TURNS").ok().as_deref())?;

    let mut client = OpenAiCompatClient::new(&base_url, api_key.as_deref())
        .map_err(|err| CliError::Config(format!("invalid LLM client config: {err}")))?
        .with_timeout_secs(timeout_secs);
    if let Some(ca_path) = env_non_empty("TRIAGE_CA_CERT") {
        client = client
            .with_ca_cert(ca_path)
            .map_err(|err| CliError::Config(format!("invalid TRIAGE_CA_CERT: {err}")))?;
    }
    if let Some(pin) = env_non_empty("TRIAGE_TLS_PINNED_PUBKEY") {
        client = client
            .with_pinned_pubkey(pin)
            .map_err(|err| CliError::Config(format!("invalid TRIAGE_TLS_PINNED_PUBKEY: {err}")))?;
    }
    let isolation = MacOsSeatbeltIsolation::new(repo_root)
        .map_err(|err| CliError::Runtime(format!("failed to initialize OS sandbox: {err}")))?;

    Ok(RuntimeWiring {
        client: Arc::new(client),
        isolation: Arc::new(isolation),
        model,
        max_turns,
        verifier_max_turns,
    })
}

fn resolve_max_turns(raw: Option<&str>) -> Result<(Option<usize>, Option<usize>), CliError> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((Some(DEFAULT_MAX_TURNS), Some(DEFAULT_VERIFIER_MAX_TURNS)));
    };
    let parsed = raw
        .parse::<usize>()
        .map_err(|_| CliError::Config(format!("invalid TRIAGE_MAX_TURNS '{raw}'")))?;
    if parsed == 0 {
        return Ok((None, None));
    }
    Ok((Some(parsed), Some(parsed)))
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

fn read_optional_body(path: Option<&Path>) -> Result<String, CliError> {
    let Some(file_path) = path else {
        return Ok(String::new());
    };
    fs::read_to_string(file_path).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read --pr-body-file '{}': {err}",
            file_path.display()
        ))
    })
}

fn load_docs_dir(dir: Option<&Path>) -> Result<Vec<LinkedDoc>, CliError> {
    let Some(docs_dir) = dir else {
        return Ok(Vec::new());
    };
    let read_dir = fs::read_dir(docs_dir).map_err(|err| {
        CliError::Runtime(format!(
            "failed to read --docs-dir '{}': {err}",
            docs_dir.display()
        ))
    })?;

    let mut entries = Vec::new();
    for entry_res in read_dir {
        let entry = entry_res
            .map_err(|err| CliError::Runtime(format!("failed iterating --docs-dir: {err}")))?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("txt")
                })
        {
            entries.push(path);
        }
    }
    entries.sort();

    let mut docs = Vec::with_capacity(entries.len());
    for path in entries {
        let meta = fs::metadata(&path).map_err(|err| {
            CliError::Runtime(format!("failed to stat '{}': {err}", path.display()))
        })?;
        if usize::try_from(meta.len()).unwrap_or(usize::MAX) > MAX_DOC_FILE_BYTES {
            return Err(CliError::Runtime(format!(
                "doc file '{}' exceeds {MAX_DOC_FILE_BYTES} byte limit",
                path.display()
            )));
        }
        let content = fs::read_to_string(&path).map_err(|err| {
            CliError::Runtime(format!("failed to read '{}': {err}", path.display()))
        })?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("doc")
            .to_owned();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("doc.md")
            .to_owned();
        docs.push(LinkedDoc {
            id: stem.clone(),
            title: stem,
            source: file_name,
            content,
        });
    }
    Ok(docs)
}

fn format_local_repo_slug(repo_root: &Path) -> String {
    let raw = repo_root
        .file_name()
        .and_then(|s| s.to_str())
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

fn verification_status_label(status: &VerificationStatus) -> &'static str {
    match status {
        VerificationStatus::NotRun => "not_run",
        VerificationStatus::Verified { .. } => "verified",
        VerificationStatus::FallbackPreservedRaw { .. } => "fallback_preserved_raw",
    }
}

fn format_anchor(bf: &BriefFinding<CodePrDomain>) -> String {
    bf.finding.anchor.as_ref().map_or_else(
        || "unanchored".to_owned(),
        |a| format!("{}:{}-{}", a.path, a.start_line, a.end_line),
    )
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
    if let Some(b) = brief
        && !b.summary.is_empty()
    {
        let _ = writeln!(out, "- Summary: {}", b.summary);
    }

    if !findings.is_empty() {
        let _ = writeln!(out, "\n## Findings");
        for bf in findings {
            let _ = writeln!(
                out,
                "- [{}] {} ({}) {}: {}",
                bf.finding.ext.severity.as_str(),
                bf.finding.rule_id,
                format_anchor(bf),
                bf.finding.title,
                bf.finding.summary
            );
        }
    }

    if let Some(b) = brief
        && !b.open_questions.is_empty()
    {
        let _ = writeln!(out, "\n## Open Questions");
        for question in &b.open_questions {
            let _ = writeln!(out, "- {question}");
        }
    }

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

#[derive(Serialize)]
struct JsonReport<'a> {
    outcome: &'static str,
    blocking: bool,
    verification_status: &'static str,
    verification_reason: Option<&'a str>,
    summary: &'a str,
    route_to_person: Option<JsonRouteToPerson<'a>>,
    open_questions: &'a [String],
    findings_count: usize,
    findings: Vec<JsonFinding<'a>>,
    actions: ActionCounts,
    metrics: JsonMetrics,
}

#[derive(Serialize)]
struct JsonRouteToPerson<'a> {
    owner: &'a str,
    reason: &'a str,
}

#[derive(Serialize)]
struct JsonFinding<'a> {
    rule: &'a str,
    plugin: &'a str,
    severity: &'static str,
    title: &'a str,
    summary: &'a str,
    path: &'a str,
    start_line: u32,
    end_line: u32,
    evidence: &'a str,
}

#[derive(Serialize)]
struct JsonMetrics {
    duration_ms: u64,
    llm_calls: u64,
    executed_commands: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    cache_hit_pct: f64,
    completion_tokens: u64,
}

fn render_json_report(
    report: &ReviewRunReport<CodePrDomain>,
    duration: Duration,
    metrics: InferenceMetrics,
    executed_commands: u64,
) -> Result<String, CliError> {
    let brief = report.brief.as_ref();
    let findings_slice = brief.map_or(&[][..], |b| b.findings.as_slice());
    let verification_reason = match &report.analyze.verification {
        VerificationStatus::FallbackPreservedRaw { reason, .. } => Some(reason.as_str()),
        VerificationStatus::NotRun | VerificationStatus::Verified { .. } => None,
    };
    let route_to_person = match brief.map(|b| &b.outcome) {
        Some(PrOutcome::RouteToPerson { owner, reason }) => {
            Some(JsonRouteToPerson { owner, reason })
        }
        _ => None,
    };
    let findings = findings_slice
        .iter()
        .map(|bf| {
            let (path, start_line, end_line) = bf
                .finding
                .anchor
                .as_ref()
                .map_or(("", 0, 0), |a| (a.path.as_str(), a.start_line, a.end_line));
            JsonFinding {
                rule: bf.finding.rule_id.as_str(),
                plugin: bf.finding.rule_id.plugin_prefix(),
                severity: bf.finding.ext.severity.as_str(),
                title: &bf.finding.title,
                summary: &bf.finding.summary,
                path,
                start_line,
                end_line,
                evidence: &bf.finding.ext.evidence,
            }
        })
        .collect();
    let hit_tenths = u32::try_from(metrics.cache_hit_tenths_pct()).unwrap_or(1_000);
    let payload = JsonReport {
        outcome: outcome_label(brief),
        blocking: brief.is_some_and(|b| b.blocking),
        verification_status: verification_status_label(&report.analyze.verification),
        verification_reason,
        summary: brief.map_or("", |b| b.summary.as_str()),
        route_to_person,
        open_questions: brief.map_or(&[][..], |b| b.open_questions.as_slice()),
        findings_count: findings_slice.len(),
        findings,
        actions: count_actions(report),
        metrics: JsonMetrics {
            duration_ms: u64::try_from(duration.as_millis()).unwrap_or(u64::MAX),
            llm_calls: metrics.calls,
            executed_commands,
            prompt_tokens: metrics.prompt_tokens,
            cached_tokens: metrics.cached_tokens,
            cache_hit_pct: f64::from(hit_tenths) / 10.0,
            completion_tokens: metrics.completion_tokens,
        },
    };
    Ok(serde_json::to_string_pretty(&payload)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_max_turns_defaults_to_12_and_8_treats_zero_as_unlimited_and_rejects_garbage() {
        assert_eq!(
            resolve_max_turns(None),
            Ok((Some(DEFAULT_MAX_TURNS), Some(DEFAULT_VERIFIER_MAX_TURNS)))
        );
        assert_eq!(
            resolve_max_turns(Some("   ")),
            Ok((Some(DEFAULT_MAX_TURNS), Some(DEFAULT_VERIFIER_MAX_TURNS)))
        );
        assert_eq!(resolve_max_turns(Some("0")), Ok((None, None)));
        assert_eq!(resolve_max_turns(Some("20")), Ok((Some(20), Some(20))));
        assert!(resolve_max_turns(Some("abc")).is_err());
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
    fn parse_args_handles_help_empty_and_invalid_inputs() -> Result<(), Box<dyn std::error::Error>>
    {
        assert!(
            matches!(parse_args(std::iter::empty::<&str>())?, CliCommand::Help(h) if h.contains("review"))
        );
        assert!(matches!(parse_args(["--help"])?, CliCommand::Help(h) if h.contains("review")));
        assert!(
            matches!(parse_args(["review", "--help"])?, CliCommand::Help(h) if h.contains("--reasoning-effort"))
        );
        assert!(matches!(parse_args(["unknown"]), Err(CliError::Args(_))));
        assert!(matches!(
            parse_args(["review", "--pr-title", "- Fix leading hyphen title"])?,
            CliCommand::Review(cfg) if cfg.pr_title.as_deref() == Some("- Fix leading hyphen title")
        ));
        assert!(matches!(
            parse_args(["review", "--delivery", "invalid"]),
            Err(CliError::Args(_))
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
            gather: triage_proto::stages::GatherStageOutput { calls: Vec::new() },
            analyze: triage_proto::stages::AnalyzeStageOutput {
                per_analyzer: Vec::new(),
                findings: Vec::new(),
                ruled_out: Vec::new(),
                verification: VerificationStatus::NotRun,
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
            }),
            action_gate: None,
            artifacts: Vec::new(),
        };

        let metrics = InferenceMetrics::default();
        let md = render_markdown_report(&report, Duration::from_millis(50), metrics, 0);
        assert!(md.contains("- Outcome: RouteToPerson (blocking: false)"));
        assert!(md.contains(
            "- Route to: Legal & Compliance (Shortens audit retention without approval.)"
        ));
        assert!(md.contains("## Open Questions\n- Did Legal approve the new 7-day retention?"));

        let json_raw = render_json_report(&report, Duration::from_millis(50), metrics, 0)?;
        let parsed: serde_json::Value = serde_json::from_str(&json_raw)?;
        for (ptr, expected) in [
            ("/outcome", "RouteToPerson"),
            ("/verification_status", "not_run"),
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
                .pointer("/verification_reason")
                .is_some_and(serde_json::Value::is_null)
        );

        let mut fallback_report = report;
        fallback_report.analyze.verification = VerificationStatus::FallbackPreservedRaw {
            reason: "verifier error: invalid JSON".to_owned(),
            raw_count: 2,
        };
        let fallback_json =
            render_json_report(&fallback_report, Duration::from_millis(50), metrics, 0)?;
        let fallback: serde_json::Value = serde_json::from_str(&fallback_json)?;
        assert_eq!(
            fallback
                .pointer("/verification_status")
                .and_then(serde_json::Value::as_str),
            Some("fallback_preserved_raw")
        );
        assert_eq!(
            fallback
                .pointer("/verification_reason")
                .and_then(serde_json::Value::as_str),
            Some("verifier error: invalid JSON")
        );
        Ok(())
    }
}
