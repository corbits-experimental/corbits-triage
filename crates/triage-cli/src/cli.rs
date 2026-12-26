//! CLI flag definitions, argument parsing, lens filtering, and reasoning/turn-override parsers.

use std::path::PathBuf;

use clap::builder::{BoolValueParser, PathBufValueParser, PossibleValuesParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::{ArgAction, Args, CommandFactory as _, Parser, Subcommand};
use plugin_isolation_apple_container::DEFAULT_CONTAINER_IMAGE;
use plugin_review_pack::{
    AnalyzerSpec, ReasoningStrategy, default_analyzer_specs, filter_analyzer_specs,
};
use triage_git::domain::{PrBlockingPolicy, PrDeliveryMode};
use triage_llm::client::ReasoningEffort;
use triage_proto::stages::ActionVisibility;

use crate::runner::CliError;

/// Output format for the rendered CLI review report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    /// Human-readable Markdown summary report.
    #[default]
    Markdown,
    /// Structured JSON summary report.
    Json,
}

/// Whether the verifier makes a final cut after its checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum FinalCut {
    /// Every finding that the checks keep goes out with the severity that its check gave it.
    #[default]
    Off,
    /// One conversation sees every kept finding of the change together and says which ones a
    /// maintainer must see before the merge. Each other finding stays in the review as a note.
    On,
}

/// Execution backend for analyzer shell commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum SandboxBackend {
    /// Run directly on the host without process isolation.
    #[default]
    None,
    /// macOS `/usr/bin/sandbox-exec` (`Seatbelt`) profile isolation.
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
    /// Disable Stage 2 intent context report.
    #[arg(long = "no-intent-context", action = ArgAction::SetFalse)]
    pub intent_context: bool,
}

impl Default for GatherPacksConfig {
    fn default() -> Self {
        Self {
            dep_delta: true,
            code_graph: true,
            intent_context: true,
        }
    }
}

/// Reads a folder that a lens is told about. The shell of a lens starts in the repository, so a
/// path relative to the person's folder would not be there.
fn absolute_path() -> impl TypedValueParser<Value = PathBuf> {
    PathBufValueParser::new().try_map(std::path::absolute)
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
    /// The verifier checks the candidates in groups of about N, each group in its own
    /// conversation, all at the same time. The candidates of one file stay in one group.
    /// With `0`, or when there are no more than N candidates, one conversation checks them all.
    #[arg(long = "verifier-group", value_name = "N", default_value = "8")]
    pub verifier_group: Option<usize>,
    /// After its checks the verifier looks at every kept finding together and says which ones a
    /// maintainer must see before the merge. Each other finding stays in the review as a note.
    #[arg(long = "verifier-cut", value_enum, default_value = "off")]
    pub verifier_cut: FinalCut,
    /// Comma-separated lenses that get a diff that does not fit whole in one prompt in parts,
    /// one conversation for each part (e.g. `bugs,regression`, or `all`). The parts of a lens run
    /// at the same time. Each other lens has one conversation for the whole change.
    #[arg(long = "lens-parts", value_name = "LIST", value_delimiter = ',')]
    pub lens_parts: Vec<String>,
    /// Comma-separated review lenses to enable (e.g. `logic,contracts,security`).
    #[arg(long = "lenses", value_name = "LIST", value_delimiter = ',')]
    pub lenses: Option<Vec<String>>,
    /// Comma-separated review lenses to disable (e.g. `simplicity,busywork`).
    #[arg(long = "disable-lenses", value_name = "LIST", value_delimiter = ',')]
    pub disable_lenses: Option<Vec<String>>,
    /// A lens written in a Markdown file: `<name>.md` runs as the lens `<name>`. With the name of
    /// a built-in lens, it runs in that lens's place (repeatable).
    #[arg(long = "lens-file", value_name = "FILE")]
    pub lens_files: Vec<PathBuf>,
    /// A folder of prompts. A file there with the path of a built-in prompt (`system.md`,
    /// `lenses/logic.md`, `verifier/skeptic.md`) is read in its place.
    #[arg(long = "prompts-dir", value_name = "DIR")]
    pub prompts_dir: Option<PathBuf>,
    /// Let an agent that speaks the Agent Client Protocol serve each seat whose model is NAME, for
    /// example `--agent claude="npx -y @agentclientprotocol/claude-agent-acp"`. The agent runs
    /// its own commands in your repository, outside `--sandbox`, and Triage approves everything
    /// that it asks to do, also a change to a file. Repeat for more agents.
    #[arg(long = "agent", value_name = "NAME=COMMAND")]
    pub agents: Vec<String>,
    /// The model of the verifier, when not the model of the lenses.
    #[arg(long = "verifier-model", value_name = "MODEL")]
    pub verifier_model: Option<String>,
    /// Give each lens, each verifier pass and the brief a seat in DIR: a command `triage`
    /// through which it reads the gathered context, files each finding or verdict as it works,
    /// and says when it is done. What a seat filed is kept when the conversation ends early.
    /// DIR must be a folder that the shell of the review can write. Implies --context-dir
    /// DIR/context.
    #[arg(long = "seat-dir", value_name = "DIR", value_parser = absolute_path())]
    pub seat_dir: Option<PathBuf>,
    /// A checkout of the base revision in DIR, ready to run (packages installed). Each lens and
    /// the verifier is told where it is, so a base-against-head check starts at once.
    #[arg(long = "base-checkout", value_name = "DIR", value_parser = absolute_path())]
    pub base_checkout: Option<PathBuf>,
    /// Take each lens's findings from the seats of an earlier review in DIR (its --seat-dir),
    /// with no lens conversation. Use it to try the verifier alone on the same candidates.
    #[arg(long = "lenses-from", value_name = "DIR")]
    pub lenses_from: Option<PathBuf>,
    /// Write the gathered context to files in DIR, and give each lens a map of them in place of
    /// their text. The lens reads what it needs with its shell, and the code graph has no size
    /// limit. DIR must be a folder that the lens shell can read.
    #[arg(long = "context-dir", value_name = "DIR", value_parser = absolute_path())]
    pub context_dir: Option<PathBuf>,
    /// Keep what each model call saw and answered in DIR: one folder for each lens and verifier
    /// pass, one OpenTelemetry file for each call.
    #[arg(long = "trace-dir", value_name = "DIR")]
    pub trace_dir: Option<PathBuf>,
    /// Optional Stage 2 gather-pack toggles (`dep-delta`, `code-graph`, `intent-context`).
    #[command(flatten)]
    pub gather_packs: GatherPacksConfig,
    /// Run analyzer commands directly on the host by default, or select a sandbox.
    #[arg(long, value_enum, default_value_t = SandboxBackend::default())]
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
    /// Maximum shell tool turns per analyzer run (default and `0`: no limit; default with `--wrap-up-turn`: 50).
    #[arg(long = "max-turns", value_name = "N")]
    pub max_turns: Option<u32>,
    /// Completed-turn milestone for the soft check-in prompt (`0` = disabled; default: half of `--max-turns` when that is set).
    #[arg(long = "steer-turn", value_name = "N")]
    pub steer_turn: Option<u32>,
    /// Completed-turn milestone for the wrap-up warning prompt (`0` = disabled; default: five turns before `--max-turns` when that is set).
    #[arg(long = "wrap-up-turn", value_name = "N")]
    pub wrap_up_turn: Option<u32>,
    /// Maximum shell tool turns for the skeptic verifier (`0` = no limit; default: the `--max-turns` limit, when that is set).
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
    /// Exit 0 even if one or more analyzer lenses fail during the review.
    #[arg(long = "allow-partial")]
    pub allow_partial: bool,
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
            verifier_group: Some(8),
            verifier_cut: FinalCut::Off,
            lens_parts: Vec::new(),
            lenses: None,
            disable_lenses: None,
            lens_files: Vec::new(),
            prompts_dir: None,
            trace_dir: None,
            context_dir: None,
            seat_dir: None,
            lenses_from: None,
            base_checkout: None,
            agents: Vec::new(),
            verifier_model: None,
            gather_packs: GatherPacksConfig::default(),
            sandbox: SandboxBackend::default(),
            container_image: DEFAULT_CONTAINER_IMAGE.to_owned(),
            review_round: 1,
            max_review_rounds: Some(2),
            max_turns: None,
            steer_turn: None,
            wrap_up_turn: None,
            verifier_max_turns: None,
            output_format: OutputFormat::Markdown,
            allow_partial: false,
        }
    }
}

/// Parsed top-level CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    /// Display usage instructions.
    Help(String),
    /// Run one command of a lens seat (see `--seat-dir`).
    Seat(PathBuf, Vec<String>),
    /// Execute a local pull-request review.
    Review(Box<ReviewConfig>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnOverride {
    Unset,
    Disabled,
    Value(usize),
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
    /// Run one command of a lens seat; a lens calls this through the `triage` command of its seat
    #[command(disable_help_flag = true)]
    Seat {
        /// The folder of the seat
        folder: PathBuf,
        /// The command and its arguments
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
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
        Ok(Cli {
            command: Some(CliSubcommand::Seat { folder, command }),
        }) => Ok(CliCommand::Seat(folder, command)),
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

fn parse_review_round(raw: &str) -> Result<u32, String> {
    let parsed = raw
        .parse::<u32>()
        .map_err(|_| format!("invalid --review-round '{raw}'; expected integer >= 1"))?;
    if parsed == 0 {
        return Err("invalid --review-round '0'; expected integer >= 1".to_owned());
    }
    Ok(parsed)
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

pub(crate) fn resolve_reasoning_strategy(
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

pub(crate) fn resolve_analyzer_specs(
    config: &ReviewConfig,
    env_lenses: Option<&str>,
    env_disable_lenses: Option<&str>,
) -> Result<Vec<AnalyzerSpec>, CliError> {
    let mut include = resolve_lens_list(config.lenses.as_deref(), env_lenses);
    let exclude =
        resolve_lens_list(config.disable_lenses.as_deref(), env_disable_lenses).unwrap_or_default();
    let mut specs = default_analyzer_specs()?;
    if include.is_some() {
        specs.extend(plugin_review_pack::optional_analyzer_specs()?);
    }
    for file in &config.lens_files {
        let lens = lens_from_file(file)?;
        // A lens that a person names by file is on, also next to `--lenses`.
        if let Some(names) = include.as_mut() {
            names.push(lens.plugin_id.to_owned());
        }
        match specs
            .iter_mut()
            .find(|spec| spec.plugin_id == lens.plugin_id)
        {
            Some(built_in) => *built_in = lens,
            None => specs.push(lens),
        }
    }
    let mut specs =
        filter_analyzer_specs(specs, include.as_deref(), &exclude).map_err(CliError::Config)?;
    plugin_review_pack::lenses_in_parts(&mut specs, &config.lens_parts)
        .map_err(|why| CliError::Config(format!("--lens-parts: {why}")))?;
    Ok(specs)
}

fn lens_from_file(file: &std::path::Path) -> Result<AnalyzerSpec, CliError> {
    let failed = |why: String| CliError::Config(format!("--lens-file '{}': {why}", file.display()));
    let name = file
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default();
    let text = std::fs::read_to_string(file).map_err(|err| failed(err.to_string()))?;
    plugin_review_pack::lens_from_text(name, &text).map_err(failed)
}

pub(crate) fn parse_turn_override(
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn sandbox_defaults_to_direct_execution() -> Result<(), CliError> {
        let default = parse_args(["review"])?;
        assert_eq!(default, parse_args(["review", "--sandbox", "none"])?);
        assert!(matches!(default, CliCommand::Review(cfg) if cfg.sandbox == SandboxBackend::None));
        Ok(())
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
        assert!(matches!(
            parse_args(["review", "--allow-partial"])?,
            CliCommand::Review(cfg) if cfg.allow_partial
        ));
        Ok(())
    }

    #[test]
    fn a_lens_file_adds_a_lens_or_takes_the_place_of_a_built_in_one()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("triage-lens-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let (own, logic) = (dir.join("ours.md"), dir.join("logic.md"));
        std::fs::write(
            &own,
            "### Ours: One Rule\nCheck the one rule of this team.\n",
        )?;
        std::fs::write(&logic, "### Logic, Our Way\nRead each changed line.\n")?;
        let config = ReviewConfig {
            lenses: Some(vec!["logic".to_owned()]),
            lens_files: vec![own, logic],
            ..ReviewConfig::default()
        };
        let lenses = resolve_analyzer_specs(&config, None, None)?;
        std::fs::remove_dir_all(&dir)?;
        let seen: Vec<_> = lenses
            .iter()
            .map(|lens| (lens.plugin_id, lens.name, lens.instructions))
            .collect();
        assert_eq!(
            seen,
            vec![
                (
                    plugin_review_pack::PLUGIN_ID_LOGIC,
                    "Logic, Our Way",
                    "### Logic, Our Way\nRead each changed line."
                ),
                (
                    "triage.review.ours",
                    "Ours: One Rule",
                    "### Ours: One Rule\nCheck the one rule of this team."
                ),
            ]
        );
        Ok(())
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
