//! L3 composition root and CLI library for running modular Triage pull-request reviews.
//!
//! Wires L2 plugin packs (`plugin-git`, `plugin-docs`, `plugin-dep-delta`,
//! `plugin-code-graph`, `plugin-review-pack`, `plugin-github`,
//! `plugin-isolation-seatbelt`, `plugin-isolation-apple-container`) into
//! [`triage_proto::engine::TriageEngine`] with synchronous OpenAI-compatible
//! inference and isolated command execution.
#![expect(
    clippy::print_stderr,
    clippy::print_stdout,
    reason = "the CLI reports through stdout and stderr"
)]

mod cli;
mod docs;
mod report;
pub mod runner;

mod improve;
pub use improve::ImproveConfig;

pub use cli::{
    CliCommand, GatherPacksConfig, OutputFormat, ReviewConfig, SandboxBackend, parse_args,
};
pub use plugin_isolation_apple_container::{AppleContainerIsolation, DEFAULT_CONTAINER_IMAGE};
pub use plugin_isolation_seatbelt::{
    DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_SHELL_TIMEOUT, MacOsSeatbeltIsolation,
};
pub use plugin_review_pack::ReasoningStrategy;
pub use runner::{
    CliError, CliReviewOutput, CountingLlmClient, InferenceMetrics, run_from_env, run_review,
    run_review_with_clients,
};
