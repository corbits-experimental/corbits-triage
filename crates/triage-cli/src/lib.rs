//! L3 composition root and CLI library for running modular Triage pull-request reviews.
//!
//! Wires L2 plugin packs (`plugin-git`, `plugin-docs`, `plugin-dep-delta`,
//! `plugin-code-graph`, `plugin-review-pack`, `plugin-github`) into
//! [`triage_proto::engine::TriageEngine`] with either live OpenAI-compatible
//! inference plus [`MacOsSeatbeltIsolation`] or offline deterministic `--mock`
//! smoke mode.

mod mock;
pub mod runner;
pub mod seatbelt;

pub use plugin_review_pack::ReasoningStrategy;
pub use runner::{
    CliCommand, CliError, CliReviewOutput, CountingLlmClient, GatherPacksConfig, InferenceMetrics,
    OutputFormat, ReviewConfig, parse_args, run_from_env, run_review,
};
pub use seatbelt::{DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_SHELL_TIMEOUT, MacOsSeatbeltIsolation};
