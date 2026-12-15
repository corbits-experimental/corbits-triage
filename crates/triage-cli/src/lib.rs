//! L3 composition root and CLI library for running modular Triage pull-request reviews.
//!
//! Wires L2 plugin packs (`plugin-git`, `plugin-docs`, `plugin-dep-delta`,
//! `plugin-code-graph`, `plugin-review-pack`, `plugin-github`) into
//! [`triage_proto::engine::TriageEngine`] with either live OpenAI-compatible
//! inference plus [`MacOsSeatbeltIsolation`] / [`AppleContainerIsolation`] or
//! offline deterministic `--mock` smoke mode.

pub mod container;
mod mock;
pub mod runner;
pub mod seatbelt;

pub use container::{AppleContainerIsolation, DEFAULT_CONTAINER_IMAGE};
pub use plugin_review_pack::ReasoningStrategy;
pub use runner::{
    CliCommand, CliError, CliReviewOutput, CountingLlmClient, GatherPacksConfig, InferenceMetrics,
    OutputFormat, ReviewConfig, SandboxBackend, parse_args, run_from_env, run_review,
};
pub use seatbelt::{DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_SHELL_TIMEOUT, MacOsSeatbeltIsolation};
