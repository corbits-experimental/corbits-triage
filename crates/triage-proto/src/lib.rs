//! L0 protocol crate for the typed 6-stage Triage architecture.
//!
//! Defines validated keys, typed artifact storage, policy evaluation,
//! stage traits, composable hooks, and [`engine::TriageEngine`].

pub mod artifact;
pub mod builtin;
pub mod domain;
pub mod engine;
pub mod hooks;
pub mod isolation;
pub mod keys;
pub mod stages;

pub use artifact::ContextSection;
pub use engine::{
    AnalyzeTask, AnalyzeTaskOutcome, AnalyzeTaskOutput, GatherTask, GatherTaskOutput, PluginPack,
    ReviewSession, ReviewStep,
};
pub use isolation::{
    Access, AccessDecision, AllowAllAccess, Isolation, IsolationPolicy, NetworkPolicy,
};
