//! L0 protocol crate for the typed 6-stage Triage architecture.
//!
//! Defines validated keys, typed artifact storage, policy evaluation,
//! stage traits, composable hooks, and [`registry::PluginRegistry`].

pub mod artifact;
pub mod builtin;
pub mod domain;
pub mod hooks;
pub mod isolation;
pub mod keys;
pub mod registry;
pub mod stages;

pub use artifact::ContextSection;
pub use isolation::{
    Access, AccessDecision, AllowAllAccess, Isolation, IsolationPolicy, NetworkPolicy,
};
pub use registry::PluginPack;
