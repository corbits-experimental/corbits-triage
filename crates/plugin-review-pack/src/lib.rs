//! L2 agentic code-review plugin pack for [`triage_git::CodePrDomain`].

#[cfg(feature = "native")]
pub mod analyzer;
#[cfg(feature = "native")]
pub mod brief;
pub mod sections;
pub mod specs;
#[cfg(feature = "native")]
pub mod verifier;

pub use sections::{
    build_full_system_prompt, build_lean_system_prompt, render_full_sections, render_lean_sections,
};
pub use specs::{
    AnalyzerSpec, DEFAULT_LENSES, PLUGIN_ID_ARCHITECTURE, PLUGIN_ID_BUSYWORK, PLUGIN_ID_CONTRACTS,
    PLUGIN_ID_INTENT, PLUGIN_ID_LOGIC, PLUGIN_ID_SECURITY, PLUGIN_ID_SIMPLICITY,
    available_analyzer_specs, default_analyzer_specs, default_signal_kind_for_plugin,
    filter_analyzer_specs, has_security_sensitive_paths, is_security_sensitive_path,
};

#[cfg(feature = "native")]
mod pack;
#[cfg(feature = "native")]
pub use pack::*;
