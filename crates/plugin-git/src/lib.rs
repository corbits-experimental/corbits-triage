//! L2 git gather plugin for Triage.

pub mod analyzer;
pub mod blast;
mod decision;
pub mod flowchart;
pub mod gather;
mod git_read;
pub mod history;
pub mod regression;
pub mod risk;
pub mod routing;
pub mod size;

use triage_git::CodePrDomain;
use triage_proto::PluginPack;
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;

pub use analyzer::RemovalAnalyzer;
pub use flowchart::build_mermaid_flowchart;
pub use gather::{GitContextGatherPlugin, GitGatherConfig, extract_changed_files};

/// Canonical plugin identifier for the `triage.git` L2 plugin.
pub const PLUGIN_ID: &str = "triage.git";
/// Semantic version reported by the `triage.git` L2 plugin.
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Plugin pack registering [`GitContextGatherPlugin`] and [`RemovalAnalyzer`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GitPluginPack {
    config: GitGatherConfig,
}

impl GitPluginPack {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config: GitGatherConfig::new(),
        }
    }

    #[must_use]
    pub const fn with_config(mut self, config: GitGatherConfig) -> Self {
        self.config = config;
        self
    }

    #[must_use]
    pub const fn config(&self) -> GitGatherConfig {
        self.config
    }
}

impl PluginPack<CodePrDomain> for GitPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        engine.add_gather_plugin(GitContextGatherPlugin::new()?.with_config(self.config));
        engine.add_analyzer(RemovalAnalyzer::new()?);
        Ok(())
    }
}
