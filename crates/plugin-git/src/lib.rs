//! Pure-std L2 git gather and mechanical regression analyzer plugins for Triage.

pub mod facts;
pub mod flowchart;
pub mod gather;
pub mod regressions;

use triage_git::CodePrDomain;
use triage_proto::PluginPack;
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;

pub use facts::build_facts;
pub use flowchart::build_mermaid_flowchart;
pub use gather::{GitContextGatherPlugin, GitGatherConfig, extract_changed_files};
pub use regressions::{MechanicalRegressionsAnalyzer, detect_regressions};

/// Canonical plugin identifier shared by the `triage.git` L2 plugins.
pub const PLUGIN_ID: &str = "triage.git";
/// Semantic version reported by the `triage.git` L2 plugins.
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Rule identifier emitted when a public export is removed without replacement.
pub const RULE_REMOVED_EXPORT: &str = "triage.git/removed-export";
/// Rule identifier emitted when a security or error-handling guardrail is removed.
pub const RULE_REMOVED_GUARDRAIL: &str = "triage.git/removed-guardrail";
/// Rule identifier emitted when a test file is deleted or loses many lines.
pub const RULE_LARGE_TEST_DELETION: &str = "triage.git/large-test-deletion";
/// Rule identifier emitted when an HTTP route or handler is removed without replacement.
pub const RULE_REMOVED_ROUTE: &str = "triage.git/removed-route";

/// Shared top-level module/area classifier used by facts and flowchart builders.
pub(crate) fn path_area(path: &str, root_label: &str) -> String {
    let mut parts = path.split('/').filter(|p| !p.is_empty());
    let (Some(first), Some(second)) = (parts.next(), parts.next()) else {
        return root_label.to_owned();
    };
    if matches!(first, "packages" | "apps" | "crates") {
        format!("{first}/{second}")
    } else {
        first.to_owned()
    }
}

/// Plugin pack registering [`GitContextGatherPlugin`] and [`MechanicalRegressionsAnalyzer`].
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
        engine.add_analyzer(MechanicalRegressionsAnalyzer::new()?);
        Ok(())
    }
}
