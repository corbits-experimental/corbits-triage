//! Pure-std L2 GitHub plugin crate for [`triage_git::CodePrDomain`].

pub mod planner;
pub mod ratchet;
pub mod router;

use triage_git::CodePrDomain;
use triage_proto::PluginPack;
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;

pub use planner::GitHubActionPlanner;
pub use ratchet::AnchorAndVerdictRatchetHook;
pub use router::{GitHubEventRouter, format_pr_subject, parse_pr_subject};

/// Multi-capability GitHub L2 plugin bundle registering [`AnchorAndVerdictRatchetHook`]
/// and [`GitHubActionPlanner`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GitHubPluginPack {
    planner: GitHubActionPlanner,
}

impl GitHubPluginPack {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_planner(mut self, planner: GitHubActionPlanner) -> Self {
        self.planner = planner;
        self
    }

    #[must_use]
    pub fn with_all_findings(mut self) -> Self {
        self.planner = self.planner.with_all_findings();
        self
    }

    #[must_use]
    pub fn with_check_name(mut self, name: impl Into<String>) -> Self {
        self.planner = self.planner.with_check_name(name);
        self
    }

    #[must_use]
    pub fn router() -> GitHubEventRouter {
        GitHubEventRouter::new()
    }
}

impl PluginPack<CodePrDomain> for GitHubPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        engine
            .brief_hooks
            .add_post(AnchorAndVerdictRatchetHook::new());
        engine.set_action_planner(self.planner);
        Ok(())
    }
}
