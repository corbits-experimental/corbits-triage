//! L2 agentic code-review plugin pack for [`triage_git::CodePrDomain`].
//!
//! The words that a model reads are files in `prompts/`; see [`prompts`].

/// The text of a prompt file in `prompts/`, without the newline that ends the file.
macro_rules! prompt {
    ($path:literal) => {
        $crate::prompts::text($path, include_str!(concat!("../prompts/", $path)))
    };
}

pub mod analyzer;
pub mod brief;
pub mod context;
pub mod prompts;
pub mod response;
pub mod seat;
pub mod sections;
pub mod specs;
pub mod verifier;

use std::sync::Arc;
use std::thread;

use triage_git::CodePrDomain;
use triage_llm::agent::{AgentLoopConfig, default_turn_milestones};
use triage_llm::client::{LlmClient, ReasoningEffort};
use triage_proto::PluginPack;
use triage_proto::builtin::verifier::SkepticVerifierPostHook;
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::isolation::{Isolation, NetworkPolicy};

pub use analyzer::ShellAgentAnalyzer;
pub use brief::LlmBriefSynthesizer;
pub use response::{
    StructuredAnalyzerResponse, StructuredFinding, StructuredRuledOut, decode_analyzer_response,
    encode_analyzer_response,
};
pub use sections::{
    build_full_system_prompt, build_lean_system_prompt, render_full_sections, render_lean_sections,
};
pub use specs::{
    AnalyzerSpec, PLUGIN_ID_ARCHITECTURE, PLUGIN_ID_BUSYWORK, PLUGIN_ID_CONTRACTS,
    PLUGIN_ID_INTENT, PLUGIN_ID_LOGIC, PLUGIN_ID_SECURITY, PLUGIN_ID_SIMPLICITY,
    PLUGIN_ID_STAKEHOLDERS, default_analyzer_specs, default_signal_kind_for_plugin,
    filter_analyzer_specs, has_security_sensitive_paths, is_security_sensitive_path,
    lens_from_text, lenses_in_parts, optional_analyzer_specs,
};
pub use verifier::{LlmSkepticVerifierBackend, VERIFIER_EXCERPT_RADIUS, VerifierPlan};

/// Does `work` on all `items` at the same time, each on its own thread. `None` stands for work
/// that panicked. One item needs no thread, and WebAssembly has none.
pub(crate) fn at_the_same_time<T: Sync, R: Send>(
    items: &[T],
    work: impl Fn(&T) -> R + Sync,
) -> Vec<Option<R>> {
    if items.len() < 2 || cfg!(target_arch = "wasm32") {
        return items.iter().map(|item| Some(work(item))).collect();
    }
    thread::scope(|scope| {
        // Start all the work before the first join, so that it runs together.
        let mut runs = Vec::with_capacity(items.len());
        for item in items {
            runs.push(scope.spawn(|| work(item)));
        }
        runs.into_iter().map(|run| run.join().ok()).collect()
    })
}

/// Semantic version reported by all analyzers in this review pack.
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default shared role-neutral base system prompt placed at the start of every KV-cache prefix.
#[must_use]
pub fn system_base_prompt() -> &'static str {
    prompt!("system.md")
}

/// Strategy controlling per-role [`ReasoningEffort`] across analyzers, verifier, and brief.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReasoningStrategy {
    /// Inherit explicit `AgentLoopConfig` reasoning settings verbatim.
    #[default]
    Explicit,
    /// Per-role adaptive defaults (`medium` standard lenses, `high`/`medium` security,
    /// `high`/`medium` verifier, `medium` brief).
    Adaptive,
    /// Uniform effort level applied across every stage.
    Uniform(ReasoningEffort),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum VerifierMaxTurns {
    #[default]
    Inherit,
    Bounded(usize),
    Unlimited,
}

/// Multi-capability L2 code-review bundle implementing [`PluginPack`] for [`CodePrDomain`].
#[derive(Debug, Clone)]
pub struct ReviewPluginPack {
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    agent_config: AgentLoopConfig,
    verifier_model: Option<String>,
    verifier_max_turns: VerifierMaxTurns,
    brief_model: Option<String>,
    system_base: String,
    enable_verifier: bool,
    enable_verifier_shell: bool,
    verifier_plan: VerifierPlan,
    specs: Option<Vec<AnalyzerSpec>>,
    reasoning: ReasoningStrategy,
    allow_network: bool,
}

impl ReviewPluginPack {
    /// Creates a [`ReviewPluginPack`] wired to `client`, `isolation`, and `model`.
    #[must_use]
    pub fn new(
        client: Arc<dyn LlmClient>,
        isolation: Arc<dyn Isolation>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            client,
            isolation,
            agent_config: AgentLoopConfig::new(model),
            verifier_model: None,
            verifier_max_turns: VerifierMaxTurns::Inherit,
            brief_model: None,
            system_base: system_base_prompt().to_owned(),
            enable_verifier: true,
            enable_verifier_shell: true,
            verifier_plan: VerifierPlan::default(),
            specs: None,
            reasoning: ReasoningStrategy::Explicit,
            allow_network: false,
        }
    }

    #[must_use]
    pub fn with_agent_config(mut self, config: AgentLoopConfig) -> Self {
        self.agent_config = config;
        self
    }

    #[must_use]
    pub fn with_verifier_model(mut self, model: impl Into<String>) -> Self {
        self.verifier_model = Some(model.into());
        self
    }

    #[must_use]
    pub const fn with_verifier_max_turns(mut self, max_turns: Option<usize>) -> Self {
        self.verifier_max_turns = match max_turns {
            Some(limit) => VerifierMaxTurns::Bounded(limit),
            None => VerifierMaxTurns::Unlimited,
        };
        self
    }

    #[must_use]
    pub fn with_brief_model(mut self, model: impl Into<String>) -> Self {
        self.brief_model = Some(model.into());
        self
    }

    #[must_use]
    pub fn with_system_base(mut self, system_base: impl Into<String>) -> Self {
        self.system_base = system_base.into();
        self
    }

    #[must_use]
    pub fn with_specs(mut self, specs: Vec<AnalyzerSpec>) -> Self {
        self.specs = Some(specs);
        self
    }

    #[must_use]
    pub const fn without_verifier(mut self) -> Self {
        self.enable_verifier = false;
        self
    }

    /// How the verifier goes through its candidates: in groups, and with a final cut or not.
    #[must_use]
    pub const fn with_verifier_plan(mut self, plan: VerifierPlan) -> Self {
        self.verifier_plan = plan;
        self
    }

    #[must_use]
    pub const fn without_verifier_shell(mut self) -> Self {
        self.enable_verifier_shell = false;
        self
    }

    /// Sets the [`ReasoningStrategy`] applied across analyzers, verifier, and brief synthesizer.
    #[must_use]
    pub const fn with_reasoning_strategy(mut self, strategy: ReasoningStrategy) -> Self {
        self.reasoning = strategy;
        self
    }

    /// Allows registering an [`Isolation`] backend whose [`NetworkPolicy`] permits egress.
    ///
    /// Defaults to `false`, failing closed unless [`NetworkPolicy::Denied`] is reported.
    #[must_use]
    pub const fn with_allow_network(mut self, allow_network: bool) -> Self {
        self.allow_network = allow_network;
        self
    }

    #[must_use]
    pub const fn verifier_enabled(&self) -> bool {
        self.enable_verifier
    }
}

impl ReasoningStrategy {
    const fn resolve(
        self,
        adaptive: (ReasoningEffort, Option<ReasoningEffort>),
        explicit: (Option<ReasoningEffort>, Option<ReasoningEffort>),
    ) -> (Option<ReasoningEffort>, Option<ReasoningEffort>) {
        match self {
            Self::Explicit => explicit,
            Self::Adaptive => (Some(adaptive.0), adaptive.1),
            Self::Uniform(level) => (Some(level), None),
        }
    }
}

impl PluginPack<CodePrDomain> for ReviewPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        let policy = self.isolation.policy();
        if !self.allow_network && policy.network != NetworkPolicy::Denied {
            return Err(StageError::InvalidPipelineConfiguration {
                reason: format!(
                    "ReviewPluginPack requires NetworkPolicy::Denied unless with_allow_network(true) is set (got {:?})",
                    policy.network
                ),
            });
        }
        let specs = match self.specs {
            Some(custom) => custom,
            None => default_analyzer_specs()?,
        };
        let explicit = (
            self.agent_config.reasoning_effort,
            self.agent_config.routine_reasoning_effort,
        );
        for spec in specs {
            let mut config = self.agent_config.clone();
            let (primary, routine) = self
                .reasoning
                .resolve(spec.adaptive_reasoning_effort(), explicit);
            config.reasoning_effort = primary;
            config.routine_reasoning_effort = routine;
            let analyzer = ShellAgentAnalyzer::new(
                spec,
                Arc::clone(&self.client),
                Arc::clone(&self.isolation),
                config,
            )?
            .with_system_base(self.system_base.clone());
            engine.add_analyzer(analyzer);
        }

        if self.enable_verifier {
            let (effort, routine) = self.reasoning.resolve(
                (ReasoningEffort::High, Some(ReasoningEffort::Medium)),
                explicit,
            );
            let mut vcfg = self.agent_config.clone();
            if let Some(model) = self.verifier_model {
                vcfg.model = model;
            }
            match self.verifier_max_turns {
                VerifierMaxTurns::Inherit => {}
                VerifierMaxTurns::Bounded(limit) => {
                    apply_derived_max_turns(&mut vcfg, Some(limit));
                }
                VerifierMaxTurns::Unlimited => {
                    apply_derived_max_turns(&mut vcfg, None);
                }
            }
            vcfg.reasoning_effort = effort;
            vcfg.routine_reasoning_effort = routine;
            let mut backend =
                LlmSkepticVerifierBackend::from_agent_config(Arc::clone(&self.client), vcfg)
                    .with_system_base(self.system_base.clone())
                    .with_plan(self.verifier_plan);
            if self.enable_verifier_shell {
                backend = backend.with_isolation(Arc::clone(&self.isolation));
            }
            let grades = backend.grade_hook();
            engine
                .analyze_hooks
                .add_post(SkepticVerifierPostHook::new(backend));
            engine.analyze_hooks.add_post(grades);
        }

        let (brief_effort, _) = self
            .reasoning
            .resolve((ReasoningEffort::Medium, None), explicit);
        let brief_model = self
            .brief_model
            .unwrap_or_else(|| self.agent_config.model.clone());
        let mut brief_config = self.agent_config;
        brief_config.model.clone_from(&brief_model);
        brief_config.reasoning_effort = brief_effort;
        engine.set_brief_synthesizer(
            LlmBriefSynthesizer::new(self.client, brief_model)
                .with_reasoning_effort(brief_effort)
                .with_shell(self.isolation, brief_config),
        );
        Ok(())
    }
}

/// Rescales `config` to `new_max_turns` while never silently re-enabling milestones
/// that were off (`None`) on a previously bounded budget.
fn apply_derived_max_turns(config: &mut AgentLoopConfig, new_max_turns: Option<usize>) {
    if config.max_turns == new_max_turns {
        return;
    }
    let had_bound = config.max_turns.is_some();
    let keep_steer = !had_bound || config.soft_steer_turn.is_some();
    let keep_wrap = !had_bound || config.wrap_up_turn.is_some();
    config.max_turns = new_max_turns;
    if let Some(limit) = new_max_turns {
        let (default_steer, default_wrap) = default_turn_milestones(limit);
        config.soft_steer_turn = if keep_steer { default_steer } else { None };
        config.wrap_up_turn = if keep_wrap { default_wrap } else { None };
    } else {
        config.soft_steer_turn = None;
        config.wrap_up_turn = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_derived_max_turns_preserves_disabled_milestones_and_scales_enabled_ones() {
        let mut standard = AgentLoopConfig::new("m").with_turn_budget(Some(50), None, None);
        apply_derived_max_turns(&mut standard, Some(25));
        assert_eq!(
            (
                standard.max_turns,
                standard.soft_steer_turn,
                standard.wrap_up_turn
            ),
            (Some(25), Some(12), Some(20))
        );

        let mut steer_off = AgentLoopConfig::new("m")
            .with_turn_budget(Some(50), None, None)
            .with_soft_steer_turn(None);
        apply_derived_max_turns(&mut steer_off, Some(25));
        assert_eq!(
            (
                steer_off.max_turns,
                steer_off.soft_steer_turn,
                steer_off.wrap_up_turn
            ),
            (Some(25), None, Some(20))
        );

        let mut both_off = AgentLoopConfig::new("m")
            .with_turn_budget(Some(50), None, None)
            .with_soft_steer_turn(None)
            .with_wrap_up_turn(None);
        apply_derived_max_turns(&mut both_off, Some(20));
        assert_eq!(
            (
                both_off.max_turns,
                both_off.soft_steer_turn,
                both_off.wrap_up_turn
            ),
            (Some(20), None, None)
        );

        let mut small_steer_off = AgentLoopConfig::new("m")
            .with_turn_budget(Some(8), None, None)
            .with_soft_steer_turn(None);
        apply_derived_max_turns(&mut small_steer_off, Some(25));
        assert_eq!(
            (
                small_steer_off.max_turns,
                small_steer_off.soft_steer_turn,
                small_steer_off.wrap_up_turn
            ),
            (Some(25), None, Some(20))
        );

        let mut from_default = AgentLoopConfig::new("m");
        apply_derived_max_turns(&mut from_default, Some(25));
        assert_eq!(
            (
                from_default.max_turns,
                from_default.soft_steer_turn,
                from_default.wrap_up_turn
            ),
            (Some(25), Some(12), Some(20))
        );

        apply_derived_max_turns(&mut standard, None);
        assert_eq!(
            (
                standard.max_turns,
                standard.soft_steer_turn,
                standard.wrap_up_turn
            ),
            (None, None, None)
        );
    }
}
