//! Composable pre/post stage hooks, short-circuit controls, and stage error types.

use std::fmt;
use std::sync::Arc;

use crate::artifact::{Audience, ContextScope, StoreError};
use crate::domain::PolicyError;
use crate::keys::{ArtifactKey, KeyError, PluginId, RuleId};

/// Error returned by a stage pre-hook or post-hook.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, serde::Serialize, serde::Deserialize)]
#[error("hook '{hook_name}' failed: {message}")]
pub struct HookError {
    pub hook_name: String,
    pub message: String,
}

impl HookError {
    #[must_use]
    pub fn new(hook_name: &'static str, message: impl Into<String>) -> Self {
        Self {
            hook_name: hook_name.into(),
            message: message.into(),
        }
    }
}

/// Top-level error returned by pipeline configuration, routing, stages, and hooks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, serde::Serialize, serde::Deserialize)]
pub enum StageError {
    #[error("key error: {0}")]
    Key(#[from] KeyError),
    #[error("artifact store error: {0}")]
    Store(#[from] StoreError),
    #[error("{0}")]
    Hook(#[from] HookError),
    #[error("policy error: {0}")]
    Policy(#[from] PolicyError),
    #[error("duplicate Gather plugin id '{0}'")]
    DuplicateGatherPlugin(PluginId),
    #[error("duplicate Analyzer plugin id '{0}'")]
    DuplicateAnalyzerPlugin(PluginId),
    #[error("Gather plugin '{plugin}' declares duplicate artifact key '{artifact}'")]
    DuplicateDeclaredArtifact {
        plugin: PluginId,
        artifact: ArtifactKey,
    },
    #[error("Gather plugin '{plugin}' declared artifact '{artifact}' outside its namespace")]
    DeclaredArtifactNamespaceViolation {
        plugin: PluginId,
        artifact: ArtifactKey,
    },
    #[error("Gather plugin '{plugin}' produced keys {produced:?}, expected {declared:?}")]
    GatherContractMismatch {
        plugin: PluginId,
        declared: Vec<ArtifactKey>,
        produced: Vec<ArtifactKey>,
    },
    #[error("analyzer '{expected}' returned mismatched plugin_id '{actual}'")]
    AnalyzerPluginIdMismatch {
        expected: PluginId,
        actual: PluginId,
    },
    #[error("analyzer '{analyzer}' emitted rule '{rule_id}' outside its namespace")]
    AnalyzerRuleNamespaceViolation { analyzer: PluginId, rule_id: RuleId },
    #[error("analyzer '{analyzer}' requires undeclared artifact '{artifact}'")]
    MissingRequiredArtifact {
        analyzer: PluginId,
        artifact: ArtifactKey,
    },
    #[error(
        "analyzer '{analyzer}' with scope {scope:?} cannot require {audience:?} artifact '{artifact}'"
    )]
    RequiredArtifactScopeViolation {
        analyzer: PluginId,
        artifact: ArtifactKey,
        audience: Audience,
        scope: ContextScope,
    },
    #[error("invalid pipeline configuration: {reason}")]
    InvalidPipelineConfiguration { reason: String },
    #[error("stage '{stage}' failed: {message}")]
    Execution { stage: String, message: String },
    #[error("fatal stage '{stage}' error: {message}")]
    Fatal { stage: String, message: String },
}

impl StageError {
    #[must_use]
    pub fn execution(stage: &'static str, message: impl Into<String>) -> Self {
        Self::Execution {
            stage: stage.into(),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn fatal(stage: &'static str, message: impl Into<String>) -> Self {
        Self::Fatal {
            stage: stage.into(),
            message: message.into(),
        }
    }
}

/// Control decision returned by a pre-hook.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PreHookControl<Out> {
    Continue,
    ShortCircuit(Out),
    ShortCircuitSkipPost(Out),
}

/// Non-generic hook metadata supertrait so `self.name()` never suffers from `E0283`.
pub trait HookMeta: Send + Sync {
    fn name(&self) -> &'static str;
}

/// Pre-execution hook over an immutable stage context.
pub trait PreHook<In, Out, Ctx>: HookMeta + Send + Sync {
    /// Runs before the stage body, optionally mutating `input` or short-circuiting execution.
    ///
    /// # Errors
    ///
    /// Returns [`HookError`] if the hook fails and should abort the stage.
    fn before(&self, input: &mut In, ctx: &Ctx) -> Result<PreHookControl<Out>, HookError>;
}

/// Post-execution hook over an immutable stage context.
pub trait PostHook<In, Out, Ctx>: HookMeta + Send + Sync {
    /// Runs after the stage body, transforming or validating `output`.
    ///
    /// # Errors
    ///
    /// Returns [`HookError`] if the hook fails and should abort the stage.
    fn after(&self, input: &In, output: Out, ctx: &Ctx) -> Result<Out, HookError>;
}

/// Ordered registry of immutable-context pre-hooks and post-hooks for one stage.
#[derive(Clone)]
pub struct StageHooks<In, Out, Ctx> {
    pre: Vec<Arc<dyn PreHook<In, Out, Ctx>>>,
    post: Vec<Arc<dyn PostHook<In, Out, Ctx>>>,
}

impl<In, Out, Ctx> fmt::Debug for StageHooks<In, Out, Ctx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pre: Vec<&'static str> = self.pre.iter().map(|h| h.name()).collect();
        let post: Vec<&'static str> = self.post.iter().map(|h| h.name()).collect();
        f.debug_struct("StageHooks")
            .field("pre", &pre)
            .field("post", &post)
            .finish()
    }
}

impl<In, Out, Ctx> Default for StageHooks<In, Out, Ctx> {
    fn default() -> Self {
        Self::new()
    }
}

impl<In, Out, Ctx> StageHooks<In, Out, Ctx> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pre: Vec::new(),
            post: Vec::new(),
        }
    }

    pub fn add_pre(&mut self, hook: impl PreHook<In, Out, Ctx> + 'static) {
        self.pre.push(Arc::new(hook));
    }

    pub fn add_post(&mut self, hook: impl PostHook<In, Out, Ctx> + 'static) {
        self.post.push(Arc::new(hook));
    }

    /// Runs pre-hooks, optionally `execute`, and post-hooks according to short-circuit controls.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by pre-hooks, `execute`, or post-hooks.
    pub fn run(
        &self,
        mut input: In,
        ctx: &Ctx,
        execute: impl FnOnce(&In, &Ctx) -> Result<Out, StageError>,
    ) -> Result<Out, StageError> {
        let output = match self.run_pre(&mut input, ctx)? {
            PreHookControl::ShortCircuitSkipPost(out) => return Ok(out),
            PreHookControl::ShortCircuit(out) => out,
            PreHookControl::Continue => execute(&input, ctx)?,
        };
        self.run_post(&input, output, ctx)
    }

    /// # Errors
    /// Returns the first hook failure.
    pub fn run_pre(&self, input: &mut In, ctx: &Ctx) -> Result<PreHookControl<Out>, StageError> {
        for hook in &self.pre {
            match hook.before(input, ctx)? {
                PreHookControl::Continue => {}
                control @ (PreHookControl::ShortCircuit(_)
                | PreHookControl::ShortCircuitSkipPost(_)) => return Ok(control),
            }
        }
        Ok(PreHookControl::Continue)
    }

    /// # Errors
    /// Returns the first hook failure.
    pub fn run_post(&self, input: &In, mut output: Out, ctx: &Ctx) -> Result<Out, StageError> {
        for hook in &self.post {
            output = hook.after(input, output, ctx)?;
        }
        Ok(output)
    }
}
