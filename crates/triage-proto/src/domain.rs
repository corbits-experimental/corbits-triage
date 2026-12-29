//! Domain specialization trait, findings, policy evaluation, and outcome signals.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::keys::{
    Fingerprint, PluginId, PluginVersion, PolicyHash, RuleId, RulePattern, RunId, SubjectKey,
};

/// Domain specialization trait with zero code-only assumptions in core.
pub trait TriageDomain: Copy + fmt::Debug + PartialEq + Eq + 'static {
    type Trigger: Clone + fmt::Debug + Send + Sync;
    type ReviewContext: Clone + fmt::Debug + Send + Sync;
    type WorkflowRequest: Clone + fmt::Debug + PartialEq + Eq + Send + Sync;
    type Anchor: Clone + fmt::Debug + PartialEq + Eq + Serialize + DeserializeOwned + Send + Sync;
    type FindingExt: Clone
        + fmt::Debug
        + PartialEq
        + Eq
        + Serialize
        + DeserializeOwned
        + Send
        + Sync;
    type BriefOutcome: Clone + fmt::Debug + PartialEq + Eq + Send + Sync;
    type OutboundAction: Clone + fmt::Debug + PartialEq + Eq + Send + Sync;
    type PolicyExt: Clone
        + fmt::Debug
        + PartialEq
        + Eq
        + Default
        + Serialize
        + DeserializeOwned
        + Send
        + Sync;
    type PolicyPatch: Clone + fmt::Debug + PartialEq + Eq + Send + Sync;
}

/// Single diagnostic finding produced by an analyzer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Finding<D: TriageDomain> {
    pub rule_id: RuleId,
    pub fingerprint: Fingerprint,
    pub title: String,
    pub summary: String,
    pub anchor: Option<D::Anchor>,
    /// An omitted estimate is unknown. Explicit scores sort ahead of unknown scores.
    pub confidence_bps: Option<u16>,
    pub ext: D::FindingExt,
}

/// Candidate issue explicitly dismissed by an analyzer or post-analyze verifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct RuledOut<D: TriageDomain> {
    pub rule_id: RuleId,
    pub anchor: Option<D::Anchor>,
    pub reason: String,
}

/// Execution strategy advertised by an analyzer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionMode {
    PureCompute,
    Agentic,
}

/// Raw output produced by a single [`crate::stages::Analyzer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct AnalyzerOutput<D: TriageDomain> {
    pub plugin_id: PluginId,
    pub plugin_version: PluginVersion,
    pub execution_mode: ExecutionMode,
    pub findings: Vec<Finding<D>>,
    pub ruled_out: Vec<RuledOut<D>>,
    pub notes: Vec<String>,
    #[serde(default)]
    pub skipped: bool,
    /// Accepted findings survive a stopped analyzer, including on replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete: Option<String>,
}

/// Enforcement posture for an individual rule or wildcard pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RuleMode {
    Disabled,
    Shadow,
    Comment,
    Block,
}

/// Global outbound action gate mode for a [`Policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GateMode {
    Active,
    ShadowOnly,
    DryRun,
}

/// Enforcement mode and relative weighting for a rule selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RulePolicy {
    pub mode: RuleMode,
    /// Basis points weight (`10_000` = `1.0x`).
    pub weight_bps: u16,
}

impl RulePolicy {
    /// Default neutral weight (`10_000` basis points = `1.0x`).
    pub const DEFAULT_WEIGHT_BPS: u16 = 10_000;

    /// Creates a [`RulePolicy`] with the given `mode` and `weight_bps`.
    #[must_use]
    pub const fn new(mode: RuleMode, weight_bps: u16) -> Self {
        Self { mode, weight_bps }
    }
}

impl Default for RulePolicy {
    fn default() -> Self {
        Self {
            mode: RuleMode::Comment,
            weight_bps: Self::DEFAULT_WEIGHT_BPS,
        }
    }
}

/// Error returned when validating or applying a [`PolicyProposal`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, serde::Serialize, serde::Deserialize)]
pub enum PolicyError {
    #[error("policy proposal targets hash {expected}, but current policy hash is {actual}")]
    HashMismatch {
        expected: PolicyHash,
        actual: PolicyHash,
    },
    #[error("cannot remove override for '{target}': no explicit override exists")]
    MissingOverride { target: RulePattern },
    #[error("policy proposal targets '{target}' more than once")]
    DuplicateChangeTarget { target: String },
    #[error("policy proposal contains no-op update for '{target}'")]
    NoOpChange { target: String },
    #[error("policy extension patch rejected: {reason}")]
    ExtPatchRejected { reason: String },
}

/// Declarative rule mutation inside a [`PolicyProposal`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuleChange {
    /// Inserts or replaces the rule policy for `target`.
    Upsert {
        target: RulePattern,
        policy: RulePolicy,
    },
    /// Deletes an explicit override entry for `target`.
    Remove { target: RulePattern },
    /// Replaces the fallback `default_rule`.
    SetDefault { policy: RulePolicy },
}

/// Quantitative outcome evidence justifying a [`PolicyProposal`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ProposalEvidence {
    pub total_events: usize,
    pub false_positive_count: usize,
    pub false_positive_rate_bps: u16,
    pub sample_runs: Vec<RunId>,
}

/// Compare-and-swap policy update proposal emitted by Stage 6 Improve.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D::PolicyPatch: Serialize",
    deserialize = "D::PolicyPatch: DeserializeOwned"
))]
pub struct PolicyProposal<D: TriageDomain> {
    pub base_policy_hash: PolicyHash,
    pub reason: String,
    pub rule_changes: Vec<RuleChange>,
    pub ext_patches: Vec<D::PolicyPatch>,
    pub evidence: Option<ProposalEvidence>,
}

/// Immutable-by-snapshot policy governing rule enforcement, gating, and domain settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Policy<D: TriageDomain> {
    pub gate_mode: GateMode,
    pub default_rule: RulePolicy,
    pub rules: BTreeMap<RulePattern, RulePolicy>,
    pub ext: D::PolicyExt,
}

impl<D: TriageDomain> Policy<D> {
    /// Creates a policy with `gate_mode`, default [`RulePolicy`], and default `D::PolicyExt`.
    #[must_use]
    pub fn new(gate_mode: GateMode) -> Self {
        Self {
            gate_mode,
            default_rule: RulePolicy::default(),
            rules: BTreeMap::new(),
            ext: D::PolicyExt::default(),
        }
    }

    #[must_use]
    pub const fn with_default_rule(mut self, default_rule: RulePolicy) -> Self {
        self.default_rule = default_rule;
        self
    }

    #[must_use]
    pub fn with_ext(mut self, ext: D::PolicyExt) -> Self {
        self.ext = ext;
        self
    }

    #[must_use]
    pub fn with_rule(mut self, pattern: RulePattern, rule_policy: RulePolicy) -> Self {
        self.rules.insert(pattern, rule_policy);
        self
    }

    #[must_use]
    pub fn with_exact_rule(self, rule_id: RuleId, rule_policy: RulePolicy) -> Self {
        self.with_rule(RulePattern::Exact(rule_id), rule_policy)
    }

    #[must_use]
    pub fn with_plugin_wildcard(self, plugin_id: PluginId, rule_policy: RulePolicy) -> Self {
        self.with_rule(RulePattern::PluginWildcard(plugin_id), rule_policy)
    }

    /// Resolves effective rule policy: `Exact` -> `PluginWildcard` -> `default_rule`.
    #[must_use]
    pub fn effective_rule(&self, rule_id: &RuleId) -> RulePolicy {
        if let Some(exact) = self.rules.get(&RulePattern::Exact(rule_id.clone())) {
            return *exact;
        }
        if let Some(wildcard) = self
            .rules
            .get(&RulePattern::PluginWildcard(rule_id.plugin_id()))
        {
            return *wildcard;
        }
        self.default_rule
    }

    fn effective_pattern(&self, pattern: &RulePattern) -> RulePolicy {
        match pattern {
            RulePattern::Exact(rule_id) => self.effective_rule(rule_id),
            RulePattern::PluginWildcard(_) => self
                .rules
                .get(pattern)
                .copied()
                .unwrap_or(self.default_rule),
        }
    }

    /// Computes the canonical SHA-256 [`PolicyHash`] over all core and extension fields.
    #[must_use]
    pub fn hash(&self) -> PolicyHash {
        let payload = (
            "policy:v4",
            self.gate_mode,
            self.default_rule,
            &self.rules,
            &self.ext,
        );
        match serde_json::to_vec(&payload) {
            Ok(bytes) => PolicyHash::from_canonical_bytes(&bytes),
            Err(err) => {
                PolicyHash::from_canonical_bytes(format!("policy:err:{err}:{self:?}").as_bytes())
            }
        }
    }

    /// Captures a cloned policy together with its precomputed [`PolicyHash`].
    #[must_use]
    pub fn snapshot(&self) -> PolicySnapshot<D> {
        PolicySnapshot {
            hash: self.hash(),
            policy: self.clone(),
        }
    }

    /// Validates all changes against `self` (including `base_policy_hash` CAS) before
    /// returning the updated policy.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError`] on hash mismatch, duplicate targets, no-op updates,
    /// missing overrides, or rejected extension patches.
    pub fn apply_proposal<F>(
        &self,
        proposal: &PolicyProposal<D>,
        mut apply_ext_patch: F,
    ) -> Result<Self, PolicyError>
    where
        F: FnMut(&mut D::PolicyExt, &D::PolicyPatch) -> Result<(), PolicyError>,
    {
        let current_hash = self.hash();
        if current_hash != proposal.base_policy_hash {
            return Err(PolicyError::HashMismatch {
                expected: proposal.base_policy_hash.clone(),
                actual: current_hash,
            });
        }

        let mut seen_patterns = BTreeSet::new();
        let mut seen_default = false;
        for change in &proposal.rule_changes {
            match change {
                RuleChange::Upsert { target, policy } => {
                    if !seen_patterns.insert(target) {
                        return Err(PolicyError::DuplicateChangeTarget {
                            target: target.to_string(),
                        });
                    }
                    if self.effective_pattern(target) == *policy {
                        return Err(PolicyError::NoOpChange {
                            target: target.to_string(),
                        });
                    }
                }
                RuleChange::Remove { target } => {
                    if !seen_patterns.insert(target) {
                        return Err(PolicyError::DuplicateChangeTarget {
                            target: target.to_string(),
                        });
                    }
                    if !self.rules.contains_key(target) {
                        return Err(PolicyError::MissingOverride {
                            target: target.clone(),
                        });
                    }
                }
                RuleChange::SetDefault { policy } => {
                    if seen_default {
                        return Err(PolicyError::DuplicateChangeTarget {
                            target: "<default>".to_owned(),
                        });
                    }
                    seen_default = true;
                    if self.default_rule == *policy {
                        return Err(PolicyError::NoOpChange {
                            target: "<default>".to_owned(),
                        });
                    }
                }
            }
        }

        let mut next = self.clone();
        for change in &proposal.rule_changes {
            match change {
                RuleChange::Upsert { target, policy } => {
                    next.rules.insert(target.clone(), *policy);
                }
                RuleChange::Remove { target } => {
                    next.rules.remove(target);
                }
                RuleChange::SetDefault { policy } => {
                    next.default_rule = *policy;
                }
            }
        }
        for patch in &proposal.ext_patches {
            apply_ext_patch(&mut next.ext, patch)?;
        }
        Ok(next)
    }
}

/// Immutable policy snapshot paired with its precomputed [`PolicyHash`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct PolicySnapshot<D: TriageDomain> {
    pub hash: PolicyHash,
    pub policy: Policy<D>,
}

/// Human or downstream feedback signal recorded for a previously emitted finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutcomeSignal {
    Accepted,
    FixedInFollowup,
    DismissedAsFalsePositive,
    ResolvedWithoutChange,
    HumanOverride { note: String },
}

/// Single observed outcome fed into Stage 6 Improve.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutcomeEvent {
    pub run_id: RunId,
    pub subject: SubjectKey,
    pub rule_id: RuleId,
    pub fingerprint: Fingerprint,
    pub signal: OutcomeSignal,
}
