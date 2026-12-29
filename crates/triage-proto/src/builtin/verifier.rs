//! Domain-neutral fail-open skeptic verifier post-hook for Stage 3 Analyze.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::domain::{Finding, RuledOut, TriageDomain};
use crate::hooks::{HookError, HookMeta, PostHook};
use crate::keys::Fingerprint;
use crate::stages::{AnalyzeStageOutput, ReadOnlyContext, VerificationStatus};

/// Error returned by a [`VerifierBackend`] when verification cannot complete.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct VerifierError {
    pub message: String,
}

impl VerifierError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Decision emitted by a [`VerifierBackend`] for one finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifierDecision {
    Keep { reason: String },
    Dismiss { reason: String },
}

/// Pair associating a finding [`Fingerprint`] with its [`VerifierDecision`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FindingVerdict {
    pub fingerprint: Fingerprint,
    pub decision: VerifierDecision,
}

/// Backend invoked by [`SkepticVerifierPostHook`] to challenge raw Stage 3 findings.
pub trait VerifierBackend<D: TriageDomain>: Send + Sync {
    /// Evaluates every finding in `findings` and returns one [`FindingVerdict`] per fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`VerifierError`] if the backend fails; [`SkepticVerifierPostHook`] preserves
    /// raw findings fail-open.
    fn verify(
        &self,
        findings: &[Finding<D>],
        ctx: &ReadOnlyContext<D>,
    ) -> Result<Vec<FindingVerdict>, VerifierError>;
}

/// Stage 3 post-hook that validates backend verdicts and falls back fail-open on any anomaly.
pub struct SkepticVerifierPostHook<D: TriageDomain> {
    backend: Box<dyn VerifierBackend<D>>,
    reject_blank_dismissal: bool,
}

impl<D: TriageDomain> fmt::Debug for SkepticVerifierPostHook<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SkepticVerifierPostHook")
            .field("reject_blank_dismissal", &self.reject_blank_dismissal)
            .finish_non_exhaustive()
    }
}

impl<D: TriageDomain> SkepticVerifierPostHook<D> {
    #[must_use]
    pub fn new(backend: impl VerifierBackend<D> + 'static) -> Self {
        Self {
            backend: Box::new(backend),
            reject_blank_dismissal: true,
        }
    }

    #[must_use]
    pub const fn with_reject_blank_dismissal(mut self, reject_blank_dismissal: bool) -> Self {
        self.reject_blank_dismissal = reject_blank_dismissal;
        self
    }
}

impl<D: TriageDomain> HookMeta for SkepticVerifierPostHook<D> {
    fn name(&self) -> &'static str {
        "triage.builtin/skeptic-verifier"
    }
}

fn fallback<D: TriageDomain>(
    mut output: AnalyzeStageOutput<D>,
    reason: impl Into<String>,
) -> AnalyzeStageOutput<D> {
    output.verification = VerificationStatus::FallbackPreservedRaw {
        reason: reason.into(),
        raw_count: output.findings.len(),
    };
    output
}

impl<D: TriageDomain> PostHook<(), AnalyzeStageOutput<D>, ReadOnlyContext<D>>
    for SkepticVerifierPostHook<D>
{
    fn after(
        &self,
        _input: &(),
        mut output: AnalyzeStageOutput<D>,
        ctx: &ReadOnlyContext<D>,
    ) -> Result<AnalyzeStageOutput<D>, HookError> {
        let raw_count = output.findings.len();
        if raw_count == 0 {
            output.verification = VerificationStatus::Verified {
                kept: 0,
                dismissed: 0,
                kept_reasons: BTreeMap::new(),
            };
            return Ok(output);
        }

        let verdicts = match self.backend.verify(&output.findings, ctx) {
            Ok(v) => v,
            Err(err) => return Ok(fallback(output, format!("verifier error: {err}"))),
        };
        if verdicts.is_empty() {
            return Ok(fallback(
                output,
                "verifier collapsed with empty verdict list",
            ));
        }

        let known_fps: BTreeSet<&Fingerprint> =
            output.findings.iter().map(|f| &f.fingerprint).collect();
        let mut verdict_map: BTreeMap<Fingerprint, VerifierDecision> = BTreeMap::new();
        for v in verdicts {
            if !known_fps.contains(&v.fingerprint) {
                let reason = format!(
                    "verifier returned verdict for unknown fingerprint '{}'",
                    v.fingerprint
                );
                return Ok(fallback(output, reason));
            }
            if let VerifierDecision::Keep { reason } = &v.decision
                && reason.trim().is_empty()
            {
                return Ok(fallback(
                    output,
                    "verifier kept finding without justification",
                ));
            }
            if self.reject_blank_dismissal
                && let VerifierDecision::Dismiss { reason } = &v.decision
                && reason.trim().is_empty()
            {
                return Ok(fallback(
                    output,
                    "verifier dismissed finding without justification",
                ));
            }
            if verdict_map
                .insert(v.fingerprint.clone(), v.decision)
                .is_some()
            {
                let reason = format!(
                    "verifier returned duplicate verdict for fingerprint '{}'",
                    v.fingerprint
                );
                return Ok(fallback(output, reason));
            }
        }
        if let Some(missing) = output
            .findings
            .iter()
            .find(|f| !verdict_map.contains_key(&f.fingerprint))
        {
            let reason = format!(
                "verifier omitted verdict for fingerprint '{}'",
                missing.fingerprint
            );
            return Ok(fallback(output, reason));
        }

        let mut kept = Vec::with_capacity(raw_count);
        let mut dismissed = 0usize;
        let mut kept_reasons = BTreeMap::new();
        for finding in &output.findings {
            match verdict_map.get(&finding.fingerprint) {
                Some(VerifierDecision::Dismiss { reason }) => {
                    dismissed = dismissed.saturating_add(1);
                    output.ruled_out.push(RuledOut {
                        rule_id: finding.rule_id.clone(),
                        anchor: finding.anchor.clone(),
                        reason: reason.clone(),
                    });
                }
                Some(VerifierDecision::Keep { reason }) => {
                    kept_reasons.insert(finding.fingerprint.clone(), reason.clone());
                    kept.push(finding.clone());
                }
                None => kept.push(finding.clone()),
            }
        }

        output.findings = kept;
        output.verification = VerificationStatus::Verified {
            kept: output.findings.len(),
            dismissed,
            kept_reasons,
        };
        Ok(output)
    }
}
