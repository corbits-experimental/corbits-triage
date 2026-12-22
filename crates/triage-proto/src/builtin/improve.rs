//! Domain-neutral Stage 6 improver that proposes demoting noisy rules to `Shadow`.

use std::collections::BTreeMap;

use crate::domain::{
    OutcomeEvent, OutcomeSignal, PolicyProposal, PolicySnapshot, ProposalEvidence, RuleChange,
    RuleMode, RulePolicy, TriageDomain,
};
use crate::hooks::StageError;
use crate::keys::{RuleId, RulePattern, RunId};
use crate::stages::{ImproveOutput, Improver, RuleOutcomeStats};

/// Stage 6 [`Improver`] proposing [`RuleMode::Shadow`] demotion for rules whose
/// false-positive rate meets or exceeds `fp_threshold_bps` over at least `min_samples` events.
#[derive(Debug, Clone, Copy)]
pub struct NoiseDemotionImprover {
    pub min_samples: usize,
    /// Basis points (`0..=10_000`). Example: `5_000` = 50% false-positive rate.
    pub fp_threshold_bps: u16,
    /// Optional cap on sample run IDs included in [`ProposalEvidence`]. `None` = unlimited.
    pub max_sample_runs: Option<usize>,
}

impl NoiseDemotionImprover {
    #[must_use]
    pub const fn new(min_samples: usize, fp_threshold_bps: u16) -> Self {
        Self {
            min_samples,
            fp_threshold_bps,
            max_sample_runs: None,
        }
    }

    #[must_use]
    pub const fn with_max_sample_runs(mut self, max_sample_runs: Option<usize>) -> Self {
        self.max_sample_runs = max_sample_runs;
        self
    }
}

#[derive(Default)]
struct RuleAccumulator {
    total: usize,
    false_positives: usize,
    accepted_or_fixed: usize,
    sample_runs: Vec<RunId>,
}

impl<D: TriageDomain> Improver<D> for NoiseDemotionImprover {
    fn propose(
        &self,
        outcomes: &[OutcomeEvent],
        policy: &PolicySnapshot<D>,
    ) -> Result<ImproveOutput<D>, StageError> {
        let mut by_rule: BTreeMap<RuleId, RuleAccumulator> = BTreeMap::new();
        for event in outcomes {
            let acc = by_rule.entry(event.rule_id.clone()).or_default();
            acc.total = acc.total.saturating_add(1);
            match &event.signal {
                OutcomeSignal::DismissedAsFalsePositive | OutcomeSignal::ResolvedWithoutChange => {
                    acc.false_positives = acc.false_positives.saturating_add(1);
                }
                OutcomeSignal::Accepted | OutcomeSignal::FixedInFollowup => {
                    acc.accepted_or_fixed = acc.accepted_or_fixed.saturating_add(1);
                }
                OutcomeSignal::HumanOverride { .. } => {}
            }
            let under_cap = self
                .max_sample_runs
                .is_none_or(|limit| acc.sample_runs.len() < limit);
            if under_cap && !acc.sample_runs.contains(&event.run_id) {
                acc.sample_runs.push(event.run_id.clone());
            }
        }

        let mut stats = Vec::with_capacity(by_rule.len());
        let mut proposals = Vec::new();
        for (rule_id, acc) in by_rule {
            let fp_rate_bps = acc
                .false_positives
                .saturating_mul(10_000)
                .checked_div(acc.total)
                .map_or(0, |scaled| u16::try_from(scaled).unwrap_or(10_000));

            stats.push(RuleOutcomeStats {
                rule_id: rule_id.clone(),
                total: acc.total,
                false_positives: acc.false_positives,
                accepted_or_fixed: acc.accepted_or_fixed,
                false_positive_rate_bps: fp_rate_bps,
            });

            if acc.total >= self.min_samples && fp_rate_bps >= self.fp_threshold_bps {
                let effective = policy.policy.effective_rule(&rule_id);
                if matches!(effective.mode, RuleMode::Comment | RuleMode::Block) {
                    proposals.push(PolicyProposal {
                        base_policy_hash: policy.hash.clone(),
                        reason: format!(
                            "rule '{rule_id}' exceeded false-positive threshold ({fp_rate_bps} bps across {} events)",
                            acc.total
                        ),
                        rule_changes: vec![RuleChange::Upsert {
                            target: RulePattern::Exact(rule_id),
                            policy: RulePolicy::new(RuleMode::Shadow, effective.weight_bps),
                        }],
                        ext_patches: Vec::new(),
                        evidence: Some(ProposalEvidence {
                            total_events: acc.total,
                            false_positive_count: acc.false_positives,
                            false_positive_rate_bps: fp_rate_bps,
                            sample_runs: acc.sample_runs,
                        }),
                    });
                }
            }
        }

        Ok(ImproveOutput { stats, proposals })
    }
}
