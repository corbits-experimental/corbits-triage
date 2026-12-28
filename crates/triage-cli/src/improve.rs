//! Propose policy changes from explicit human labels on saved review reports.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use plugin_github::GitHubPluginPack;
use serde::Deserialize;
use serde_json::json;
use triage_git::CodePrDomain;
use triage_proto::builtin::improve::NoiseDemotionImprover;
use triage_proto::domain::{OutcomeEvent, OutcomeSignal, RuleChange, RuleMode};
use triage_proto::engine::TriageEngine;
use triage_proto::keys::{Fingerprint, RuleId, RulePattern, RunId, SubjectKey};

use crate::ReviewConfig;
use crate::runner::{CliError, build_policy};

#[derive(Debug, Clone, PartialEq, Eq, clap::Args)]
pub struct ImproveConfig {
    /// Review JSON files. Add feedback to each finding that a person assessed.
    #[arg(required = true)]
    reports: Vec<PathBuf>,
    /// Minimum distinct labelled findings for a proposal.
    #[arg(long)]
    min_samples: NonZeroUsize,
    /// Minimum false-positive rate in basis points. 10000 means 100 percent.
    #[arg(long,value_parser=clap::value_parser!(u16).range(1..=10000))]
    false_positive_bps: u16,
}

#[derive(Deserialize)]
struct Report {
    subject: String,
    revision: String,
    findings: Vec<Finding>,
}

#[derive(Deserialize)]
struct Finding {
    fingerprint: String,
    rule: String,
    feedback: Option<Label>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Label {
    Accepted,
    Fixed,
    FalsePositive,
}

pub(crate) fn propose(config: &ImproveConfig) -> Result<serde_json::Value, CliError> {
    let mut events = Vec::new();
    let mut seen = BTreeSet::new();
    for path in &config.reports {
        let contents = std::fs::read_to_string(path)
            .map_err(|err| CliError::Runtime(format!("{}: {err}", path.display())))?;
        let report: Report = serde_json::from_str(&contents)
            .map_err(|err| CliError::Args(format!("{}: {err}", path.display())))?;
        let subject = SubjectKey::parse(report.subject)?;
        let run_id = RunId::parse(report.revision)?;
        for finding in report.findings {
            let Some(label) = finding.feedback else {
                continue;
            };
            let fingerprint = Fingerprint::parse(finding.fingerprint)?;
            if !seen.insert((subject.clone(), run_id.clone(), fingerprint.clone())) {
                return Err(CliError::Args(format!(
                    "Repeated feedback for {fingerprint} at {run_id}"
                )));
            }
            events.push(OutcomeEvent {
                subject: subject.clone(),
                run_id: run_id.clone(),
                fingerprint,
                rule_id: RuleId::parse(finding.rule)?,
                signal: match label {
                    Label::Accepted => OutcomeSignal::Accepted,
                    Label::Fixed => OutcomeSignal::FixedInFollowup,
                    Label::FalsePositive => OutcomeSignal::DismissedAsFalsePositive,
                },
            });
        }
    }
    if events.is_empty() {
        return Err(CliError::Args(
            "Add feedback to at least one finding: accepted, fixed or false_positive.".to_owned(),
        ));
    }
    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router()).with_improver(
        NoiseDemotionImprover::new(config.min_samples.get(), config.false_positive_bps),
    );
    let result = engine.run_improve(&events, &build_policy(&ReviewConfig::default()))?;
    let stats: Vec<_> = result
        .stats
        .iter()
        .map(|row| {
            json!({
                "rule": row.rule_id.as_str(),
                "total": row.total,
                "false_positives": row.false_positives,
                "accepted_or_fixed": row.accepted_or_fixed,
                "false_positive_bps": row.false_positive_rate_bps,
            })
        })
        .collect();
    let proposals: Vec<_> = result
        .proposals
        .iter()
        .flat_map(|proposal| &proposal.rule_changes)
        .filter_map(|change| match change {
            RuleChange::Upsert {
                target: RulePattern::Exact(rule),
                policy,
            } if policy.mode == RuleMode::Shadow => Some(json!({
                "rule":rule.as_str(),
                "proposed_mode":"shadow"
            })),
            _ => None,
        })
        .collect();
    Ok(json!({"stats":stats,"proposals":proposals}))
}
