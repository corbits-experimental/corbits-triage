//! Markdown and JSON CLI review report rendering and summary counters.

use std::fmt::Write as _;
use std::time::Duration;

use serde::Serialize;
use serde_json::json;
use triage_git::CodePrDomain;
use triage_git::domain::{PrOutboundAction, PrOutcome, PrSignalKind};
use triage_proto::registry::ReviewRunReport;
use triage_proto::stages::{Brief, BriefFinding, VerificationStatus};

use crate::cli::OutputFormat;
use crate::runner::{CliError, InferenceMetrics};

const SIGNAL_KIND_ORDER: [PrSignalKind; 4] = [
    PrSignalKind::Defect,
    PrSignalKind::IntentDrift,
    PrSignalKind::ProductRisk,
    PrSignalKind::ChurnBloat,
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RunTelemetry {
    pub(crate) duration: Duration,
    pub(crate) metrics: InferenceMetrics,
    pub(crate) executed_commands: u64,
    pub(crate) host_commands: u64,
}

#[derive(Default, Serialize)]
struct ActionCounts {
    inline_comments: usize,
    summary_comments: usize,
    check_runs: usize,
    auto_merge: usize,
}

#[derive(Default, Serialize)]
struct FindingKindCounts {
    defect: usize,
    intent_drift: usize,
    product_risk: usize,
    churn_bloat: usize,
}

pub(crate) fn render_cli_report(
    format: OutputFormat,
    report: &ReviewRunReport<CodePrDomain>,
    telemetry: RunTelemetry,
) -> Result<String, CliError> {
    match format {
        OutputFormat::Markdown => Ok(render_markdown_report(report, telemetry)),
        OutputFormat::Json => render_json_report(report, telemetry),
    }
}

fn count_finding_kinds(findings: &[BriefFinding<CodePrDomain>]) -> FindingKindCounts {
    let mut counts = FindingKindCounts::default();
    for bf in findings {
        match bf.finding.ext.kind {
            PrSignalKind::IntentDrift => {
                counts.intent_drift = counts.intent_drift.saturating_add(1);
            }
            PrSignalKind::ProductRisk => {
                counts.product_risk = counts.product_risk.saturating_add(1);
            }
            PrSignalKind::ChurnBloat => counts.churn_bloat = counts.churn_bloat.saturating_add(1),
            PrSignalKind::Defect => counts.defect = counts.defect.saturating_add(1),
        }
    }
    counts
}

fn count_actions(report: &ReviewRunReport<CodePrDomain>) -> ActionCounts {
    let mut counts = ActionCounts::default();
    let Some(gate) = &report.action_gate else {
        return counts;
    };
    for action in &gate.emitted {
        match action {
            PrOutboundAction::InlineComment { .. } => {
                counts.inline_comments = counts.inline_comments.saturating_add(1);
            }
            PrOutboundAction::SummaryComment { .. } => {
                counts.summary_comments = counts.summary_comments.saturating_add(1);
            }
            PrOutboundAction::CheckRun { .. } => {
                counts.check_runs = counts.check_runs.saturating_add(1);
            }
            PrOutboundAction::AutoMerge { .. } => {
                counts.auto_merge = counts.auto_merge.saturating_add(1);
            }
            PrOutboundAction::DirectReply { .. } => {}
        }
    }
    counts
}

fn outcome_label(brief: Option<&Brief<CodePrDomain>>) -> &'static str {
    match brief.map(|b| &b.outcome) {
        Some(PrOutcome::Pass) => "Pass",
        Some(PrOutcome::AuthorFix) => "AuthorFix",
        Some(PrOutcome::RouteToPerson { .. }) => "RouteToPerson",
        None => "NoBrief",
    }
}

fn append_markdown_finding_section(
    out: &mut String,
    findings: &[BriefFinding<CodePrDomain>],
    kind: PrSignalKind,
) {
    let mut matching = findings
        .iter()
        .filter(|bf| bf.finding.ext.kind == kind)
        .peekable();
    if matching.peek().is_none() {
        return;
    }
    let _ = writeln!(out, "\n## {}", kind.heading());
    for bf in matching {
        let anchor = bf.finding.anchor.as_ref().map_or_else(
            || "unanchored".to_owned(),
            |a| format!("{}:{}-{}", a.path, a.start_line, a.end_line),
        );
        let _ = writeln!(
            out,
            "- [{}] {} ({anchor}) {}: {}",
            bf.finding.ext.severity.as_str(),
            bf.finding.rule_id,
            bf.finding.title,
            bf.finding.summary
        );
    }
}

fn render_markdown_report(
    report: &ReviewRunReport<CodePrDomain>,
    telemetry: RunTelemetry,
) -> String {
    let brief = report.brief.as_ref();
    let blocking = brief.is_some_and(|b| b.blocking);
    let findings = brief.map_or(&[][..], |b| b.findings.as_slice());
    let actions = count_actions(report);
    let duration_ms = u64::try_from(telemetry.duration.as_millis()).unwrap_or(u64::MAX);
    let hit_tenths = telemetry.metrics.cache_hit_tenths_pct();

    let mut out = String::with_capacity(1024);
    let _ = writeln!(out, "# Triage Review Report\n");
    let _ = writeln!(out, "- Review ID: {}", report.run_id);
    let _ = writeln!(
        out,
        "- Outcome: {} (blocking: {blocking})",
        outcome_label(brief)
    );
    if let Some(PrOutcome::RouteToPerson { owner, reason }) = brief.map(|b| &b.outcome) {
        let _ = writeln!(out, "- Route to: {owner} ({reason})");
    }
    let _ = writeln!(out, "- Findings: {}", findings.len());
    match &report.analyze.verification {
        VerificationStatus::NotRun => {
            let _ = writeln!(out, "- Verification: not run");
        }
        VerificationStatus::Verified {
            kept, dismissed, ..
        } => {
            let _ = writeln!(
                out,
                "- Verification: verified ({kept} kept, {dismissed} dismissed)"
            );
        }
        VerificationStatus::FallbackPreservedRaw { reason, raw_count } => {
            let _ = writeln!(
                out,
                "- Verification: fallback preserved {raw_count} raw finding(s) ({reason})"
            );
        }
    }
    if let Some(b) = brief
        && !b.summary.is_empty()
    {
        let _ = writeln!(out, "- Summary: {}", b.summary);
    }
    if !report.analyze.failed_analyzers.is_empty() {
        let _ = writeln!(out, "\n## Failed Analyzers (Partial Review)");
        for fail in &report.analyze.failed_analyzers {
            let _ = writeln!(out, "- {}: {}", fail.plugin_id, fail.error);
        }
    }

    for kind in SIGNAL_KIND_ORDER {
        append_markdown_finding_section(&mut out, findings, kind);
    }

    if let Some(b) = brief
        && !b.open_questions.is_empty()
    {
        let _ = writeln!(out, "\n## Open Questions");
        for question in &b.open_questions {
            let _ = writeln!(out, "- {question}");
        }
    }

    let _ = writeln!(
        out,
        "\n## Planned Actions\n\
         - Inline comments: {}\n\
         - Summary comments: {}\n\
         - Check runs: {}\n\
         - Auto-merge: {}\n\n\
         ## Timing & Inference Metrics\n\
         - Wall-clock duration: {duration_ms} ms\n\
         - LLM calls: {}\n\
         - Retried requests: {}\n\
         - Host checks this invocation: {}\n\
         - Agent shell commands: {}\n\
         - Prompt tokens: {}\n\
         - Cached tokens: {} ({}.{}%)\n\
         - Completion tokens: {}",
        actions.inline_comments,
        actions.summary_comments,
        actions.check_runs,
        actions.auto_merge,
        telemetry.metrics.calls,
        telemetry.metrics.retries,
        telemetry.host_commands,
        telemetry.executed_commands,
        telemetry.metrics.prompt_tokens,
        telemetry.metrics.cached_tokens,
        hit_tenths / 10,
        hit_tenths % 10,
        telemetry.metrics.completion_tokens,
    );
    if telemetry.metrics.incomplete {
        out.push_str("\n\nSome usage records were unavailable. Totals are partial.");
    }
    out.trim_end().to_owned()
}

fn verification_json(status: &VerificationStatus) -> serde_json::Value {
    match status {
        VerificationStatus::NotRun => json!({
            "status": "not_run",
            "kept": null,
            "dismissed": null,
            "raw_count": null,
            "reason": null,
        }),
        VerificationStatus::Verified {
            kept, dismissed, ..
        } => json!({
            "status": "verified",
            "kept": kept,
            "dismissed": dismissed,
            "raw_count": kept.saturating_add(*dismissed),
            "reason": null,
        }),
        VerificationStatus::FallbackPreservedRaw { reason, raw_count } => json!({
            "status": "fallback_preserved_raw",
            "kept": null,
            "dismissed": null,
            "raw_count": raw_count,
            "reason": reason,
        }),
    }
}

fn render_json_findings(
    findings_slice: &[BriefFinding<CodePrDomain>],
    status: &VerificationStatus,
) -> Vec<serde_json::Value> {
    findings_slice
        .iter()
        .map(|bf| {
            let (path, start_line, end_line) = bf
                .finding
                .anchor
                .as_ref()
                .map_or(("", 0, 0), |a| (a.path.as_str(), a.start_line, a.end_line));
            json!({
                "verification_reason": match status {
                    VerificationStatus::Verified { kept_reasons, .. } => kept_reasons.get(&bf.finding.fingerprint),
                    _ => None,
                },
                "kind": bf.finding.ext.kind.as_str(),
                "rule": bf.finding.rule_id.as_str(),
                "plugin": bf.finding.rule_id.plugin_prefix(),
                "severity": bf.finding.ext.severity.as_str(),
                "confidence_bps": bf.finding.confidence_bps,
                "title": &bf.finding.title,
                "summary": &bf.finding.summary,
                "path": path,
                "start_line": start_line,
                "end_line": end_line,
                "evidence": &bf.finding.ext.evidence,
            })
        })
        .collect()
}

fn render_json_report(
    report: &ReviewRunReport<CodePrDomain>,
    telemetry: RunTelemetry,
) -> Result<String, CliError> {
    let brief = report.brief.as_ref();
    let findings_slice = brief.map_or(&[][..], |b| b.findings.as_slice());
    let verification = verification_json(&report.analyze.verification);
    let (verification_status, verification_reason) = match &report.analyze.verification {
        VerificationStatus::NotRun => ("not_run", None),
        VerificationStatus::Verified { .. } => ("verified", None),
        VerificationStatus::FallbackPreservedRaw { reason, .. } => {
            ("fallback_preserved_raw", Some(reason.as_str()))
        }
    };
    let route_to_person = match brief.map(|b| &b.outcome) {
        Some(PrOutcome::RouteToPerson { owner, reason }) => {
            Some(json!({ "owner": owner, "reason": reason }))
        }
        _ => None,
    };
    let findings = render_json_findings(findings_slice, &report.analyze.verification);
    let per_analyzer: Vec<_> = report
        .analyze
        .per_analyzer
        .iter()
        .map(|out| {
            json!({
                "plugin": out.plugin_id.as_str(),
                "findings_count": out.findings.len(),
                "ruled_out_count": out.ruled_out.len(),
                "notes": &out.notes,
            })
        })
        .collect();
    let ruled_out: Vec<_> = report
        .analyze
        .ruled_out
        .iter()
        .map(|ro| {
            let (path, start_line, end_line) = ro
                .anchor
                .as_ref()
                .map_or(("", 0, 0), |a| (a.path.as_str(), a.start_line, a.end_line));
            json!({
                "plugin": ro.rule_id.plugin_prefix(),
                "rule": ro.rule_id.as_str(),
                "path": path,
                "start_line": start_line,
                "end_line": end_line,
                "reason": &ro.reason,
            })
        })
        .collect();
    let failed_analyzers: Vec<_> = report
        .analyze
        .failed_analyzers
        .iter()
        .map(|fail| {
            json!({
                "plugin": fail.plugin_id.as_str(),
                "error": &fail.error,
            })
        })
        .collect();
    let hit_tenths = u32::try_from(telemetry.metrics.cache_hit_tenths_pct()).unwrap_or(1_000);
    let payload = json!({
        "run_id": report.run_id,
        "outcome": outcome_label(brief),
        "blocking": brief.is_some_and(|b| b.blocking),
        "brief_incomplete": brief.and_then(|b|b.incomplete.as_deref()),
        "verification": verification,
        "verification_status": verification_status,
        "verification_reason": verification_reason,
        "summary": brief.map_or("", |b| b.summary.as_str()),
        "route_to_person": route_to_person,
        "open_questions": brief.map_or(&[][..], |b| b.open_questions.as_slice()),
        "findings_count": findings_slice.len(),
        "findings_by_kind": count_finding_kinds(findings_slice),
        "findings": findings,
        "per_analyzer": per_analyzer,
        "failed_analyzers": failed_analyzers,
        "ruled_out": ruled_out,
        "actions": count_actions(report),
        "metrics": {
            "duration_ms": u64::try_from(telemetry.duration.as_millis()).unwrap_or(u64::MAX),
            "llm_calls": telemetry.metrics.calls,
            "incomplete": telemetry.metrics.incomplete,
            "llm_retries": telemetry.metrics.retries,
            "host_commands_this_invocation": telemetry.host_commands,
            "executed_commands": telemetry.executed_commands,
            "prompt_tokens": telemetry.metrics.prompt_tokens,
            "cached_tokens": telemetry.metrics.cached_tokens,
            "cache_hit_pct": f64::from(hit_tenths) / 10.0,
            "completion_tokens": telemetry.metrics.completion_tokens,
        },
    });
    Ok(serde_json::to_string_pretty(&payload)?)
}

#[cfg(test)]
mod tests {
    use triage_proto::domain::{GateMode, Policy};
    use triage_proto::keys::{RevisionKey, RunId, SubjectKey};
    use triage_proto::stages::{AnalyzeStageOutput, GatherStageOutput};

    use super::*;

    fn make_test_brief_finding(
        rule: &str,
        kind: PrSignalKind,
        title: &str,
    ) -> Result<BriefFinding<CodePrDomain>, Box<dyn std::error::Error>> {
        use triage_git::domain::{PrFindingExt, PrSeverity};
        use triage_proto::domain::{Finding, RuleMode};
        use triage_proto::keys::{Fingerprint, RuleId};
        use triage_proto::stages::AnchorPlacement;

        let rule_id = RuleId::parse(rule)?;
        Ok(BriefFinding {
            finding: Finding {
                fingerprint: Fingerprint::derive(&rule_id, "src/lib.rs", title),
                rule_id,
                title: title.to_owned(),
                summary: format!("detail for {title}"),
                anchor: None,
                confidence_bps: Some(8_500),
                ext: PrFindingExt {
                    kind,
                    severity: PrSeverity::Medium,
                    evidence: Vec::new(),
                },
            },
            effective_mode: RuleMode::Comment,
            weight_bps: 10_000,
            placement: AnchorPlacement::Unanchored,
        })
    }

    #[test]
    fn render_reports_include_route_to_person_and_open_questions()
    -> Result<(), Box<dyn std::error::Error>> {
        let policy_hash = Policy::<CodePrDomain>::new(GateMode::Active)
            .snapshot()
            .hash;
        let report = ReviewRunReport {
            run_id: RunId::parse("run-route-render")?,
            subject: SubjectKey::parse("github:acme/repo#1")?,
            revision: RevisionKey::parse("deadbeef")?,
            policy_hash,
            gather: GatherStageOutput { calls: Vec::new() },
            analyze: AnalyzeStageOutput {
                per_analyzer: Vec::new(),
                findings: Vec::new(),
                ruled_out: Vec::new(),
                verification: VerificationStatus::NotRun,
                failed_analyzers: Vec::new(),
            },
            brief: Some(Brief {
                incomplete: None,
                blocking: false,
                outcome: PrOutcome::RouteToPerson {
                    owner: "Legal & Compliance".to_owned(),
                    reason: "Shortens audit retention without approval.".to_owned(),
                },
                summary: "Needs legal sign-off.".to_owned(),
                findings: Vec::new(),
                open_questions: vec!["Did Legal approve the new 7-day retention?".to_owned()],
                renderable_keys: Vec::new(),
                failed_analyzers: Vec::new(),
            }),
            action_gate: None,
            artifacts: Vec::new(),
        };

        let telemetry = RunTelemetry {
            duration: Duration::from_millis(50),
            metrics: InferenceMetrics::default(),
            executed_commands: 0,
            host_commands: 0,
        };
        let md = render_markdown_report(&report, telemetry);
        assert!(md.contains("- Outcome: RouteToPerson (blocking: false)"));
        assert!(md.contains("- Verification: not run"));
        assert!(md.contains(
            "- Route to: Legal & Compliance (Shortens audit retention without approval.)"
        ));
        assert!(md.contains("## Open Questions\n- Did Legal approve the new 7-day retention?"));

        let json_raw = render_json_report(&report, telemetry)?;
        let parsed: serde_json::Value = serde_json::from_str(&json_raw)?;
        for (ptr, expected) in [
            ("/outcome", "RouteToPerson"),
            ("/verification/status", "not_run"),
            ("/verification_status", "not_run"),
            ("/route_to_person/owner", "Legal & Compliance"),
            (
                "/route_to_person/reason",
                "Shortens audit retention without approval.",
            ),
            (
                "/open_questions/0",
                "Did Legal approve the new 7-day retention?",
            ),
        ] {
            assert_eq!(
                parsed.pointer(ptr).and_then(serde_json::Value::as_str),
                Some(expected)
            );
        }
        for ptr in ["/verification/reason", "/verification_reason"] {
            assert!(parsed.pointer(ptr).is_some_and(serde_json::Value::is_null));
        }

        let mut fallback_report = report;
        fallback_report.analyze.verification = VerificationStatus::FallbackPreservedRaw {
            reason: "verifier error: invalid JSON".to_owned(),
            raw_count: 2,
        };
        let fallback_md = render_markdown_report(&fallback_report, telemetry);
        assert!(fallback_md.contains(
            "- Verification: fallback preserved 2 raw finding(s) (verifier error: invalid JSON)"
        ));
        let fallback_json = render_json_report(&fallback_report, telemetry)?;
        let fallback: serde_json::Value = serde_json::from_str(&fallback_json)?;
        for (ptr, expected) in [
            ("/verification/status", "fallback_preserved_raw"),
            ("/verification_status", "fallback_preserved_raw"),
            ("/verification/reason", "verifier error: invalid JSON"),
            ("/verification_reason", "verifier error: invalid JSON"),
        ] {
            assert_eq!(
                fallback.pointer(ptr).and_then(serde_json::Value::as_str),
                Some(expected)
            );
        }
        assert_eq!(
            fallback
                .pointer("/verification/raw_count")
                .and_then(serde_json::Value::as_u64),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn render_reports_order_signal_sections_and_emit_findings_by_kind()
    -> Result<(), Box<dyn std::error::Error>> {
        let policy_hash = Policy::<CodePrDomain>::new(GateMode::Active)
            .snapshot()
            .hash;
        let report = ReviewRunReport {
            run_id: RunId::parse("run-signal-order")?,
            subject: SubjectKey::parse("github:acme/repo#2")?,
            revision: RevisionKey::parse("deadbeef")?,
            policy_hash,
            gather: GatherStageOutput { calls: Vec::new() },
            analyze: AnalyzeStageOutput {
                per_analyzer: Vec::new(),
                findings: Vec::new(),
                ruled_out: Vec::new(),
                verification: VerificationStatus::Verified {
                    kept: 4,
                    dismissed: 0,
                    kept_reasons: std::collections::BTreeMap::new(),
                },
                failed_analyzers: Vec::new(),
            },
            brief: Some(Brief {
                incomplete: None,
                blocking: false,
                outcome: PrOutcome::AuthorFix,
                summary: "Drift and risk detected.".to_owned(),
                findings: vec![
                    make_test_brief_finding(
                        "triage.review.logic/nil",
                        PrSignalKind::Defect,
                        "Null bug",
                    )?,
                    make_test_brief_finding(
                        "triage.review.busywork/knob",
                        PrSignalKind::ChurnBloat,
                        "Unused knob",
                    )?,
                    make_test_brief_finding(
                        "triage.review.architecture/mig",
                        PrSignalKind::ProductRisk,
                        "Drops table",
                    )?,
                    make_test_brief_finding(
                        "triage.review.intent/claim",
                        PrSignalKind::IntentDrift,
                        "Breaks web mode",
                    )?,
                ],
                open_questions: vec!["Confirm default mode for existing installs?".to_owned()],
                renderable_keys: Vec::new(),
                failed_analyzers: Vec::new(),
            }),
            action_gate: None,
            artifacts: Vec::new(),
        };

        let telemetry = RunTelemetry {
            duration: Duration::from_millis(10),
            metrics: InferenceMetrics::default(),
            executed_commands: 0,
            host_commands: 0,
        };
        let md = render_markdown_report(&report, telemetry);
        let idx_defects = md
            .find("## Verified Defects")
            .ok_or("missing Verified Defects")?;
        let idx_intent = md
            .find("## Intent & Drift")
            .ok_or("missing Intent & Drift")?;
        let idx_product = md
            .find("## Product & Migration Risk")
            .ok_or("missing Product & Migration Risk")?;
        let idx_churn = md
            .find("## Churn & Bloat Flags")
            .ok_or("missing Churn & Bloat Flags")?;
        let idx_questions = md
            .find("## Open Questions")
            .ok_or("missing Open Questions")?;
        assert!(idx_defects < idx_intent);
        assert!(idx_intent < idx_product);
        assert!(idx_product < idx_churn);
        assert!(idx_churn < idx_questions);

        let json_raw = render_json_report(&report, telemetry)?;
        let parsed: serde_json::Value = serde_json::from_str(&json_raw)?;
        for kind in ["intent_drift", "product_risk", "churn_bloat", "defect"] {
            assert_eq!(
                parsed
                    .pointer(&format!("/findings_by_kind/{kind}"))
                    .and_then(serde_json::Value::as_u64),
                Some(1)
            );
        }
        assert_eq!(
            parsed
                .pointer("/findings/0/kind")
                .and_then(serde_json::Value::as_str),
            Some("defect")
        );
        Ok(())
    }
}
