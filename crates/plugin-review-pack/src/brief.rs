//! Stage 4 [`BriefSynthesizer`] summarizing the supplied review and recommended action.

use std::fmt::Write as _;
use std::sync::Arc;

use triage_git::CodePrDomain;
use triage_git::artifacts::{ChangedFilesArtifact, DocsBundleArtifact};
use triage_git::domain::{PrOutcome, PrSignalKind};
use triage_llm::{AgentLoopConfig, Isolation, LlmClient, agent_cli};
use triage_proto::artifact::ContextScope;
use triage_proto::domain::RuleMode;
use triage_proto::hooks::StageError;
use triage_proto::stages::{
    AnalyzerFailure, AnchorPlacement, Brief, BriefFinding, BriefStageInput, BriefSynthesizer,
    ReadOnlyContext, VerificationStatus,
};

const BRIEF_SYSTEM_PROMPT: &str = "\
You are the Triage Brief Synthesizer.
Summarize the supplied review in plain English. Use the given outcome, findings and coverage. Preserve verifier qualifications. Separate observed behavior from unresolved intent. Do not investigate the repository again.
If the review found nothing, state what the review covered. Never infer that every behavior is safe.
Your first shell call should submit the brief directly. Use triage summary 'recommended action and evidence' --done. Include any triage question for unresolved questions before done.
Run triage route only when the review requires a human decision. Do not claim that an action has already happened.";
const SIGNAL_KIND_ORDER: [PrSignalKind; 4] = [
    PrSignalKind::Defect,
    PrSignalKind::IntentDrift,
    PrSignalKind::ProductRisk,
    PrSignalKind::ChurnBloat,
];

/// Shell-based Stage 4 [`BriefSynthesizer`] for [`CodePrDomain`].
#[derive(Debug, Clone)]
pub struct LlmBriefSynthesizer {
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    config: AgentLoopConfig,
}

struct BriefPromptContext<'a> {
    findings: &'a [BriefFinding<CodePrDomain>],
    changed_files: Option<&'a ChangedFilesArtifact>,
    docs: Option<&'a DocsBundleArtifact>,
    verification: &'a VerificationStatus,
    failed_analyzers: &'a [AnalyzerFailure],
    blocking: bool,
    outcome: &'a PrOutcome,
}

#[derive(Debug, Default)]
struct Draft {
    summary: String,
    open_questions: Vec<String>,
    route_to_person: Option<(String, String)>,
}

impl agent_cli::Commands for Draft {
    fn help(&self) -> &'static str {
        "summary 'TEXT'\nquestion 'TEXT'\nroute 'OWNER' 'REASON'"
    }
    fn pending(&self) -> Option<String> {
        self.summary
            .is_empty()
            .then(|| "Write triage summary 'action and evidence'.".into())
    }
    fn retry_target(&self, args: &[&str]) -> Option<String> {
        match args.first().copied()? {
            "summary" if self.summary.is_empty() => Some("summary".into()),
            "route" if self.route_to_person.is_none() => Some("route".into()),
            "question" => Some("question".into()),
            _ => None,
        }
    }
    fn submit(&mut self, args: &[&str]) -> Result<(), String> {
        if args.iter().any(|a| a.trim().is_empty()) {
            return Err("Supply every field.".into());
        }
        match args {
            ["summary", _] if !self.summary.is_empty() => {
                return Err("Summary already saved. Run triage done.".into());
            }
            ["route", ..] if self.route_to_person.is_some() => {
                return Err("Owner already saved. Run triage done.".into());
            }
            ["summary", text] => self.summary = (*text).into(),
            ["question", text] => self.open_questions.push((*text).into()),
            ["route", owner, reason] => {
                self.route_to_person = Some(((*owner).into(), (*reason).into()));
            }
            _ => return Err(self.help().into()),
        }
        Ok(())
    }
}

impl LlmBriefSynthesizer {
    /// Use the same execution host and isolation policy as the rest of the review.
    #[must_use]
    pub fn new(
        client: Arc<dyn LlmClient>,
        isolation: Arc<dyn Isolation>,
        mut config: AgentLoopConfig,
    ) -> Self {
        config.role = "brief".into();
        Self {
            client,
            isolation,
            config,
        }
    }
}

impl BriefSynthesizer<CodePrDomain> for LlmBriefSynthesizer {
    fn synthesize(
        &self,
        input: &BriefStageInput<CodePrDomain>,
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<Brief<CodePrDomain>, StageError> {
        let reader = ctx.view(ContextScope::Full);
        let changed_files = reader.get::<ChangedFilesArtifact>()?;
        let docs = reader.get::<DocsBundleArtifact>()?;
        let renderable_keys = reader.list_renderable_keys();
        let policy = &ctx.policy().policy;

        let mut brief_findings: Vec<BriefFinding<CodePrDomain>> = input
            .findings
            .iter()
            .map(|f| {
                let eff = policy.effective_rule(&f.rule_id);
                BriefFinding {
                    finding: f.clone(),
                    effective_mode: eff.mode,
                    weight_bps: eff.weight_bps,
                    placement: f
                        .anchor
                        .clone()
                        .map_or(AnchorPlacement::Unanchored, AnchorPlacement::Anchored),
                }
            })
            .collect();

        sort_brief_findings(&mut brief_findings);

        let verdict_flags =
            policy
                .ext
                .blocking_policy
                .summarize_verdict(brief_findings.iter().map(|bf| {
                    (
                        bf.effective_mode,
                        bf.finding.ext.severity,
                        bf.finding.ext.kind,
                    )
                }));
        let default_outcome = verdict_flags.outcome(input, policy, &input.failed_analyzers);

        let prompt_ctx = BriefPromptContext {
            findings: &brief_findings,
            changed_files: changed_files.as_ref().map(|r| &r.payload),
            docs: docs.as_ref().map(|r| &r.payload),
            verification: &input.verification,
            failed_analyzers: &input.failed_analyzers,
            blocking: verdict_flags.blocking,
            outcome: &default_outcome,
        };
        let (decoded, stopped) = agent_cli::run(
            Arc::clone(&self.client),
            Arc::clone(&self.isolation),
            BRIEF_SYSTEM_PROMPT,
            &build_brief_prompt(&prompt_ctx),
            &self.config,
            Draft::default(),
        )
        .map_err(|err| StageError::execution("brief", err.to_string()))?;
        let outcome = match decoded.route_to_person {
            Some((owner, reason)) => PrOutcome::RouteToPerson { owner, reason },
            None => default_outcome,
        };
        let mut brief = Brief {
            incomplete: stopped.map(|reason| reason.to_string()),
            blocking: verdict_flags.blocking,
            outcome,
            summary: decoded.summary,
            findings: brief_findings,
            open_questions: decoded.open_questions,
            renderable_keys,
            failed_analyzers: input.failed_analyzers.clone(),
        };
        PrOutcome::check_completion(&mut brief);
        Ok(brief)
    }
}

fn sort_brief_findings(brief_findings: &mut [BriefFinding<CodePrDomain>]) {
    brief_findings.sort_by(|a, b| {
        (b.effective_mode == RuleMode::Block)
            .cmp(&(a.effective_mode == RuleMode::Block))
            .then_with(|| b.finding.ext.severity.cmp(&a.finding.ext.severity))
            .then_with(|| a.finding.ext.kind.cmp(&b.finding.ext.kind))
            .then_with(|| b.weight_bps.cmp(&a.weight_bps))
            .then_with(|| b.finding.confidence_bps.cmp(&a.finding.confidence_bps))
            .then_with(|| a.finding.rule_id.cmp(&b.finding.rule_id))
            .then_with(|| a.finding.fingerprint.cmp(&b.finding.fingerprint))
    });
}

fn build_brief_prompt(ctx: &BriefPromptContext<'_>) -> String {
    let mut out = format!(
        "Outcome: {:?}\nBlocking: {}\n\
         Never describe non-blocking findings as \"blocking\" when Blocking is false.\n",
        ctx.outcome, ctx.blocking
    );
    if !ctx.failed_analyzers.is_empty() {
        out.push_str("\n## Failed Analyzers (Partial Review)\n");
        out.push_str(
            "The following analyzer lenses failed during this run; note the incomplete coverage and do not claim the review is clean or complete.\n",
        );
        for fail in ctx.failed_analyzers {
            let _ = writeln!(out, "- {}: {}", fail.plugin_id, fail.error);
        }
    }
    let is_fallback = matches!(
        ctx.verification,
        VerificationStatus::FallbackPreservedRaw { .. }
    );
    if let VerificationStatus::FallbackPreservedRaw { reason, raw_count } = ctx.verification {
        let _ = writeln!(
            out,
            "Verification fallback: skeptic verification failed and preserved {raw_count} unverified raw finding(s) ({reason})."
        );
    }
    if let Some(cf) = ctx.changed_files
        && !cf.files.is_empty()
    {
        let _ = writeln!(out, "\n## Changed Files ({})", cf.files.len());
        for entry in &cf.files {
            let _ = writeln!(
                out,
                "- {} (+{}/-{})",
                entry.path, entry.additions, entry.deletions
            );
        }
    }
    if let Some(bundle) = ctx.docs
        && !bundle.docs.is_empty()
    {
        out.push_str("\n## Linked Context\n");
        for d in &bundle.docs {
            let _ = writeln!(
                out,
                "- [{}] {} ({}): {}",
                d.id, d.title, d.source, d.content
            );
        }
    }
    if is_fallback {
        out.push_str("\n## Visible Findings (Unverified Fallback)\n");
    } else {
        out.push_str("\n## Verified Visible Findings\n");
    }
    append_visible_findings_section(&mut out, ctx);
    out
}

fn append_visible_findings_section(out: &mut String, ctx: &BriefPromptContext<'_>) {
    let visible: Vec<&BriefFinding<CodePrDomain>> = ctx
        .findings
        .iter()
        .filter(|bf| matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block))
        .collect();
    if visible.is_empty() {
        out.push_str("- (none)\n");
        return;
    }
    for kind in SIGNAL_KIND_ORDER {
        let mut group = visible
            .iter()
            .copied()
            .filter(|bf| bf.finding.ext.kind == kind)
            .peekable();
        if group.peek().is_none() {
            continue;
        }
        let _ = writeln!(out, "\n### {}", kind.heading());
        for bf in group {
            let loc = bf.finding.anchor.as_ref().map_or_else(
                || "unanchored".to_owned(),
                |a| format!("{}:{}..={}", a.path, a.start_line, a.end_line),
            );
            let _ = writeln!(
                out,
                "- [{}][{:?}][{:?}][weight={}] {} ({loc}): {} — {}",
                kind.as_str(),
                bf.effective_mode,
                bf.finding.ext.severity,
                bf.weight_bps,
                bf.finding.rule_id,
                bf.finding.title,
                bf.finding.summary
            );
            if let VerificationStatus::Verified { kept_reasons, .. } = ctx.verification
                && let Some(reason) = kept_reasons.get(&bf.finding.fingerprint)
            {
                let reason = reason.replace(['\r', '\n'], " ");
                let _ = writeln!(out, "  Verification: {reason}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn brief_prompt_groups_visible_findings_by_signal_kind_priority()
    -> Result<(), Box<dyn std::error::Error>> {
        use triage_git::domain::{PrFindingExt, PrSeverity};
        use triage_proto::domain::Finding;
        use triage_proto::keys::{Fingerprint, RuleId};

        let make_finding =
            |rule: &str,
             kind: PrSignalKind,
             title: &str|
             -> Result<BriefFinding<CodePrDomain>, Box<dyn std::error::Error>> {
                let rule_id = RuleId::parse(rule)?;
                Ok(BriefFinding {
                    finding: Finding {
                        fingerprint: Fingerprint::derive(&rule_id, "src/lib.rs", title),
                        rule_id,
                        title: title.to_owned(),
                        summary: format!("summary for {title}"),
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
            };

        let findings = vec![
            make_finding("triage.review.logic/nil", PrSignalKind::Defect, "Null bug")?,
            make_finding(
                "triage.review.busywork/knob",
                PrSignalKind::ChurnBloat,
                "Unused knob",
            )?,
            make_finding(
                "triage.review.architecture/mig",
                PrSignalKind::ProductRisk,
                "Drops table",
            )?,
            make_finding(
                "triage.review.intent/claim",
                PrSignalKind::IntentDrift,
                "Breaks web mode",
            )?,
        ];

        let prompt = build_brief_prompt(&BriefPromptContext {
            findings: &findings,
            changed_files: None,
            docs: None,
            verification: &VerificationStatus::Verified {
                kept: 4,
                dismissed: 0,
                kept_reasons: std::collections::BTreeMap::new(),
            },
            failed_analyzers: &[],
            blocking: false,
            outcome: &PrOutcome::AuthorFix,
        });
        let idx_defect = prompt
            .find("### Verified Defects")
            .ok_or("missing defect heading")?;
        let idx_intent = prompt
            .find("### Intent & Drift")
            .ok_or("missing intent heading")?;
        let idx_product = prompt
            .find("### Product & Migration Risk")
            .ok_or("missing product heading")?;
        let idx_churn = prompt
            .find("### Churn & Bloat Flags")
            .ok_or("missing churn heading")?;
        assert!(idx_defect < idx_intent);
        assert!(idx_intent < idx_product);
        assert!(idx_product < idx_churn);
        Ok(())
    }
}
