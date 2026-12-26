//! Stage 4 [`BriefSynthesizer`] producing ASD-STE100 executive summaries with zero flag caps.

use std::fmt::Write as _;
use std::sync::Arc;

use serde::Deserialize;
use triage_git::CodePrDomain;
use triage_git::artifacts::{ChangedFilesArtifact, DocsBundleArtifact};
use triage_git::domain::{PrOutcome, PrSignalKind};
use triage_llm::agent::{AgentLoopConfig, decode_or_repair_json, run_shell_agent_loop};
use triage_llm::client::{ChatMessage, ChatRequest, LlmClient, ReasoningEffort};
use triage_llm::json::is_empty_sse_stream_error;
use triage_proto::artifact::ContextScope;
use triage_proto::domain::RuleMode;
use triage_proto::hooks::StageError;
use triage_proto::isolation::Isolation;
use triage_proto::stages::{
    AnalyzerFailure, AnchorPlacement, Brief, BriefFinding, BriefStageInput, BriefSynthesizer,
    ReadOnlyContext, VerificationStatus,
};

use crate::response::OneOrMany;
use crate::seat;
use crate::verifier::verifier_notes;

const BRIEF_SCHEMA_HINT: &str = "{\"summary\":\"<the brief as markdown>\",\"open_questions\":[],\"route_to_person\":null|{\"owner\":\"...\",\"reason\":\"...\"}}";
const LARGE_PR_CHANGED_FILES_THRESHOLD: usize = 15;
const MAX_BRIEF_CHANGED_FILES: usize = 40;
const SIGNAL_KIND_ORDER: [PrSignalKind; 4] = [
    PrSignalKind::Defect,
    PrSignalKind::IntentDrift,
    PrSignalKind::ProductRisk,
    PrSignalKind::ChurnBloat,
];

/// Stage 4 [`BriefSynthesizer`] for [`CodePrDomain`]: one conversation. It gives the brief as
/// JSON, or through the commands of a seat when it has a shell and the host gives seats.
#[derive(Debug, Clone)]
pub struct LlmBriefSynthesizer {
    client: Arc<dyn LlmClient>,
    model: String,
    temperature_milli: u16,
    max_output_tokens: Option<u32>,
    reasoning_effort: Option<ReasoningEffort>,
    shell: Option<(Arc<dyn Isolation>, AgentLoopConfig)>,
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

#[derive(Deserialize)]
struct RawBrief {
    summary: String,
    open_questions: Option<OneOrMany>,
    route_to_person: Option<RawRoute>,
}

#[derive(Deserialize)]
struct RawRoute {
    owner: Option<String>,
    reason: Option<String>,
}

struct DecodedBrief {
    summary: String,
    open_questions: Vec<String>,
    route_to_person: Option<(String, String)>,
}

impl LlmBriefSynthesizer {
    /// Creates an [`LlmBriefSynthesizer`] backed by `client` and `model`.
    #[must_use]
    pub fn new(client: Arc<dyn LlmClient>, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
            temperature_milli: 0,
            max_output_tokens: None,
            reasoning_effort: None,
            shell: None,
        }
    }

    /// Gives the brief a shell, with the settings of its conversation there.
    #[must_use]
    pub fn with_shell(mut self, isolation: Arc<dyn Isolation>, config: AgentLoopConfig) -> Self {
        self.shell = Some((isolation, config));
        self
    }

    /// Asks one conversation for the brief as JSON; a bad answer gets one repair turn.
    fn ask_for_json(&self, findings: String) -> Result<DecodedBrief, StageError> {
        let messages = vec![
            ChatMessage::system(format!(
                "{}\n{}",
                prompt!("brief/system.md"),
                prompt!("brief/output.md")
            )),
            ChatMessage::user(findings),
        ];
        let raw_content = match self.client.complete(&ChatRequest {
            model: self.model.clone(),
            messages: messages.clone(),
            temperature_milli: self.temperature_milli,
            max_output_tokens: self.max_output_tokens,
            json_mode: true,
            enable_shell_tool: false,
            reasoning_effort: self.reasoning_effort,
        }) {
            Ok(resp) => resp.content,
            Err(err) if is_empty_sse_stream_error(&err) => String::new(),
            Err(err) => {
                return Err(StageError::execution(
                    "brief",
                    format!("brief LLM failed: {err}"),
                ));
            }
        };

        let mut repair_cfg = AgentLoopConfig::new(self.model.clone());
        repair_cfg.temperature_milli = self.temperature_milli;
        repair_cfg.max_output_tokens = self.max_output_tokens;
        repair_cfg.reasoning_effort = self.reasoning_effort;

        decode_or_repair_json(
            self.client.as_ref(),
            &messages,
            &raw_content,
            &repair_cfg,
            BRIEF_SCHEMA_HINT,
            decode_brief_response,
        )
        .map(|(decoded, _)| decoded)
        .map_err(|err| StageError::execution("brief", format!("brief JSON failed: {err}")))
    }

    /// Writes the brief at a seat: the brief, each open question and the route come through
    /// the seat's command. `None` when there is no seat or no brief was written; the caller
    /// then asks for JSON.
    fn write_at_seat(&self, findings: &str) -> Option<DecodedBrief> {
        let (isolation, config) = self.shell.as_ref()?;
        let seat = seat::open_brief()?;
        // A conversation that stops early keeps the brief that it wrote.
        let _ = run_shell_agent_loop(
            self.client.as_ref(),
            isolation.as_ref(),
            prompt!("brief/system.md"),
            &format!("{findings}\n{}", seat.words()),
            config,
        );
        decode_brief_response(&seat.read()?).ok()
    }

    #[must_use]
    pub const fn with_temperature_milli(mut self, temperature_milli: u16) -> Self {
        self.temperature_milli = temperature_milli;
        self
    }

    #[must_use]
    pub const fn with_max_output_tokens(mut self, max_output_tokens: Option<u32>) -> Self {
        self.max_output_tokens = max_output_tokens;
        self
    }

    #[must_use]
    pub const fn with_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.reasoning_effort = effort;
        self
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
        let failed_ids: Vec<&str> = input
            .failed_analyzers
            .iter()
            .map(|f| f.plugin_id.as_str())
            .collect();
        let default_outcome = PrOutcome::default_for_run(verdict_flags.has_actionable, &failed_ids);

        let prompt_ctx = BriefPromptContext {
            findings: &brief_findings,
            changed_files: changed_files.as_ref().map(|r| &r.payload),
            docs: docs.as_ref().map(|r| &r.payload),
            verification: &input.verification,
            failed_analyzers: &input.failed_analyzers,
            blocking: verdict_flags.blocking,
            outcome: &default_outcome,
        };
        let findings = build_brief_prompt(&prompt_ctx);
        let decoded = match self.write_at_seat(&findings) {
            Some(decoded) => decoded,
            None => self.ask_for_json(findings)?,
        };

        let outcome = match decoded.route_to_person {
            Some((owner, reason)) => PrOutcome::RouteToPerson { owner, reason },
            None => default_outcome,
        };
        Ok(Brief {
            blocking: verdict_flags.blocking,
            outcome,
            summary: decoded.summary,
            findings: brief_findings,
            open_questions: decoded.open_questions,
            renderable_keys,
            failed_analyzers: input.failed_analyzers.clone(),
        })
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
    if ctx
        .changed_files
        .is_some_and(|cf| cf.files.len() >= LARGE_PR_CHANGED_FILES_THRESHOLD)
    {
        out.push_str(
            "Include a 1-sentence recommended starting order for the reviewer based on the highest-impact changed files.\n",
        );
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
        for entry in cf.files.iter().take(MAX_BRIEF_CHANGED_FILES) {
            let _ = writeln!(
                out,
                "- {} (+{}/-{})",
                entry.path, entry.additions, entry.deletions
            );
        }
        let extra = cf.files.len().saturating_sub(MAX_BRIEF_CHANGED_FILES);
        if extra > 0 {
            let _ = writeln!(out, "- ... and {extra} more file(s)");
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
    append_visible_findings_section(&mut out, ctx.findings);
    out
}

fn append_visible_findings_section(out: &mut String, findings: &[BriefFinding<CodePrDomain>]) {
    let visible: Vec<&BriefFinding<CodePrDomain>> = findings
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
            for note in verifier_notes(&bf.finding.ext.evidence)
                .into_iter()
                .flat_map(str::lines)
            {
                let _ = writeln!(out, "  {note}");
            }
        }
    }
}

fn decode_brief_response(raw: &str) -> Result<DecodedBrief, String> {
    let wire: RawBrief =
        serde_json::from_str(raw).map_err(|e| format!("invalid brief JSON: {e}"))?;
    let summary = wire.summary.trim().to_owned();
    if summary.is_empty() {
        return Err("brief 'summary' must not be empty".to_owned());
    }
    let open_questions = wire
        .open_questions
        .map_or_else(Vec::new, OneOrMany::into_vec)
        .into_iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    let route_to_person = wire.route_to_person.and_then(|r| {
        let owner = r.owner.unwrap_or_default().trim().to_owned();
        let reason = r.reason.unwrap_or_default().trim().to_owned();
        (!owner.is_empty() && !reason.is_empty()).then_some((owner, reason))
    });
    Ok(DecodedBrief {
        summary,
        open_questions,
        route_to_person,
    })
}

#[cfg(test)]
mod tests {
    use triage_git::artifacts::ChangedFileEntry;
    use triage_git::diff::FileStatus;

    use super::*;

    fn changed_files_with(count: usize) -> ChangedFilesArtifact {
        ChangedFilesArtifact {
            files: (0..count)
                .map(|i| ChangedFileEntry {
                    path: format!("src/mod_{i:02}.rs"),
                    status: FileStatus::Modified,
                    additions: 10,
                    deletions: 2,
                })
                .collect(),
        }
    }

    #[test]
    fn brief_prompt_includes_explicit_blocking_status_and_large_pr_starting_order() {
        let small = changed_files_with(14);
        let small_prompt = build_brief_prompt(&BriefPromptContext {
            findings: &[],
            changed_files: Some(&small),
            docs: None,
            verification: &VerificationStatus::NotRun,
            failed_analyzers: &[],
            blocking: false,
            outcome: &PrOutcome::AuthorFix,
        });
        assert!(small_prompt.contains("Blocking: false\n"));
        assert!(small_prompt.contains("Never describe non-blocking findings as \"blocking\""));
        assert!(!small_prompt.contains("recommended starting order"));

        let large = changed_files_with(15);
        let large_prompt = build_brief_prompt(&BriefPromptContext {
            findings: &[],
            changed_files: Some(&large),
            docs: None,
            verification: &VerificationStatus::NotRun,
            failed_analyzers: &[],
            blocking: true,
            outcome: &PrOutcome::AuthorFix,
        });
        assert!(large_prompt.contains("Blocking: true\n"));
        assert!(large_prompt.contains("recommended starting order"));
    }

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
                        confidence_bps: 8_500,
                        ext: PrFindingExt {
                            kind,
                            severity: PrSeverity::Medium,
                            evidence: String::new(),
                            fixes: Vec::new(),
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

    fn make_raw_finding(
        rule: &str,
        kind: PrSignalKind,
        severity: triage_git::domain::PrSeverity,
    ) -> Result<triage_proto::domain::Finding<CodePrDomain>, Box<dyn std::error::Error>> {
        let rule_id = triage_proto::keys::RuleId::parse(rule)?;
        Ok(triage_proto::domain::Finding {
            fingerprint: triage_proto::keys::Fingerprint::derive(&rule_id, "src/lib.rs", rule),
            rule_id,
            title: rule.to_owned(),
            summary: "detail".to_owned(),
            anchor: None,
            confidence_bps: 9_000,
            ext: triage_git::domain::PrFindingExt {
                kind,
                severity,
                evidence: String::new(),
                fixes: Vec::new(),
            },
        })
    }

    #[test]
    fn brief_sorts_high_severity_before_low_churn_and_recovers_empty_sse()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::path::PathBuf;

        use triage_git::domain::{PrReviewContext, PrSeverity};
        use triage_llm::client::{ChatResponse, MockLlmClient, TokenUsage};
        use triage_llm::error::LlmError;
        use triage_proto::artifact::TypedBlobStore;
        use triage_proto::domain::{GateMode, Policy};
        use triage_proto::keys::{RevisionKey, RunId, SubjectKey};
        use triage_proto::stages::{ReviewPlan, RunMeta};

        let input = BriefStageInput {
            findings: vec![
                make_raw_finding(
                    "triage.review.busywork/nit",
                    PrSignalKind::ChurnBloat,
                    PrSeverity::Low,
                )?,
                make_raw_finding(
                    "triage.review.logic/crash",
                    PrSignalKind::Defect,
                    PrSeverity::Critical,
                )?,
                make_raw_finding(
                    "triage.review.logic/race",
                    PrSignalKind::Defect,
                    PrSeverity::High,
                )?,
                make_raw_finding(
                    "triage.review.intent/drift",
                    PrSignalKind::IntentDrift,
                    PrSeverity::High,
                )?,
            ],
            ruled_out: Vec::new(),
            verification: VerificationStatus::Verified {
                kept: 4,
                dismissed: 0,
            },
            failed_analyzers: Vec::new(),
        };
        let plan = ReviewPlan {
            run_id: RunId::parse("run-brief-sev")?,
            subject: SubjectKey::parse("github:acme/repo#9")?,
            revision: RevisionKey::parse("deadbeef")?,
            review: PrReviewContext {
                repo_root: PathBuf::from("."),
                base_ref: "main".to_owned(),
                head_ref: "HEAD".to_owned(),
                pr_title: "Fix".to_owned(),
                pr_body: String::new(),
                linked_docs: Vec::new(),
                changed_paths_override: None,
                review_round: 1,
            },
        };
        let policy = Policy::<CodePrDomain>::new(GateMode::Active);
        let ctx = ReadOnlyContext::new(
            RunMeta::from_plan(plan, policy.snapshot()),
            TypedBlobStore::new(),
        );
        let client = Arc::new(MockLlmClient::from_results(vec![
            Err(LlmError::json_parse(
                0,
                "SSE stream completed without content or tool_calls",
            )),
            Ok(ChatResponse {
                content: "{\"summary\":\"Recovered after empty SSE.\",\"open_questions\":[]}"
                    .to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            }),
        ]));
        let synth = LlmBriefSynthesizer::new(client, "qwen3-coder");
        let brief = synth.synthesize(&input, &ctx)?;
        assert_eq!(brief.summary, "Recovered after empty SSE.");
        let ordered_rules: Vec<&str> = brief
            .findings
            .iter()
            .map(|bf| bf.finding.rule_id.as_str())
            .collect();
        assert_eq!(
            ordered_rules,
            vec![
                "triage.review.logic/crash",
                "triage.review.logic/race",
                "triage.review.intent/drift",
                "triage.review.busywork/nit",
            ]
        );
        Ok(())
    }
}
