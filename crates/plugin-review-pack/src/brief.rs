//! Stage 4 [`BriefSynthesizer`] producing ASD-STE100 executive summaries with zero flag caps.

use std::fmt::Write as _;
use std::sync::Arc;

use serde::Deserialize;
use triage_git::CodePrDomain;
use triage_git::artifacts::{ChangedFilesArtifact, DocsBundleArtifact};
use triage_git::domain::PrOutcome;
use triage_llm::agent::{AgentLoopConfig, decode_or_repair_json};
use triage_llm::client::{ChatMessage, ChatRequest, LlmClient, ReasoningEffort};
use triage_proto::artifact::ContextScope;
use triage_proto::domain::RuleMode;
use triage_proto::hooks::StageError;
use triage_proto::stages::{
    AnchorPlacement, Brief, BriefFinding, BriefStageInput, BriefSynthesizer, ReadOnlyContext,
    VerificationStatus,
};

use crate::response::OneOrMany;

const BRIEF_SCHEMA_HINT: &str = "{\"summary\":\"<1 to 3 crisp sentences>\",\"open_questions\":[],\"route_to_person\":null|{\"owner\":\"...\",\"reason\":\"...\"}}";
const BRIEF_SYSTEM_PROMPT: &str = "\
You are the Triage Brief Synthesizer.
Write a concise executive review summary in American English using ASD-STE100: active voice, short plain sentences of at most 25 words, and full words without contractions.
Write `summary` and `open_questions` strictly in plain reviewer-facing language focused on the code changes and verified findings.
Set `route_to_person` strictly when the pull request requires an unresolved external human decision or approval (such as legal, compliance, partner notice, or an open stakeholder question with no binding answer in linked docs); set `route_to_person` to `null` for code fixes governed by existing specs or clean reviews.
Return strict JSON with this schema:
{\"summary\":\"<1 to 3 crisp sentences>\",\"open_questions\":[\"<optional concise reviewer question>\"],\"route_to_person\":null|{\"owner\":\"<team or role>\",\"reason\":\"<why human approval is required>\"}}";
const LARGE_PR_CHANGED_FILES_THRESHOLD: usize = 15;
const MAX_BRIEF_CHANGED_FILES: usize = 40;

/// Single-turn no-tools Stage 4 [`BriefSynthesizer`] for [`CodePrDomain`].
#[derive(Debug, Clone)]
pub struct LlmBriefSynthesizer {
    client: Arc<dyn LlmClient>,
    model: String,
    temperature_milli: u16,
    max_output_tokens: Option<u32>,
    reasoning_effort: Option<ReasoningEffort>,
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
        }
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

        brief_findings.sort_by(|a, b| {
            (b.effective_mode == RuleMode::Block)
                .cmp(&(a.effective_mode == RuleMode::Block))
                .then_with(|| b.weight_bps.cmp(&a.weight_bps))
                .then_with(|| b.finding.ext.severity.cmp(&a.finding.ext.severity))
                .then_with(|| b.finding.confidence_bps.cmp(&a.finding.confidence_bps))
                .then_with(|| a.finding.rule_id.cmp(&b.finding.rule_id))
                .then_with(|| a.finding.fingerprint.cmp(&b.finding.fingerprint))
        });

        let (mut has_actionable, mut blocking) = (false, false);
        for bf in &brief_findings {
            has_actionable |= bf
                .finding
                .ext
                .severity
                .requires_author_fix(bf.effective_mode);
            if matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block) {
                blocking |= policy
                    .ext
                    .blocking_policy
                    .is_blocking(bf.effective_mode, bf.finding.ext.severity);
            }
        }
        let default_outcome = if has_actionable {
            PrOutcome::AuthorFix
        } else {
            PrOutcome::Pass
        };

        let messages = vec![
            ChatMessage::system(BRIEF_SYSTEM_PROMPT),
            ChatMessage::user(build_brief_prompt(
                &brief_findings,
                changed_files.as_ref().map(|r| &r.payload),
                docs.as_ref().map(|r| &r.payload),
                &input.verification,
                blocking,
                &default_outcome,
            )),
        ];
        let response = self
            .client
            .complete(&ChatRequest {
                model: self.model.clone(),
                messages: messages.clone(),
                temperature_milli: self.temperature_milli,
                max_output_tokens: self.max_output_tokens,
                json_mode: true,
                enable_shell_tool: false,
                reasoning_effort: self.reasoning_effort,
            })
            .map_err(|err| StageError::execution("brief", format!("brief LLM failed: {err}")))?;

        let mut repair_cfg = AgentLoopConfig::new(self.model.clone());
        repair_cfg.temperature_milli = self.temperature_milli;
        repair_cfg.max_output_tokens = self.max_output_tokens;
        repair_cfg.reasoning_effort = self.reasoning_effort;

        let (decoded, _) = decode_or_repair_json(
            self.client.as_ref(),
            &messages,
            &response.content,
            &repair_cfg,
            BRIEF_SCHEMA_HINT,
            decode_brief_response,
        )
        .map_err(|err| StageError::execution("brief", format!("brief JSON failed: {err}")))?;

        let outcome = match decoded.route_to_person {
            Some((owner, reason)) => PrOutcome::RouteToPerson { owner, reason },
            None => default_outcome,
        };
        Ok(Brief {
            blocking,
            outcome,
            summary: decoded.summary,
            findings: brief_findings,
            open_questions: decoded.open_questions,
            renderable_keys,
        })
    }
}

fn build_brief_prompt(
    findings: &[BriefFinding<CodePrDomain>],
    changed_files: Option<&ChangedFilesArtifact>,
    docs: Option<&DocsBundleArtifact>,
    verification: &VerificationStatus,
    blocking: bool,
    outcome: &PrOutcome,
) -> String {
    let mut out = format!(
        "Outcome: {outcome:?}\nBlocking: {blocking}\n\
         Never describe non-blocking findings as \"blocking\" when Blocking is false.\n"
    );
    if changed_files.is_some_and(|cf| cf.files.len() >= LARGE_PR_CHANGED_FILES_THRESHOLD) {
        out.push_str(
            "Include a 1-sentence recommended starting order for the reviewer based on the highest-impact changed files.\n",
        );
    }
    let is_fallback = matches!(
        verification,
        VerificationStatus::FallbackPreservedRaw { .. }
    );
    if let VerificationStatus::FallbackPreservedRaw { reason, raw_count } = verification {
        let _ = writeln!(
            out,
            "Verification fallback: skeptic verification failed and preserved {raw_count} unverified raw finding(s) ({reason})."
        );
    }
    if let Some(cf) = changed_files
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
    if let Some(bundle) = docs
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
    let mut visible = 0usize;
    for bf in findings
        .iter()
        .filter(|bf| matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block))
    {
        visible += 1;
        let loc = bf.finding.anchor.as_ref().map_or_else(
            || "unanchored".to_owned(),
            |a| format!("{}:{}..={}", a.path, a.start_line, a.end_line),
        );
        let _ = writeln!(
            out,
            "- [{:?}][{:?}][weight={}] {} ({loc}): {} — {}",
            bf.effective_mode,
            bf.finding.ext.severity,
            bf.weight_bps,
            bf.finding.rule_id,
            bf.finding.title,
            bf.finding.summary
        );
    }
    if visible == 0 {
        out.push_str("- (none)\n");
    }
    out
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
        let small_prompt = build_brief_prompt(
            &[],
            Some(&small),
            None,
            &VerificationStatus::NotRun,
            false,
            &PrOutcome::AuthorFix,
        );
        assert!(small_prompt.contains("Blocking: false\n"));
        assert!(small_prompt.contains("Never describe non-blocking findings as \"blocking\""));
        assert!(!small_prompt.contains("recommended starting order"));

        let large = changed_files_with(15);
        let large_prompt = build_brief_prompt(
            &[],
            Some(&large),
            None,
            &VerificationStatus::NotRun,
            true,
            &PrOutcome::AuthorFix,
        );
        assert!(large_prompt.contains("Blocking: true\n"));
        assert!(large_prompt.contains("recommended starting order"));
    }
}
