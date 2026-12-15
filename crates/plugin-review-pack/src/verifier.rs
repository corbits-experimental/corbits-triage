//! Skeptic verifier backend with deterministic 25-line source excerpt pre-loading,
//! optional sandboxed shell reproduction, and a bounded 1-turn JSON-repair retry.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::CodeAnchor;
#[cfg(feature = "native")]
use triage_git::git::{DEFAULT_MAX_OUTPUT_BYTES, git_show_bounded, read_line_window_bounded};
use triage_llm::agent::{AgentLoopConfig, decode_or_repair_json, run_shell_agent_loop};
use triage_llm::client::{ChatMessage, ChatRequest, LlmClient, ReasoningEffort};
use triage_proto::artifact::ContextScope;
use triage_proto::builtin::verifier::{
    FindingVerdict, VerifierBackend, VerifierDecision, VerifierError,
};
use triage_proto::domain::Finding;
use triage_proto::isolation::Isolation;
use triage_proto::keys::Fingerprint;
use triage_proto::stages::ReadOnlyContext;

use crate::SYSTEM_BASE_PROMPT;
use crate::sections::build_full_system_prompt;

#[cfg(not(feature = "native"))]
const DEFAULT_MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

/// Default line radius pre-loaded around every cited finding anchor (`+/- 25` lines).
pub const VERIFIER_EXCERPT_RADIUS: u32 = 25;
/// Default steering nudge interval for shell-enabled verifier runs.
pub const VERIFIER_STEER_EVERY_TURNS: usize = 6;

const VERIFIER_TASK_INSTRUCTIONS_NO_TOOLS: &str = "\
### Skeptic Verifier Task
You are now acting as the Triage Skeptic Verifier.
Verify every candidate finding below against the shared diff, linked context documents, and pre-loaded source excerpts.
Keep every code-evidenced finding by default. Dismiss a finding ONLY when one of these four gates is proved:
1. Concrete code, runtime, diff, or linked-spec counter-evidence disproves the claim.
2. The code path is unreachable or the caller trigger is impossible under existing types, schemas, or guards.
3. It is a purely speculative or cosmetic nitpick, or defensive boilerplate around impossible states, with no concrete failure mode, violated requirement, or concrete simplicity/busywork burden.
4. It is an exact duplicate of a stronger kept finding (keep the strongest copy and dismiss duplicates with reason \"Duplicate of #<kept-id>: <same defect>\").
Override the analyzer JSON schema above and return strict JSON covering every candidate id exactly once:
{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"|\"dismiss\",\"reason\":\"<required when dismiss>\"}]}";

const VERIFIER_TASK_INSTRUCTIONS_WITH_SHELL: &str = "\
### Skeptic Verifier Task
You are now acting as the Triage Skeptic Verifier.
Verify every candidate finding below against the shared diff, linked context documents, pre-loaded source excerpts, and the full read-only repository checkout in your workspace.
Keep every code-evidenced finding by default. When a candidate depends on callers, definitions, schemas, or runtime behavior outside the pre-loaded excerpt, inspect workspace files or run a concise read-only reproduction command via `shell` (`python3 -c` or the repository's native runtime such as `node -e`, `bun -e`, `pytest`, or `cargo test`) and cite the observed output.
Dismiss a finding ONLY when one of these four gates is proved:
1. Concrete code, runtime, diff, or linked-spec counter-evidence disproves the claim.
2. The code path is unreachable or the caller trigger is impossible under existing types, schemas, or guards.
3. It is a purely speculative or cosmetic nitpick, or defensive boilerplate around impossible states, with no concrete failure mode, violated requirement, or concrete simplicity/busywork burden.
4. It is an exact duplicate of a stronger kept finding (keep the strongest copy and dismiss duplicates with reason \"Duplicate of #<kept-id>: <same defect>\").
Batch related checks, override the analyzer JSON schema above, and return strict JSON covering every candidate id exactly once as soon as every candidate is verified:
{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"|\"dismiss\",\"reason\":\"<required when dismiss>\"}]}";

/// LLM-backed [`VerifierBackend`] paired with L0's [`triage_proto::builtin::verifier::SkepticVerifierPostHook`].
#[derive(Debug, Clone)]
pub struct LlmSkepticVerifierBackend {
    client: Arc<dyn LlmClient>,
    isolation: Option<Arc<dyn Isolation>>,
    agent_config: AgentLoopConfig,
    system_base: String,
    excerpt_radius: u32,
    max_file_bytes: usize,
}

impl LlmSkepticVerifierBackend {
    /// Creates an [`LlmSkepticVerifierBackend`] using `client` and `model`.
    #[must_use]
    pub fn new(client: Arc<dyn LlmClient>, model: impl Into<String>) -> Self {
        let mut agent_config = AgentLoopConfig::new(model);
        agent_config.steer_every_turns = Some(VERIFIER_STEER_EVERY_TURNS);
        Self::from_agent_config(client, agent_config)
    }

    /// Creates an [`LlmSkepticVerifierBackend`] using `client` and an explicit [`AgentLoopConfig`].
    #[must_use]
    pub fn from_agent_config(client: Arc<dyn LlmClient>, agent_config: AgentLoopConfig) -> Self {
        Self {
            client,
            isolation: None,
            agent_config,
            system_base: SYSTEM_BASE_PROMPT.to_owned(),
            excerpt_radius: VERIFIER_EXCERPT_RADIUS,
            max_file_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }

    #[must_use]
    pub fn with_system_base(mut self, system_base: impl Into<String>) -> Self {
        self.system_base = system_base.into();
        self
    }

    #[must_use]
    pub fn with_isolation(mut self, isolation: Arc<dyn Isolation>) -> Self {
        self.isolation = Some(isolation);
        self
    }

    #[must_use]
    pub fn with_agent_config(mut self, config: AgentLoopConfig) -> Self {
        self.agent_config = config;
        self
    }

    #[must_use]
    pub const fn with_temperature_milli(mut self, temperature_milli: u16) -> Self {
        self.agent_config.temperature_milli = temperature_milli;
        self
    }

    #[must_use]
    pub const fn with_max_output_tokens(mut self, max_output_tokens: Option<u32>) -> Self {
        self.agent_config.max_output_tokens = max_output_tokens;
        self
    }

    #[must_use]
    pub const fn with_excerpt_radius(mut self, radius: u32) -> Self {
        self.excerpt_radius = radius;
        self
    }

    #[must_use]
    pub const fn with_max_file_bytes(mut self, max_file_bytes: usize) -> Self {
        self.max_file_bytes = max_file_bytes;
        self
    }

    #[must_use]
    pub const fn with_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.agent_config.reasoning_effort = effort;
        self
    }

    #[must_use]
    pub const fn with_routine_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.agent_config.routine_reasoning_effort = effort;
        self
    }
}

fn unique_candidates(findings: &[Finding<CodePrDomain>]) -> Vec<(usize, &Finding<CodePrDomain>)> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(findings.len());
    for f in findings {
        if seen.insert(&f.fingerprint) {
            out.push((out.len().saturating_add(1), f));
        }
    }
    out
}

#[cfg(feature = "native")]
fn extract_line_window(content: &str, anchor: &CodeAnchor, radius: u32) -> Result<String, String> {
    if anchor.start_line == 0 || anchor.end_line < anchor.start_line {
        return Err(format!(
            "invalid line range {}..={} (must be 1-based with start <= end)",
            anchor.start_line, anchor.end_line
        ));
    }
    let win_start = anchor.start_line.saturating_sub(radius).max(1);
    let win_end = anchor.end_line.saturating_add(radius);
    let excerpt: Vec<String> = content
        .lines()
        .enumerate()
        .map(|(idx, line)| {
            (
                u32::try_from(idx).unwrap_or(u32::MAX).saturating_add(1),
                line,
            )
        })
        .take_while(|(line_no, _)| *line_no <= win_end)
        .filter(|(line_no, _)| *line_no >= win_start)
        .map(|(line_no, line)| format!("{line_no}: {line}"))
        .collect();
    Ok(excerpt.join("\n"))
}

#[cfg(feature = "native")]
fn read_verifier_excerpt(
    repo_root: &Path,
    head_ref: Option<&str>,
    anchor: &CodeAnchor,
    radius: u32,
    max_file_bytes: usize,
) -> Result<String, String> {
    // Prefer git object at head_ref so detached or historical reviews never read stale working-tree lines.
    if let Some(rev) = head_ref
        && !rev.trim().is_empty()
        && let Ok(blob) = git_show_bounded(repo_root, rev, &anchor.path, max_file_bytes)
    {
        return extract_line_window(&blob, anchor, radius);
    }
    read_line_window_bounded(repo_root, anchor, radius, max_file_bytes)
        .map_err(|err| err.to_string())
}

#[cfg(not(feature = "native"))]
fn read_verifier_excerpt(
    _repo_root: &Path,
    _head_ref: Option<&str>,
    _anchor: &CodeAnchor,
    _radius: u32,
    _max_file_bytes: usize,
) -> Result<String, String> {
    Err("local source excerpts require the 'native' feature".to_owned())
}

/// Pre-loads deterministic line-numbered source excerpts for every unique candidate finding,
/// labeled with 1-based numeric IDs (`Candidate #1`, `Candidate #2`, ...).
#[must_use]
pub fn build_verifier_evidence_pack(
    repo_root: &Path,
    findings: &[Finding<CodePrDomain>],
    radius: u32,
    max_file_bytes: usize,
) -> String {
    let candidates = unique_candidates(findings);
    render_verifier_evidence_pack(repo_root, None, &candidates, radius, max_file_bytes)
}

fn render_verifier_evidence_pack(
    repo_root: &Path,
    head_ref: Option<&str>,
    candidates: &[(usize, &Finding<CodePrDomain>)],
    radius: u32,
    max_file_bytes: usize,
) -> String {
    let mut out = String::with_capacity(candidates.len().saturating_mul(512));
    out.push_str("# Candidate Findings & Pre-Loaded Source Excerpts\n");
    for &(id, f) in candidates {
        let _ = write!(
            out,
            "\n## Candidate #{id}\n- id: {id}\n- rule_id: {}\n- severity: {:?}\n\
             - confidence_bps: {}\n- title: {}\n- summary: {}\n",
            f.rule_id, f.ext.severity, f.confidence_bps, f.title, f.summary
        );
        if !f.ext.evidence.is_empty() {
            let _ = writeln!(out, "- evidence: {}", f.ext.evidence);
        }
        match &f.anchor {
            Some(anchor) => {
                let _ = writeln!(
                    out,
                    "- anchor: {}:{}..={}",
                    anchor.path, anchor.start_line, anchor.end_line
                );
                match read_verifier_excerpt(repo_root, head_ref, anchor, radius, max_file_bytes) {
                    Ok(excerpt) => {
                        let nl = if excerpt.ends_with('\n') { "" } else { "\n" };
                        let _ = write!(out, "```text\n{excerpt}{nl}```\n");
                    }
                    Err(err) => {
                        let _ = writeln!(out, "- excerpt_error: {err}");
                    }
                }
            }
            None => out.push_str("- anchor: (unanchored)\n"),
        }
    }
    out
}

impl VerifierBackend<CodePrDomain> for LlmSkepticVerifierBackend {
    fn verify(
        &self,
        findings: &[Finding<CodePrDomain>],
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        let candidates = unique_candidates(findings);
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let reader = ctx.view(ContextScope::Full);
        let system_prompt = if let Ok(diff) = reader.get_required::<DiffArtifact>() {
            build_full_system_prompt(&self.system_base, &diff.payload, reader).map_err(|err| {
                VerifierError::new(format!("failed to build verifier context: {err}"))
            })?
        } else {
            self.system_base.clone()
        };
        let evidence_pack = render_verifier_evidence_pack(
            &ctx.review().repo_root,
            Some(ctx.review().head_ref.as_str()),
            &candidates,
            self.excerpt_radius,
            self.max_file_bytes,
        );
        let task_instructions = if self.isolation.is_some() {
            VERIFIER_TASK_INSTRUCTIONS_WITH_SHELL
        } else {
            VERIFIER_TASK_INSTRUCTIONS_NO_TOOLS
        };
        let user_prompt = format!("{task_instructions}\n\n{evidence_pack}");
        let (messages, raw_content) = if let Some(isolation) = &self.isolation {
            let run = run_shell_agent_loop(
                self.client.as_ref(),
                isolation.as_ref(),
                &system_prompt,
                &user_prompt,
                &self.agent_config,
            )
            .map_err(|err| VerifierError::new(format!("verifier agent loop failed: {err}")))?;
            (run.messages, run.content)
        } else {
            let messages = vec![
                ChatMessage::system(system_prompt),
                ChatMessage::user(user_prompt),
            ];
            let resp = self
                .client
                .complete(&ChatRequest {
                    model: self.agent_config.model.clone(),
                    messages: messages.clone(),
                    temperature_milli: self.agent_config.temperature_milli,
                    max_output_tokens: self.agent_config.max_output_tokens,
                    json_mode: true,
                    enable_shell_tool: false,
                    reasoning_effort: self.agent_config.reasoning_effort,
                })
                .map_err(|err| VerifierError::new(format!("verifier LLM request failed: {err}")))?;
            (messages, resp.content)
        };

        let schema_hint = format!(
            "{{\"verdicts\":[{{\"id\":1,\"decision\":\"keep\"|\"dismiss\",\"reason\":\"<required when dismiss>\"}}]}} \
             (every candidate id 1..={} must appear exactly once)",
            candidates.len()
        );
        let (verdicts, _) = decode_or_repair_json(
            self.client.as_ref(),
            &messages,
            &raw_content,
            &self.agent_config,
            &schema_hint,
            |raw| decode_and_validate_verdicts(raw, &candidates),
        )
        .map_err(|err| VerifierError::new(err.to_string()))?;
        Ok(verdicts)
    }
}

#[derive(Deserialize)]
struct RawVerdicts {
    verdicts: Vec<RawVerdict>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CandidateIdField {
    Int(u64),
    Str(String),
}

#[derive(Deserialize)]
struct RawVerdict {
    id: Option<CandidateIdField>,
    fingerprint: Option<String>,
    decision: String,
    reason: Option<String>,
}

fn decode_and_validate_verdicts(
    raw: &str,
    candidates: &[(usize, &Finding<CodePrDomain>)],
) -> Result<Vec<FindingVerdict>, String> {
    let wire: RawVerdicts = serde_json::from_str(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    let mut verdicts = Vec::with_capacity(wire.verdicts.len());
    for item in wire.verdicts {
        let fingerprint = resolve_fingerprint(item.id, item.fingerprint.as_deref(), candidates)?;
        let decision = if item.decision.eq_ignore_ascii_case("keep") {
            VerifierDecision::Keep
        } else if item.decision.eq_ignore_ascii_case("dismiss") {
            VerifierDecision::Dismiss {
                reason: item.reason.unwrap_or_default(),
            }
        } else {
            return Err(format!(
                "unknown verdict decision '{}'; expected 'keep' or 'dismiss'",
                item.decision
            ));
        };
        verdicts.push(FindingVerdict {
            fingerprint,
            decision,
        });
    }
    validate_verdict_coverage(&verdicts, candidates)?;
    Ok(verdicts)
}

fn resolve_fingerprint(
    id: Option<CandidateIdField>,
    fingerprint: Option<&str>,
    candidates: &[(usize, &Finding<CodePrDomain>)],
) -> Result<Fingerprint, String> {
    if let Some(field) = id {
        let ordinal = match field {
            CandidateIdField::Int(n) => {
                usize::try_from(n).map_err(|_| format!("candidate id out of range: {n}"))?
            }
            CandidateIdField::Str(s) => s
                .trim()
                .strip_prefix('#')
                .unwrap_or(s.trim())
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid candidate id '{s}'"))?,
        };
        let (_, finding) = ordinal
            .checked_sub(1)
            .and_then(|idx| candidates.get(idx))
            .ok_or_else(|| {
                format!(
                    "unknown candidate id #{ordinal}; expected 1..={}",
                    candidates.len()
                )
            })?;
        return Ok(finding.fingerprint.clone());
    }
    if let Some(fp) = fingerprint {
        return Fingerprint::parse(fp).map_err(|e| format!("malformed verdict fingerprint: {e}"));
    }
    Err("verdict missing 'id'".to_owned())
}

fn validate_verdict_coverage(
    verdicts: &[FindingVerdict],
    candidates: &[(usize, &Finding<CodePrDomain>)],
) -> Result<(), String> {
    let expected: BTreeMap<&Fingerprint, usize> = candidates
        .iter()
        .map(|(id, f)| (&f.fingerprint, *id))
        .collect();
    let (mut seen, mut unknown, mut duplicate, mut blank_dismiss) =
        (BTreeSet::new(), Vec::new(), Vec::new(), Vec::new());
    for v in verdicts {
        let Some(&id) = expected.get(&v.fingerprint) else {
            unknown.push(v.fingerprint.as_str().to_owned());
            continue;
        };
        if !seen.insert(&v.fingerprint) {
            duplicate.push(format!("#{id}"));
        }
        if let VerifierDecision::Dismiss { reason } = &v.decision
            && reason.trim().is_empty()
        {
            blank_dismiss.push(format!("#{id}"));
        }
    }
    let missing: Vec<String> = candidates
        .iter()
        .filter(|(_, f)| !seen.contains(&f.fingerprint))
        .map(|(id, _)| format!("#{id}"))
        .collect();
    let mut problems = Vec::new();
    for (label, list) in [
        ("missing candidate id(s)", missing),
        ("unknown fingerprint(s)", unknown),
        ("duplicate candidate id(s)", duplicate),
        ("blank dismissal reason for candidate id(s)", blank_dismiss),
    ] {
        if !list.is_empty() {
            problems.push(format!("{label}: {}", list.join(", ")));
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("; "))
    }
}
