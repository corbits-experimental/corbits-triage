//! Skeptic verifier backend with deterministic 25-line source excerpt pre-loading,
//! optional sandboxed shell reproduction, and a bounded 1-turn JSON-repair retry.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::{CodeAnchor, PrSignalKind};
#[cfg(feature = "native")]
use triage_git::extract_line_window;
#[cfg(feature = "native")]
use triage_git::git::{
    DEFAULT_MAX_OUTPUT_BYTES, git_resolve_diff_base, git_show_bounded, read_line_window_bounded,
};
use triage_llm::agent::{AgentLoopConfig, decode_or_repair_json, run_shell_agent_loop};
use triage_llm::client::{ChatMessage, ChatRequest, LlmClient, ReasoningEffort};
use triage_llm::json::is_empty_sse_stream_error;
use triage_proto::artifact::ContextScope;
use triage_proto::builtin::verifier::{
    FindingVerdict, VerifierBackend, VerifierDecision, VerifierError,
};
use triage_proto::domain::Finding;
use triage_proto::isolation::Isolation;
use triage_proto::keys::Fingerprint;
use triage_proto::stages::ReadOnlyContext;

use crate::SYSTEM_BASE_PROMPT;
use crate::response::normalize_anchor_path;
use crate::sections::build_full_system_prompt;

#[cfg(not(feature = "native"))]
const DEFAULT_MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

/// Default line radius pre-loaded around every cited finding anchor (`+/- 25` lines).
pub const VERIFIER_EXCERPT_RADIUS: u32 = 25;

const VERIFIER_OUTPUT_SCHEMA: &str = "{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"|\"dismiss\",\"reason\":\"<required when dismiss>\"}]}";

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

#[cfg_attr(not(feature = "native"), allow(dead_code))]
#[derive(Clone, Copy)]
struct ExcerptSource<'a> {
    repo_root: &'a Path,
    head_ref: Option<&'a str>,
    base_ref: Option<&'a str>,
    radius: u32,
    max_file_bytes: usize,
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

impl LlmSkepticVerifierBackend {
    /// Creates an [`LlmSkepticVerifierBackend`] using `client` and `model`.
    #[must_use]
    pub fn new(client: Arc<dyn LlmClient>, model: impl Into<String>) -> Self {
        Self::from_agent_config(client, AgentLoopConfig::new(model))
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

fn verifier_shell_guidance(with_shell: bool) -> &'static str {
    if with_shell {
        "When a candidate depends on callers, definitions, interfaces, schemas, or runtime behavior outside the 25-line excerpt, inspect the full workspace files or run a concise read-only reproduction command via `shell` (`python3 -c`, `node -e`, `bun -e`, `pytest`, or `cargo test`; direct any caches or build output to `/tmp`) and cite the observed output.\n"
    } else {
        ""
    }
}

fn verifier_closing(with_shell: bool) -> &'static str {
    if with_shell {
        "Batch related checks and return strict JSON covering every candidate id exactly once as soon as every candidate is verified:"
    } else {
        "Return strict JSON covering every candidate id exactly once:"
    }
}

fn build_pass_a_instructions(with_shell: bool) -> String {
    let sources = if with_shell {
        "the pre-loaded source excerpts, shared diff, linked context documents, and the full read-only repository checkout in your workspace"
    } else {
        "the pre-loaded source excerpts, shared diff, and linked context documents"
    };
    let shell_guidance = verifier_shell_guidance(with_shell);
    let closing = verifier_closing(with_shell);

    format!(
        "### Skeptic Verifier Task\n\
         You are acting as the Triage Skeptic Verifier.\n\
         Verify every candidate finding below against {sources}.\n\
         Keep a finding when concrete code, diff, spec, or runtime evidence proves a realistic defect, intent drift, or product risk whose real-world impact justifies the fix complexity (`intent_drift` and `product_risk` findings do not require a runtime crash when verified against code, diff, or specs).\n\
         Keep verified defects on lines the pull request adds, rewrites, refactors, moves, or newly relies on, even if a similar bug also existed before; dismiss as pre-existing only when the buggy code is completely untouched and unrelated to the pull request's changes.\n\
         Never dismiss concrete SSRF, XSS, reachable nil or null dereferences, auth or permission gaps, or leaked or orphaned state solely because an admin configures the input, a background job might eventually clean it up, or current callers happen not to pass nil yet when the function signature or contract permits nullable input.\n\
         Dismiss a finding ONLY when:\n\
         1. Concrete evidence disproves the claim or proves the code path is impossible to reach, or the buggy code is completely untouched and unrelated to the pull request's changes.\n\
         2. It reports the exact same root cause in the same file or symbol as a stronger kept finding (keep the single strongest copy with the highest severity and most precise anchor and evidence, dismiss the duplicate with reason \"Duplicate of #<kept-id>: <same defect>\", never collapse distinct broken files into one coarse summary finding, and keep distinct root-cause mechanisms separate).\n\
         3. It is speculative noise, a vanishingly narrow millisecond timing race between rare actions (except security-critical TOCTOU races on single-use tokens, credentials, or auth state), an unavoidable cross-service transaction boundary, or defensive boilerplate whose fix adds more complexity than real-world risk.\n\
         Before claiming a standard-library, runtime, or framework API does not exist or fails at runtime, check the repository's pinned runtime and lockfiles (such as `.python-version`, `pyproject.toml`, `package.json`, `Gemfile.lock`, `go.mod`, `Cargo.toml`) rather than assuming the sandbox's installed interpreter version matches the repo.\n\
         Before keeping a missing-guard, missing-auth, or wrong-order claim, check the enclosing function and file-level guards (such as controller filters, early returns, or feature flags) outside the pre-loaded 25-line excerpt.\n\
         {shell_guidance}\
         {closing}\n\
         {VERIFIER_OUTPUT_SCHEMA}"
    )
}

fn build_pass_b_instructions(with_shell: bool, kept_pass_a: &[String]) -> String {
    let sources = if with_shell {
        "the pre-loaded source excerpts, shared diff, and the full read-only repository checkout in your workspace"
    } else {
        "the pre-loaded source excerpts and shared diff"
    };
    let shell_guidance = verifier_shell_guidance(with_shell);
    let closing = verifier_closing(with_shell);
    let kept_block = if kept_pass_a.is_empty() {
        String::new()
    } else {
        let mut s = String::from(
            "Already kept Pass A findings (read-only; dismiss a `churn_bloat` candidate only when it duplicates the exact same defect already kept below, using reason \"Overlaps kept core finding: <title>\", and keep distinct high-risk churn or maintenance drag even when it touches the same file):\n",
        );
        for item in kept_pass_a {
            let _ = writeln!(s, "- {item}");
        }
        s
    };

    format!(
        "### Skeptic Verifier Task (Churn & Bloat Pass)\n\
         You are acting as the Triage Skeptic Verifier reviewing `churn_bloat` candidates.\n\
         Verify each candidate on disk against {sources} and keep material maintenance drag (dead production exports or modules, verbatim multi-line duplicate logic, test-only production hooks, or unrequested scaffolding), including distinct high-risk churn or maintenance drag that touches the same file as a kept Pass A defect.\n\
         {kept_block}\
         Dismiss a candidate when it is disproved on disk, duplicates the exact same defect already kept in Pass A (reason \"Overlaps kept core finding: <title>\"), duplicates a stronger kept churn candidate in this pass (reason \"Duplicate of #<kept-id>: <same issue>\"), or is minor constant repetition, unused imports or test requires, small style refactors, or subjective nitpicking.\n\
         {shell_guidance}\
         {closing}\n\
         {VERIFIER_OUTPUT_SCHEMA}"
    )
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

type CandidateList<'a> = Vec<(usize, &'a Finding<CodePrDomain>)>;

fn partition_candidates(
    findings: &[Finding<CodePrDomain>],
) -> (CandidateList<'_>, CandidateList<'_>) {
    let mut seen = BTreeSet::new();
    let mut core = Vec::new();
    let mut churn = Vec::new();
    for f in findings {
        if !seen.insert(&f.fingerprint) {
            continue;
        }
        if f.ext.kind == PrSignalKind::ChurnBloat {
            churn.push((churn.len().saturating_add(1), f));
        } else {
            core.push((core.len().saturating_add(1), f));
        }
    }
    (core, churn)
}

fn format_kept_core_findings(
    core_candidates: &[(usize, &Finding<CodePrDomain>)],
    verdicts: &[FindingVerdict],
) -> Vec<String> {
    let kept_fps: BTreeSet<&Fingerprint> = verdicts
        .iter()
        .filter(|v| matches!(v.decision, VerifierDecision::Keep))
        .map(|v| &v.fingerprint)
        .collect();
    core_candidates
        .iter()
        .filter(|(_, f)| kept_fps.contains(&f.fingerprint))
        .map(|(_, f)| {
            let loc = f.anchor.as_ref().map_or_else(
                || "unanchored".to_owned(),
                |a| format!("{}:{}", a.path, a.start_line),
            );
            format!("[{}] {loc} {}", f.ext.severity.as_str(), f.title)
        })
        .collect()
}

#[cfg(feature = "native")]
fn read_verifier_excerpt(
    source: &ExcerptSource<'_>,
    anchor: &CodeAnchor,
) -> Result<String, String> {
    let normalized_anchor = CodeAnchor {
        path: normalize_anchor_path(&anchor.path).to_owned(),
        start_line: anchor.start_line,
        end_line: anchor.end_line,
    };
    // Read git object at head_ref (falling back to base_ref for deleted files) without falling back to disk so historical reviews never leak stale working-tree lines.
    if let Some(rev) = source.head_ref.map(str::trim).filter(|rev| !rev.is_empty()) {
        let primary = git_show_bounded(
            source.repo_root,
            rev,
            &normalized_anchor.path,
            source.max_file_bytes,
        )
        .and_then(|blob| extract_line_window(&blob, &normalized_anchor, source.radius));
        if primary.is_ok() {
            return primary.map_err(|err| err.to_string());
        }
        if let Some(base) = source
            .base_ref
            .map(str::trim)
            .filter(|b| !b.is_empty() && *b != rev)
            && let Ok(excerpt) = git_show_bounded(
                source.repo_root,
                base,
                &normalized_anchor.path,
                source.max_file_bytes,
            )
            .and_then(|blob| extract_line_window(&blob, &normalized_anchor, source.radius))
        {
            return Ok(excerpt);
        }
        return primary.map_err(|err| err.to_string());
    }
    read_line_window_bounded(
        source.repo_root,
        &normalized_anchor,
        source.radius,
        source.max_file_bytes,
    )
    .map_err(|err| err.to_string())
}

#[cfg(not(feature = "native"))]
fn read_verifier_excerpt(
    _source: &ExcerptSource<'_>,
    _anchor: &CodeAnchor,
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
    let source = ExcerptSource {
        repo_root,
        head_ref: None,
        base_ref: None,
        radius,
        max_file_bytes,
    };
    render_verifier_evidence_pack(&source, &candidates)
}

fn markdown_code_fence(body: &str) -> String {
    let mut max_run = 0usize;
    let mut current = 0usize;
    for ch in body.chars() {
        if ch == '`' {
            current = current.saturating_add(1);
            max_run = max_run.max(current);
        } else {
            current = 0;
        }
    }
    "`".repeat(max_run.saturating_add(1).max(3))
}

fn render_verifier_evidence_pack(
    source: &ExcerptSource<'_>,
    candidates: &[(usize, &Finding<CodePrDomain>)],
) -> String {
    let mut out = String::with_capacity(candidates.len().saturating_mul(512));
    out.push_str("# Candidate Findings & Pre-Loaded Source Excerpts\n");
    for &(id, f) in candidates {
        let _ = write!(
            out,
            "\n## Candidate #{id}\n- id: {id}\n- kind: {}\n- rule_id: {}\n- severity: {:?}\n\
             - confidence_bps: {}\n- title: {}\n- summary: {}\n",
            f.ext.kind.as_str(),
            f.rule_id,
            f.ext.severity,
            f.confidence_bps,
            f.title,
            f.summary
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
                match read_verifier_excerpt(source, anchor) {
                    Ok(excerpt) => {
                        let fence = markdown_code_fence(&excerpt);
                        let nl = if excerpt.ends_with('\n') { "" } else { "\n" };
                        let _ = write!(out, "{fence}text\n{excerpt}{nl}{fence}\n");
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

impl LlmSkepticVerifierBackend {
    fn run_pass(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        candidates: &[(usize, &Finding<CodePrDomain>)],
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        let (messages, raw_content) = if let Some(isolation) = &self.isolation {
            let run = run_shell_agent_loop(
                self.client.as_ref(),
                isolation.as_ref(),
                system_prompt,
                user_prompt,
                &self.agent_config,
            )
            .map_err(|err| VerifierError::new(format!("verifier agent loop failed: {err}")))?;
            (run.messages, run.content)
        } else {
            let messages = vec![
                ChatMessage::system(system_prompt.to_owned()),
                ChatMessage::user(user_prompt.to_owned()),
            ];
            let content = match self.client.complete(&ChatRequest {
                model: self.agent_config.model.clone(),
                messages: messages.clone(),
                temperature_milli: self.agent_config.temperature_milli,
                max_output_tokens: self.agent_config.max_output_tokens,
                json_mode: true,
                enable_shell_tool: false,
                reasoning_effort: self.agent_config.reasoning_effort,
            }) {
                Ok(resp) => resp.content,
                Err(err) if is_empty_sse_stream_error(&err) => String::new(),
                Err(err) => {
                    return Err(VerifierError::new(format!(
                        "verifier LLM request failed: {err}"
                    )));
                }
            };
            (messages, content)
        };

        let schema_hint = format!(
            "{VERIFIER_OUTPUT_SCHEMA} (every candidate id 1..={} must appear exactly once)",
            candidates.len()
        );
        let (verdicts, _) = decode_or_repair_json(
            self.client.as_ref(),
            &messages,
            &raw_content,
            &self.agent_config,
            &schema_hint,
            |raw| decode_and_validate_verdicts(raw, candidates),
        )
        .map_err(|err| VerifierError::new(err.to_string()))?;
        Ok(verdicts)
    }
}

impl VerifierBackend<CodePrDomain> for LlmSkepticVerifierBackend {
    fn verify(
        &self,
        findings: &[Finding<CodePrDomain>],
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        let (core_candidates, churn_candidates) = partition_candidates(findings);
        if core_candidates.is_empty() && churn_candidates.is_empty() {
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
        #[cfg(feature = "native")]
        let resolved_base = git_resolve_diff_base(
            &ctx.review().repo_root,
            &ctx.review().base_ref,
            &ctx.review().head_ref,
        );
        #[cfg(not(feature = "native"))]
        let resolved_base = ctx.review().base_ref.clone();
        let source = ExcerptSource {
            repo_root: &ctx.review().repo_root,
            head_ref: Some(ctx.review().head_ref.as_str()),
            base_ref: Some(resolved_base.as_str()),
            radius: self.excerpt_radius,
            max_file_bytes: self.max_file_bytes,
        };
        let with_shell = self.isolation.is_some();
        let mut all_verdicts =
            Vec::with_capacity(core_candidates.len().saturating_add(churn_candidates.len()));
        let mut kept_pass_a = Vec::new();

        if !core_candidates.is_empty() {
            let evidence = render_verifier_evidence_pack(&source, &core_candidates);
            let prompt = format!("{}\n\n{evidence}", build_pass_a_instructions(with_shell));
            let pass_a = self.run_pass(&system_prompt, &prompt, &core_candidates)?;
            kept_pass_a = format_kept_core_findings(&core_candidates, &pass_a);
            all_verdicts.extend(pass_a);
        }

        if !churn_candidates.is_empty() {
            let evidence = render_verifier_evidence_pack(&source, &churn_candidates);
            let prompt = format!(
                "{}\n\n{evidence}",
                build_pass_b_instructions(with_shell, &kept_pass_a)
            );
            let pass_b = self.run_pass(&system_prompt, &prompt, &churn_candidates)?;
            all_verdicts.extend(pass_b);
        }

        Ok(all_verdicts)
    }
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

#[cfg(all(test, feature = "native"))]
mod tests {
    use std::fs;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn run_test_git(root: &Path, args: &[&str]) -> Result<String, Box<dyn std::error::Error>> {
        let out = Command::new("git")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .arg("-C")
            .arg(root)
            .args(args)
            .output()?;
        if !out.status.success() {
            return Err(format!(
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            )
            .into());
        }
        Ok(String::from_utf8(out.stdout)?.trim().to_owned())
    }

    #[test]
    fn read_verifier_excerpt_errors_instead_of_reading_working_tree_when_missing_at_head_ref()
    -> Result<(), Box<dyn std::error::Error>> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = std::env::temp_dir().join(format!(
            "triage-verifier-head-ref-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(root.join("src"))?;

        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            run_test_git(&root, &["init"])?;
            run_test_git(&root, &["config", "user.name", "Triage Test"])?;
            run_test_git(&root, &["config", "user.email", "triage@example.com"])?;
            fs::write(root.join("src/tracked.rs"), "pub fn tracked() {}\n")?;
            fs::write(root.join("src/deleted.rs"), "pub fn removed_fn() {}\n")?;
            run_test_git(&root, &["add", "-A"])?;
            run_test_git(&root, &["commit", "-m", "initial"])?;
            let base_sha = run_test_git(&root, &["rev-parse", "HEAD"])?;

            fs::remove_file(root.join("src/deleted.rs"))?;
            run_test_git(&root, &["add", "-A"])?;
            run_test_git(&root, &["commit", "-m", "delete file"])?;
            let head_sha = run_test_git(&root, &["rev-parse", "HEAD"])?;

            let git_source = ExcerptSource {
                repo_root: &root,
                head_ref: Some(&head_sha),
                base_ref: Some(&base_sha),
                radius: 5,
                max_file_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            };
            let disk_source = ExcerptSource {
                repo_root: &root,
                head_ref: None,
                base_ref: None,
                radius: 5,
                max_file_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            };

            // Deleted file absent at head_ref falls back cleanly to base_ref.
            let deleted_anchor = CodeAnchor::single_line("src/deleted.rs", 1);
            let deleted_excerpt = read_verifier_excerpt(&git_source, &deleted_anchor)?;
            assert_eq!(deleted_excerpt, "1: pub fn removed_fn() {}");

            // Exists on disk in working tree, but NOT in committed head_ref or base_ref.
            fs::write(root.join("src/untracked.rs"), "pub fn stale_disk() {}\n")?;
            let anchor = CodeAnchor::single_line("src/untracked.rs", 1);

            let with_head_ref = read_verifier_excerpt(&git_source, &anchor);
            assert!(
                with_head_ref.is_err(),
                "expected error when file is absent at head_ref and base_ref, got {with_head_ref:?}"
            );

            let without_head_ref = read_verifier_excerpt(&disk_source, &anchor)?;
            assert_eq!(without_head_ref, "1: pub fn stale_disk() {}");

            // Leading whitespace and repeated `./` normalize cleanly while absolute and `..` paths fail closed.
            let dot_slash = CodeAnchor::single_line("  ././src/tracked.rs  ", 1);
            let tracked_excerpt = read_verifier_excerpt(&git_source, &dot_slash)?;
            assert_eq!(tracked_excerpt, "1: pub fn tracked() {}");

            for unsafe_path in ["/etc/passwd", "  /etc/passwd  ", "../escape.rs"] {
                let bad = CodeAnchor::single_line(unsafe_path, 1);
                assert!(
                    read_verifier_excerpt(&git_source, &bad).is_err(),
                    "unsafe path '{unsafe_path}' must be rejected at head_ref"
                );
                assert!(
                    read_verifier_excerpt(&disk_source, &bad).is_err(),
                    "unsafe path '{unsafe_path}' must be rejected on working tree"
                );
            }
            assert_eq!(markdown_code_fence("plain code"), "```");
            assert_eq!(
                markdown_code_fence("/// ```rust\nfn x() {}\n/// ```"),
                "````"
            );
            Ok(())
        })();

        let _ = fs::remove_dir_all(&root);
        result
    }

    fn make_verifier_finding(
        rule: &str,
        kind: PrSignalKind,
        severity: triage_git::domain::PrSeverity,
        anchor: Option<CodeAnchor>,
        title: &str,
    ) -> Result<Finding<CodePrDomain>, Box<dyn std::error::Error>> {
        use triage_git::domain::PrFindingExt;
        use triage_proto::keys::RuleId;

        let rule_id = RuleId::parse(rule)?;
        let loc = anchor
            .as_ref()
            .map_or_else(|| "0".to_owned(), |a| a.start_line.to_string());
        let path = anchor.as_ref().map_or("src/lib.rs", |a| a.path.as_str());
        Ok(Finding {
            fingerprint: Fingerprint::derive(&rule_id, path, &loc),
            rule_id,
            title: title.to_owned(),
            summary: format!("detail for {title}"),
            anchor,
            confidence_bps: 9_000,
            ext: PrFindingExt {
                kind,
                severity,
                evidence: "proof".to_owned(),
                fixes: Vec::new(),
            },
        })
    }

    fn make_verifier_ctx(
        run_id: &str,
    ) -> Result<ReadOnlyContext<CodePrDomain>, Box<dyn std::error::Error>> {
        use std::path::PathBuf;

        use triage_git::domain::PrReviewContext;
        use triage_proto::artifact::TypedBlobStore;
        use triage_proto::domain::{GateMode, Policy};
        use triage_proto::keys::{RevisionKey, RunId, SubjectKey};
        use triage_proto::stages::{ReviewPlan, RunMeta};

        let plan = ReviewPlan {
            run_id: RunId::parse(run_id)?,
            subject: SubjectKey::parse("github:acme/repo#7")?,
            revision: RevisionKey::parse("deadbeef")?,
            review: PrReviewContext {
                repo_root: PathBuf::from("."),
                base_ref: "main".to_owned(),
                head_ref: "HEAD".to_owned(),
                pr_title: "Auth update".to_owned(),
                pr_body: String::new(),
                linked_docs: Vec::new(),
                changed_paths_override: None,
                review_round: 1,
            },
        };
        let policy = Policy::<CodePrDomain>::new(GateMode::Active);
        Ok(ReadOnlyContext::new(
            RunMeta::from_plan(plan, policy.snapshot()),
            TypedBlobStore::new(),
        ))
    }

    #[test]
    fn verifier_runs_separate_pass_b_for_churn_with_shared_prefix_and_pass_a_kept_list()
    -> Result<(), Box<dyn std::error::Error>> {
        use triage_git::domain::PrSeverity;
        use triage_llm::client::{ChatResponse, MockLlmClient, TokenUsage};

        let defect = make_verifier_finding(
            "triage.review.logic/null-deref",
            PrSignalKind::Defect,
            PrSeverity::High,
            Some(CodeAnchor::single_line("src/auth.rs", 42)),
            "Missing token expiry check",
        )?;
        let drift = make_verifier_finding(
            "triage.review.intent/scope-drift",
            PrSignalKind::IntentDrift,
            PrSeverity::Medium,
            Some(CodeAnchor::single_line("src/cfg.rs", 10)),
            "Disproved drift",
        )?;
        let churn = make_verifier_finding(
            "triage.review.simplicity/dead-helper",
            PrSignalKind::ChurnBloat,
            PrSeverity::Low,
            Some(CodeAnchor::single_line("src/auth.rs", 88)),
            "Unused legacy helper",
        )?;
        let ctx = make_verifier_ctx("run-ver-passes")?;
        let client = Arc::new(MockLlmClient::new(vec![
            ChatResponse {
                content: "{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"},{\"id\":2,\"decision\":\"dismiss\",\"reason\":\"Spec permits default\"}]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
            ChatResponse {
                content: "{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"}]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]));
        let backend = LlmSkepticVerifierBackend::new(
            Arc::clone(&client) as Arc<dyn LlmClient>,
            "qwen3-coder",
        );
        let verdicts = backend.verify(&[defect.clone(), churn.clone(), drift.clone()], &ctx)?;
        assert_eq!(verdicts.len(), 3);

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 2);
        let core_req = recorded.first().ok_or("missing pass A request")?;
        let churn_req = recorded.get(1).ok_or("missing pass B request")?;
        assert_eq!(
            core_req.messages.first().map(|m| m.content.as_str()),
            churn_req.messages.first().map(|m| m.content.as_str())
        );
        let core_user = core_req
            .messages
            .get(1)
            .map(|m| m.content.as_str())
            .ok_or("missing pass A user prompt")?;
        let churn_user = churn_req
            .messages
            .get(1)
            .map(|m| m.content.as_str())
            .ok_or("missing pass B user prompt")?;
        assert!(core_user.contains("Missing token expiry check"));
        assert!(core_user.contains("Disproved drift"));
        assert!(!core_user.contains("Unused legacy helper"));
        assert!(churn_user.contains("Unused legacy helper"));
        assert!(churn_user.contains("- [high] src/auth.rs:42 Missing token expiry check"));
        assert!(!churn_user.contains("- #1 [high] src/auth.rs:42 Missing token expiry check"));
        assert!(!churn_user.contains("Disproved drift"));

        let by_fp: BTreeMap<&Fingerprint, &VerifierDecision> = verdicts
            .iter()
            .map(|v| (&v.fingerprint, &v.decision))
            .collect();
        assert_eq!(
            by_fp.get(&defect.fingerprint),
            Some(&&VerifierDecision::Keep)
        );
        assert_eq!(
            by_fp.get(&churn.fingerprint),
            Some(&&VerifierDecision::Keep)
        );
        assert!(matches!(
            by_fp.get(&drift.fingerprint),
            Some(VerifierDecision::Dismiss { .. })
        ));
        Ok(())
    }

    #[test]
    fn toolless_verifier_recovers_from_empty_reasoning_only_sse_stream()
    -> Result<(), Box<dyn std::error::Error>> {
        use triage_git::domain::PrSeverity;
        use triage_llm::client::{ChatResponse, MockLlmClient, TokenUsage};
        use triage_llm::error::LlmError;

        let finding = make_verifier_finding(
            "triage.review.logic/bug",
            PrSignalKind::Defect,
            PrSeverity::High,
            None,
            "Bug",
        )?;
        let ctx = make_verifier_ctx("run-ver-sse")?;
        let client = Arc::new(MockLlmClient::from_results(vec![
            Err(LlmError::json_parse(
                0,
                "SSE stream completed without content or tool_calls",
            )),
            Ok(ChatResponse {
                content: "{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"}]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            }),
        ]));
        let backend = LlmSkepticVerifierBackend::new(client, "qwen3-coder");
        let verdicts = backend.verify(&[finding], &ctx)?;
        assert_eq!(verdicts.len(), 1);
        assert!(matches!(
            verdicts.first().map(|v| &v.decision),
            Some(VerifierDecision::Keep)
        ));
        Ok(())
    }

    #[test]
    fn pass_a_instructions_encode_modified_code_no_soft_dismissal_and_distinct_file_dedup() {
        let with_shell = build_pass_a_instructions(true);
        let without_shell = build_pass_a_instructions(false);

        for prompt in [&with_shell, &without_shell] {
            assert!(prompt.contains(VERIFIER_OUTPUT_SCHEMA));
            assert!(prompt.contains("pre-existing"));
            assert!(prompt.contains("untouched"));
            assert!(prompt.contains("SSRF"));
            assert!(prompt.contains("Duplicate of #<kept-id>"));
            assert!(prompt.contains("distinct broken files"));
        }
        assert!(with_shell.contains("via `shell`"));
        assert!(!without_shell.contains("via `shell`"));
    }

    #[test]
    fn pass_b_instructions_keep_same_file_churn_and_render_pass_a_list_when_present() {
        let empty_kept = build_pass_b_instructions(false, &[]);
        assert!(empty_kept.contains(VERIFIER_OUTPUT_SCHEMA));
        assert!(!empty_kept.contains("Already kept Pass A findings"));
        assert!(empty_kept.contains("exact same defect"));
        assert!(empty_kept.contains("same file"));

        let with_kept = build_pass_b_instructions(
            true,
            &["[high] src/auth.rs:42 Missing token expiry check".to_owned()],
        );
        assert!(with_kept.contains("Already kept Pass A findings"));
        assert!(with_kept.contains("- [high] src/auth.rs:42 Missing token expiry check"));
        assert!(with_kept.contains("Overlaps kept core finding: <title>"));
        assert!(with_kept.contains("exact same defect"));
        assert!(with_kept.contains("via `shell`"));
    }
}
