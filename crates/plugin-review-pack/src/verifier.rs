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
use triage_proto::domain::{Finding, RuledOut};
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

const MAX_PEER_RULED_OUT_ENTRIES: usize = 12;
const MAX_PEER_RULED_OUT_REASON_CHARS: usize = 320;

const VERIFIER_DISMISSAL_GATES: &str = "\
1. Concrete evidence from surrounding guards, types, schemas, control flow, diff history, linked specs, or runtime output disproves the claim.
2. For `defect` findings (or path-dependent claims), concrete evidence proves the code path is unreachable or the trigger is impossible.
3. It is speculative noise, a cosmetic nitpick, a vanishingly narrow millisecond timing race between rare actions, an unavoidable cross-service transaction boundary, or defensive boilerplate (extra guards whose fix adds more complexity than real-world risk; never apply this clause to real product risks, timeout bugs, or contract bugs).
4. It duplicates or substantially overlaps a stronger kept finding on the same root cause or overlapping lines across lenses or kinds (keep the single strongest copy with the highest severity and most precise anchor and evidence, and dismiss duplicates with reason \"Duplicate of #<kept-id>: <same issue>\").";

const VERIFIER_KINDS_GUIDE: &str = "\
Verify each candidate against concrete code, runtime, diff, or linked-spec evidence according to its `kind`:
- `defect`: a reachable execution path with a concrete failure mode on disk.
- `intent_drift`: a concrete contradiction against stated pull request claims, linked specs, or explicit invariants (does not require a runtime crash).
- `product_risk`: a real user-facing, default, migration, boundary, or operational hazard verified on disk (does not require a runtime crash).
- `churn_bloat`: concrete dead code, repository duplication, test-only hooks, unrequested scaffolding, or maintenance drag verified on disk (does not require a runtime crash).";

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

fn build_verifier_task_instructions(with_shell: bool) -> String {
    let sources = if with_shell {
        "the shared diff, linked context documents, pre-loaded source excerpts, any peer analyzer ruled-out notes (treat as leads to verify against code, never as proof), and the full read-only repository checkout in your workspace"
    } else {
        "the shared diff, linked context documents, pre-loaded source excerpts, and any peer analyzer ruled-out notes (treat as leads to verify against code, never as proof)"
    };
    let baseline_hint = if with_shell {
        " (or `git show <base>:<path>`)"
    } else {
        ""
    };
    let test_hint = if with_shell {
        "inspect sibling test files via `shell` (tests may be omitted on large diffs)"
    } else {
        "check sibling test files in the diff or context"
    };
    let shell_guidance = if with_shell {
        "When a candidate depends on callers, definitions, schemas, sibling modules, or runtime behavior outside the pre-loaded excerpt, inspect workspace files or read sibling tests via `shell`, or run concise read-only reproductions (`python3 -c`, `node -e`, `bun -e`). The checkout is read-only; if running build or test tools, direct caches and output artifacts to `/tmp` (such as `CARGO_TARGET_DIR=/tmp/target`, `TMPDIR=/tmp`) rather than writing into the workspace, and cite the observed output.\n"
    } else {
        ""
    };
    let closing = if with_shell {
        "Batch related checks, override the analyzer JSON schema above, and return strict JSON covering every candidate id exactly once as soon as every candidate is verified:"
    } else {
        "Override the analyzer JSON schema above and return strict JSON covering every candidate id exactly once:"
    };

    format!(
        "### Skeptic Verifier Task\n\
         You are now acting as the Triage Skeptic Verifier.\n\
         Verify every candidate finding below against {sources}.\n\
         {VERIFIER_KINDS_GUIDE}\n\
         Apply these six verification rules:\n\
         - Baseline `-` diff check: for any claimed regression (`now ignores`, `now breaks`, `changed`), check the removed `-` lines of the diff{baseline_hint}; dismiss if base code already behaved identically.\n\
         - Full enclosing-function check: never trust a cherry-picked candidate snippet in isolation; read the full enclosing function (especially lines immediately before the cited range) to check whether an earlier guard, precondition, early return, or cleanup path already prevents the claimed failure.\n\
         - Caller `-` diff & same-file consistency: when a finding claims a regression on a newly added file or helper, inspect the removed `-` diff lines at its callers (not just the new file). Before returning your final JSON, run a same-file consistency pass: if your reasoning disproves any candidate on a file/symbol (for example, pre-PR behavior was identical), dismiss EVERY candidate resting on that same claim.\n\
         - Sibling test check (`*.test.*`, `*.spec.*`, `*_test.*`, `test_*.*`): before keeping any behavioral or runtime claim (whether `defect`, `product_risk`, or `intent_drift`), {test_hint}; dismiss if an explicit test asserts that exact behavior as intended unless the test itself encodes a bug.\n\
         - Code-over-prose on `product_risk`/`intent_drift`: never dismiss an undocumented behavioral, auth, or persistent-state change solely because documentation mentions a related mode or option; verify against the actual implementation whether existing installations or stated invariants are affected.\n\
         - Cluster consistency: when counter-evidence disproves the root claim of a duplicate cluster, dismiss EVERY copy in that cluster.\n\
         Keep every evidenced finding that is not disproved by one of these four gates:\n\
         {VERIFIER_DISMISSAL_GATES}\n\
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
    render_verifier_evidence_pack(&source, &candidates, &[])
}

fn truncate_peer_reason(text: &str, max_chars: usize) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.chars().count() <= max_chars {
        return normalized;
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = normalized.chars().take(keep).collect();
    out.push_str("...");
    out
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

fn append_peer_ruled_out_section(
    out: &mut String,
    candidates: &[(usize, &Finding<CodePrDomain>)],
    ruled_out: &[RuledOut<CodePrDomain>],
) {
    let candidate_paths: BTreeSet<&str> = candidates
        .iter()
        .filter_map(|(_, f)| {
            f.anchor
                .as_ref()
                .map(|a| normalize_anchor_path(&a.path))
                .filter(|path| !path.is_empty())
        })
        .collect();
    if candidate_paths.is_empty() || ruled_out.is_empty() {
        return;
    }
    let mut seen: BTreeSet<(&str, u32, u32, &str, String)> = BTreeSet::new();
    let mut lines = Vec::new();
    for entry in ruled_out {
        let Some(anchor) = &entry.anchor else {
            continue;
        };
        let norm_path = normalize_anchor_path(&anchor.path);
        if !candidate_paths.contains(norm_path) {
            continue;
        }
        let reason = truncate_peer_reason(&entry.reason, MAX_PEER_RULED_OUT_REASON_CHARS);
        if reason.is_empty() {
            continue;
        }
        let key = (
            norm_path,
            anchor.start_line,
            anchor.end_line,
            entry.rule_id.as_str(),
            reason.clone(),
        );
        if !seen.insert(key) {
            continue;
        }
        lines.push(format!(
            "- {norm_path}:{}..={} ({}): {reason}",
            anchor.start_line, anchor.end_line, entry.rule_id
        ));
        if lines.len() >= MAX_PEER_RULED_OUT_ENTRIES {
            break;
        }
    }
    if lines.is_empty() {
        return;
    }
    out.push_str(
        "\n### Peer Analyzer Ruled-Out Notes (Leads to Cross-Check — Verify Directly on Disk Before Dismissing)\n\
         Peer analyzers can be wrong; treat these notes only as leads and verify each claimed guard, condition, or behavior directly against the actual code before dismissing any candidate.\n",
    );
    for line in lines {
        out.push_str(&line);
        out.push('\n');
    }
}

fn render_verifier_evidence_pack(
    source: &ExcerptSource<'_>,
    candidates: &[(usize, &Finding<CodePrDomain>)],
    ruled_out: &[RuledOut<CodePrDomain>],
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
    append_peer_ruled_out_section(&mut out, candidates, ruled_out);
    out
}

impl VerifierBackend<CodePrDomain> for LlmSkepticVerifierBackend {
    fn verify(
        &self,
        findings: &[Finding<CodePrDomain>],
        ruled_out: &[RuledOut<CodePrDomain>],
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
        let evidence_pack = render_verifier_evidence_pack(&source, &candidates, ruled_out);
        let task_instructions = build_verifier_task_instructions(self.isolation.is_some());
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

    #[test]
    fn peer_ruled_out_section_filters_dedups_and_caps_entries_and_reason_length()
    -> Result<(), Box<dyn std::error::Error>> {
        use triage_git::domain::{PrFindingExt, PrSeverity, PrSignalKind};
        use triage_proto::keys::RuleId;

        let rule = RuleId::parse("triage.review.logic/zero-port")?;
        let finding = Finding {
            rule_id: rule.clone(),
            fingerprint: Fingerprint::derive(&rule, "src/config.rs", "38"),
            title: "Zero port".to_owned(),
            summary: "Falls back to 0".to_owned(),
            anchor: Some(CodeAnchor::single_line("src/config.rs", 38)),
            confidence_bps: 8_500,
            ext: PrFindingExt {
                kind: PrSignalKind::Defect,
                severity: PrSeverity::High,
                evidence: String::new(),
                fixes: Vec::new(),
            },
        };
        let candidates = vec![(1usize, &finding)];
        let long_reason = "x".repeat(400);
        let mut ruled_out = vec![
            RuledOut {
                rule_id: RuleId::parse("triage.review.contracts/dup-check")?,
                anchor: Some(CodeAnchor::single_line("src/config.rs", 37)),
                reason: long_reason.clone(),
            },
            // Exact duplicate should be deduped.
            RuledOut {
                rule_id: RuleId::parse("triage.review.contracts/dup-check")?,
                anchor: Some(CodeAnchor::single_line("src/config.rs", 37)),
                reason: long_reason,
            },
            // Non-overlapping path and unanchored entries must be excluded.
            RuledOut {
                rule_id: RuleId::parse("triage.review.intent/other-file")?,
                anchor: Some(CodeAnchor::single_line("src/other.rs", 10)),
                reason: "unrelated file disproof".to_owned(),
            },
            RuledOut {
                rule_id: RuleId::parse("triage.review.intent/unanchored")?,
                anchor: None,
                reason: "unanchored disproof".to_owned(),
            },
        ];
        // Add 14 more distinct overlapping entries so total unique overlapping = 15 (> 12 cap).
        for idx in 1..=14u32 {
            ruled_out.push(RuledOut {
                rule_id: RuleId::parse(format!("triage.review.intent/rule-{idx}"))?,
                anchor: Some(CodeAnchor::single_line("src/config.rs", idx)),
                reason: format!("verified safe path #{idx}"),
            });
        }

        let mut out = String::new();
        append_peer_ruled_out_section(&mut out, &candidates, &ruled_out);

        assert!(out.starts_with(
            "\n### Peer Analyzer Ruled-Out Notes (Leads to Cross-Check — Verify Directly on Disk Before Dismissing)\n"
        ));
        assert!(!out.contains("src/other.rs"));
        assert!(!out.contains("unrelated file disproof"));
        assert!(!out.contains("unanchored disproof"));

        let bullets: Vec<&str> = out.lines().filter(|line| line.starts_with("- ")).collect();
        assert_eq!(bullets.len(), MAX_PEER_RULED_OUT_ENTRIES);
        let first_bullet = bullets.first().ok_or("missing first bullet")?;
        let (_, rendered_reason) = first_bullet
            .split_once("): ")
            .ok_or("missing reason separator")?;
        assert_eq!(
            rendered_reason.chars().count(),
            MAX_PEER_RULED_OUT_REASON_CHARS
        );
        assert!(rendered_reason.ends_with("..."));
        // Entry #12..=#14 must be dropped by the 12-entry cap (1 long entry + entries #1..=#11 = 12).
        assert!(out.contains("verified safe path #11"));
        assert!(!out.contains("verified safe path #12"));
        Ok(())
    }

    #[test]
    fn peer_ruled_out_section_normalizes_leading_prefixes_and_whitespace()
    -> Result<(), Box<dyn std::error::Error>> {
        use triage_git::domain::{PrFindingExt, PrSeverity, PrSignalKind};
        use triage_proto::keys::RuleId;

        let rule = RuleId::parse("triage.review.logic/guard-check")?;
        let finding = Finding {
            rule_id: rule.clone(),
            fingerprint: Fingerprint::derive(&rule, "foo/bar.ts", "12"),
            title: "Guard check".to_owned(),
            summary: "Claims missing guard".to_owned(),
            anchor: Some(CodeAnchor::single_line("foo/bar.ts", 12)),
            confidence_bps: 8_500,
            ext: PrFindingExt {
                kind: PrSignalKind::Defect,
                severity: PrSeverity::Medium,
                evidence: String::new(),
                fixes: Vec::new(),
            },
        };
        let candidates = vec![(1usize, &finding)];
        let peer_rule = RuleId::parse("triage.review.contracts/earlier-guard")?;
        let ruled_out = vec![
            RuledOut {
                rule_id: peer_rule.clone(),
                anchor: Some(CodeAnchor::single_line("  ./foo/bar.ts  ", 10)),
                reason: "Earlier guard at line 10 prevents race".to_owned(),
            },
            // Repeated `./` should dedup against `./foo/bar.ts`.
            RuledOut {
                rule_id: peer_rule.clone(),
                anchor: Some(CodeAnchor::single_line("././foo/bar.ts", 10)),
                reason: "Earlier guard at line 10 prevents race".to_owned(),
            },
            // Leading `/` must NOT be stripped so absolute paths never alias repo-relative files.
            RuledOut {
                rule_id: peer_rule,
                anchor: Some(CodeAnchor::single_line("/foo/bar.ts", 11)),
                reason: "Absolute path must not match relative candidate".to_owned(),
            },
        ];

        let mut out = String::new();
        append_peer_ruled_out_section(&mut out, &candidates, &ruled_out);

        let bullets: Vec<&str> = out.lines().filter(|line| line.starts_with("- ")).collect();
        assert_eq!(bullets.len(), 1);
        assert_eq!(
            bullets.first().copied(),
            Some(
                "- foo/bar.ts:10..=10 (triage.review.contracts/earlier-guard): Earlier guard at line 10 prevents race"
            )
        );
        Ok(())
    }

    #[test]
    fn toolless_verifier_recovers_from_empty_reasoning_only_sse_stream()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::path::PathBuf;

        use triage_git::domain::{PrFindingExt, PrReviewContext, PrSeverity, PrSignalKind};
        use triage_llm::client::{ChatResponse, MockLlmClient, TokenUsage};
        use triage_llm::error::LlmError;
        use triage_proto::artifact::TypedBlobStore;
        use triage_proto::domain::{GateMode, Policy};
        use triage_proto::keys::{RevisionKey, RuleId, RunId, SubjectKey};
        use triage_proto::stages::{ReviewPlan, RunMeta};

        let rule = RuleId::parse("triage.review.logic/bug")?;
        let finding = Finding {
            rule_id: rule.clone(),
            fingerprint: Fingerprint::derive(&rule, "src/lib.rs", "1"),
            title: "Bug".to_owned(),
            summary: "Real bug".to_owned(),
            anchor: None,
            confidence_bps: 9_000,
            ext: PrFindingExt {
                kind: PrSignalKind::Defect,
                severity: PrSeverity::High,
                evidence: "proof".to_owned(),
                fixes: Vec::new(),
            },
        };
        let plan = ReviewPlan {
            run_id: RunId::parse("run-ver-sse")?,
            subject: SubjectKey::parse("github:acme/repo#1")?,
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
                content: "{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"}]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            }),
        ]));
        let backend = LlmSkepticVerifierBackend::new(client, "qwen3-coder");
        let verdicts = backend.verify(&[finding], &[], &ctx)?;
        assert_eq!(verdicts.len(), 1);
        assert!(matches!(
            verdicts.first().map(|v| &v.decision),
            Some(VerifierDecision::Keep)
        ));
        Ok(())
    }
}
