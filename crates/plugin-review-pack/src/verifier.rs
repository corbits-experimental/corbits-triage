//! Skeptic verifier backend with deterministic 25-line source excerpt pre-loading,
//! optional sandboxed shell reproduction, and a bounded 1-turn JSON-repair retry.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::Deserialize;
use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::{CodeAnchor, PrSeverity, PrSignalKind};
#[cfg(feature = "native")]
use triage_git::extract_line_window;
#[cfg(feature = "native")]
use triage_git::git::{
    DEFAULT_MAX_OUTPUT_BYTES, git_resolve_diff_base, git_show_bounded, read_line_window_bounded,
};
use triage_llm::agent::{AgentLoopConfig, decode_or_repair_json, run_shell_agent_loop};
use triage_llm::client::{ChatMessage, ChatRequest, LlmClient};
use triage_llm::json::is_empty_sse_stream_error;
use triage_proto::artifact::ContextScope;
use triage_proto::builtin::verifier::{
    FindingVerdict, VerifierBackend, VerifierDecision, VerifierError,
};
use triage_proto::domain::Finding;
use triage_proto::hooks::{HookError, HookMeta, PostHook};
use triage_proto::isolation::Isolation;
use triage_proto::keys::Fingerprint;
use triage_proto::stages::{AnalyzeStageOutput, ReadOnlyContext, VerificationStatus};

use crate::prompts::fill;
#[cfg(feature = "native")]
use crate::response::normalize_anchor_path;
use crate::response::severity_named;
use crate::seat::{self, Ask};
use crate::sections::build_full_system_prompt;
use crate::{at_the_same_time, system_base_prompt};

#[cfg(not(feature = "native"))]
const DEFAULT_MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

/// Default line radius pre-loaded around every cited finding anchor (`+/- 25` lines).
pub const VERIFIER_EXCERPT_RADIUS: u32 = 25;

/// The JSON object of one verdict.
macro_rules! verdict_shape {
    () => {
        "{\"id\":1,\"decision\":\"pass\"|\"filter\"|\"elevate\",\"severity\":\"critical\"|\"high\"|\"medium\"|\"low\"|\"info\",\"why\":\"<pass: what you checked, and what a person loses. filter: why no person needs to see it. elevate: the decision that the person must make>\",\"to\":\"<elevate only: who must decide>\"}"
    };
}
const VERIFIER_OUTPUT_SCHEMA: &str = concat!("{\"verdicts\":[", verdict_shape!(), "]}");
const CUT_OUTPUT_SCHEMA: &str =
    "{\"cuts\":[{\"id\":1,\"cut\":\"send\"|\"note\",\"why\":\"<one short sentence>\"}]}";
const MERGE_OUTPUT_SCHEMA: &str = "{\"verdicts\":[{\"id\":1,\"decision\":\"keep\"|\"dismiss\",\"reason\":\"<required when dismiss>\"}]}";

/// How the verifier goes through its candidates.
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifierPlan {
    /// Check the candidates in groups of about this size, each group in its own conversation,
    /// all at the same time. The candidates of one file stay in one group. `None`, or a set no
    /// larger than this, goes to one conversation.
    pub group_size: Option<usize>,
    /// After the checks, one conversation sees every kept finding of the change together and
    /// says which ones a maintainer must see before the merge. Each other finding stays in the
    /// review as a note, with the severity `info`.
    pub final_cut: bool,
}

/// What the verifier adds to a finding that it keeps: the risk it graded, and its checks.
#[derive(Debug, Clone, Default)]
struct Grade {
    risk: Option<PrSeverity>,
    notes: String,
}

/// The line that starts the verifier's part of a finding's evidence.
const VERIFIER_NOTES: &str = "\nVerifier:\n";

/// The verifier's part of a finding's evidence: what it checked, and who must decide when it
/// elevated the finding.
pub(crate) fn verifier_notes(evidence: &str) -> Option<&str> {
    let at = evidence.rfind(VERIFIER_NOTES)?;
    evidence.get(at.saturating_add(VERIFIER_NOTES.len())..)
}

type Grades = Arc<Mutex<BTreeMap<Fingerprint, Grade>>>;

/// LLM-backed [`VerifierBackend`] paired with L0's [`triage_proto::builtin::verifier::SkepticVerifierPostHook`].
#[derive(Debug, Clone)]
pub struct LlmSkepticVerifierBackend {
    client: Arc<dyn LlmClient>,
    isolation: Option<Arc<dyn Isolation>>,
    agent_config: AgentLoopConfig,
    system_base: String,
    excerpt_radius: u32,
    max_file_bytes: usize,
    plan: VerifierPlan,
    grades: Grades,
}

#[cfg_attr(
    not(feature = "native"),
    expect(dead_code, reason = "only the native verifier reads these fields")
)]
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
    /// `pass`, `filter` or `elevate`; `keep` and `dismiss` say the same as `pass` and `filter`.
    decision: String,
    severity: Option<String>,
    why: Option<String>,
    /// Only with `elevate`: who must decide.
    to: Option<String>,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct RawCuts {
    cuts: Vec<RawCut>,
}

#[derive(Deserialize)]
struct RawCut {
    id: Option<CandidateIdField>,
    // A seat records the cut as the decision of its command.
    #[serde(alias = "decision")]
    cut: String,
    why: Option<String>,
}

impl RawVerdict {
    fn grade(&self) -> Grade {
        let mut notes = String::new();
        for (label, value) in [("Checked", &self.why), ("Goes to", &self.to)] {
            if let Some(text) = value.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
                let _ = writeln!(notes, "- {label}: {text}");
            }
        }
        Grade {
            risk: self.severity.as_deref().and_then(severity_named),
            notes,
        }
    }
}

/// Puts the verifier's risk grade and its checks on each finding that it kept.
///
/// Register it after the verifier hook. A kept finding gets the severity that the verifier
/// gave it, what the verifier checked, and the person who must decide when it was elevated.
#[derive(Debug, Clone)]
pub struct VerifierGradeHook {
    grades: Grades,
}

impl HookMeta for VerifierGradeHook {
    fn name(&self) -> &'static str {
        "triage.review/verifier-grade"
    }
}

impl PostHook<(), AnalyzeStageOutput<CodePrDomain>, ReadOnlyContext<CodePrDomain>>
    for VerifierGradeHook
{
    fn after(
        &self,
        _input: &(),
        mut output: AnalyzeStageOutput<CodePrDomain>,
        _ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<AnalyzeStageOutput<CodePrDomain>, HookError> {
        // After a pass that failed, the engine keeps every finding as the lenses wrote it.
        if !matches!(output.verification, VerificationStatus::Verified { .. }) {
            return Ok(output);
        }
        let Ok(grades) = self.grades.lock() else {
            return Ok(output);
        };
        for finding in &mut output.findings {
            let Some(grade) = grades.get(&finding.fingerprint) else {
                continue;
            };
            if let Some(risk) = grade.risk {
                finding.ext.severity = risk;
            }
            if !grade.notes.is_empty() {
                finding.ext.evidence = format!(
                    "{}{VERIFIER_NOTES}{}",
                    finding.ext.evidence.trim_end(),
                    grade.notes.trim_end()
                );
            }
        }
        Ok(output)
    }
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
            system_base: system_base_prompt().to_owned(),
            excerpt_radius: VERIFIER_EXCERPT_RADIUS,
            max_file_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            plan: VerifierPlan::default(),
            grades: Grades::default(),
        }
    }

    /// How this verifier goes through its candidates.
    #[must_use]
    pub const fn with_plan(mut self, plan: VerifierPlan) -> Self {
        self.plan = plan;
        self
    }

    /// The hook that puts this verifier's grades on the findings it kept.
    #[must_use]
    pub fn grade_hook(&self) -> VerifierGradeHook {
        VerifierGradeHook {
            grades: Arc::clone(&self.grades),
        }
    }

    fn note_grades(&self, raw: &str, candidates: &[(usize, &Finding<CodePrDomain>)]) {
        let Ok(wire) = serde_json::from_str::<RawVerdicts>(raw) else {
            return;
        };
        let Ok(mut grades) = self.grades.lock() else {
            return;
        };
        for item in wire.verdicts {
            let grade = item.grade();
            if grade.risk.is_none() && grade.notes.is_empty() {
                continue;
            }
            if let Ok(fingerprint) =
                resolve_fingerprint(item.id, item.fingerprint.as_deref(), candidates)
            {
                grades.insert(fingerprint, grade);
            }
        }
    }

    /// Asks about `items` at a seat: the verifier reads them and records each decision through
    /// the seat's command. Gives the decisions as the usual JSON answer. `None` when the host
    /// gives no seats or the verifier has no shell; the caller then asks for JSON.
    fn at_seat(
        &self,
        ask: Ask,
        system_prompt: &str,
        task: &str,
        items: &[(usize, &str, String)],
    ) -> Option<Result<String, VerifierError>> {
        let isolation = self.isolation.as_ref()?;
        let seat = seat::open_check(ask, items)?;
        let prompt = format!("{}\n{}", task.trim_end(), seat.words());
        let run = run_shell_agent_loop(
            self.client.as_ref(),
            isolation.as_ref(),
            system_prompt,
            &prompt,
            &self.agent_config,
        );
        // A conversation that stops early keeps the decisions that it recorded.
        if let Err(err) = run
            && seat.recorded() == 0
        {
            return Some(Err(VerifierError::new(format!(
                "verifier agent loop failed: {err}"
            ))));
        }
        Some(Ok(seat.read()))
    }

    /// Checks `group` at a seat: the verifier reads one candidate, checks it and records that
    /// verdict, then takes the next.
    fn check_at_seat(
        &self,
        system_prompt: &str,
        source: &ExcerptSource<'_>,
        group: &CandidateList<'_>,
    ) -> Option<Result<Vec<FindingVerdict>, VerifierError>> {
        let texts: Vec<(usize, &str, String)> = group
            .iter()
            .map(|&(id, finding)| {
                let text = render_verifier_evidence_pack(source, &[(id, finding)]);
                (id, finding.title.as_str(), text)
            })
            .collect();
        let task = build_pass_a_instructions(true, true);
        let raw = self.at_seat(Ask::Check, system_prompt, &task, &texts)?;
        Some(raw.and_then(|raw| {
            decode_and_validate_verdicts(&raw, group)
                .inspect(|_| self.note_grades(&raw, group))
                .map_err(VerifierError::new)
        }))
    }

    /// Asks one conversation for the copies among the findings that separate groups kept.
    ///
    /// Groups hold the candidates of one file, so copies of one problem that the lenses anchored
    /// in different files do not meet there. A merge that fails keeps every finding.
    fn merge_copies(&self, candidates: &CandidateList<'_>, verdicts: &mut [FindingVerdict]) {
        let kept = kept_of(candidates.iter().map(|(_, finding)| *finding), verdicts);
        if kept.len() < 2 {
            return;
        }
        let texts: Vec<(usize, &str, String)> = kept
            .iter()
            .map(|&(id, finding)| {
                let text = format!(
                    "## Candidate #{id}\n- title: {}\n- kind: {}\n- anchor: {}\n- summary: {}\n",
                    finding.title,
                    finding.ext.kind.as_str(),
                    anchor_of(finding),
                    finding.summary
                );
                (id, finding.title.as_str(), text)
            })
            .collect();
        let task = prompt!("verifier/merge.md");
        let merged = self
            .at_seat(Ask::Merge, &self.system_base, task, &texts)
            .map_or_else(
                || {
                    let list = listed(&texts);
                    let output = fill(
                        prompt!("verifier/merge-output.md"),
                        &[("schema", MERGE_OUTPUT_SCHEMA), ("candidates", &list)],
                    );
                    self.run_pass(&self.system_base, &format!("{task}\n{output}"), &kept)
                },
                |raw| decode_and_validate_verdicts(&raw?, &kept).map_err(VerifierError::new),
            );
        let Ok(merged) = merged else {
            return;
        };
        let copies: BTreeMap<Fingerprint, VerifierDecision> = merged
            .into_iter()
            .filter(|verdict| match &verdict.decision {
                VerifierDecision::Dismiss { reason } => reason.starts_with("Duplicate"),
                VerifierDecision::Keep => false,
            })
            .map(|verdict| (verdict.fingerprint, verdict.decision))
            .collect();
        // Copies are one problem: the copy that stays takes the highest severity that was passed.
        if let Ok(mut grades) = self.grades.lock() {
            for (_, copy) in &kept {
                let stays = copies
                    .get(&copy.fingerprint)
                    .and_then(original_of)
                    .and_then(|id| kept.iter().find(|(kept_id, _)| *kept_id == id));
                if let Some((_, stays)) = stays {
                    let severity = graded(&grades, copy);
                    if severity > graded(&grades, stays) {
                        grades.entry(stays.fingerprint.clone()).or_default().risk = Some(severity);
                    }
                }
            }
        }
        for verdict in verdicts {
            if let Some(copy) = copies.get(&verdict.fingerprint) {
                verdict.decision = copy.clone();
            }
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
}

fn verifier_shell_guidance(with_shell: bool) -> String {
    if with_shell {
        format!("{}\n", prompt!("verifier/shell.md"))
    } else {
        String::new()
    }
}

const fn verifier_closing(with_shell: bool) -> &'static str {
    if with_shell {
        "Batch related checks and return strict JSON covering every candidate id exactly once as soon as every candidate is verified:"
    } else {
        "Return strict JSON covering every candidate id exactly once:"
    }
}

fn build_pass_a_instructions(with_shell: bool, seat: bool) -> String {
    let sources = if with_shell {
        "the pre-loaded source excerpts, shared diff, linked context documents, and the full repository checkout for read-only inspection"
    } else {
        "the pre-loaded source excerpts, shared diff, and linked context documents"
    };
    fill(
        prompt!("verifier/skeptic.md"),
        &[
            ("sources", sources),
            ("shell_guidance", &verifier_shell_guidance(with_shell)),
            // A verifier with a seat records each verdict through its command.
            (
                "closing",
                if seat {
                    ""
                } else {
                    verifier_closing(with_shell)
                },
            ),
            ("schema", if seat { "" } else { VERIFIER_OUTPUT_SCHEMA }),
        ],
    )
}

fn build_pass_b_instructions(with_shell: bool, kept_pass_a: &[String]) -> String {
    let sources = if with_shell {
        "the pre-loaded source excerpts, shared diff, and the full repository checkout for read-only inspection"
    } else {
        "the pre-loaded source excerpts and shared diff"
    };
    let kept_block = if kept_pass_a.is_empty() {
        String::new()
    } else {
        let mut s = String::from("Kept findings of the first pass:\n");
        for item in kept_pass_a {
            let _ = writeln!(s, "- {item}");
        }
        s
    };

    // The kept list goes in last: it holds finding titles, which other people wrote.
    fill(
        prompt!("verifier/churn.md"),
        &[
            ("sources", sources),
            ("shell_guidance", &verifier_shell_guidance(with_shell)),
            ("closing", verifier_closing(with_shell)),
            ("schema", VERIFIER_OUTPUT_SCHEMA),
            ("kept_block", &kept_block),
        ],
    )
}

type CandidateList<'a> = Vec<(usize, &'a Finding<CodePrDomain>)>;

/// The texts of `items` as one list for a prompt.
fn listed(items: &[(usize, &str, String)]) -> String {
    items.iter().fold(String::new(), |mut list, (_, _, text)| {
        list.push('\n');
        list.push_str(text);
        list
    })
}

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

/// Splits `candidates` into groups of about `size`, numbered from 1 in each group. The
/// candidates of one file stay together.
fn groups_by_file<'a>(
    candidates: &[(usize, &'a Finding<CodePrDomain>)],
    size: usize,
) -> Vec<CandidateList<'a>> {
    let path = |finding: &Finding<CodePrDomain>| finding.anchor.as_ref().map(|a| a.path.clone());
    let mut by_file: Vec<&Finding<CodePrDomain>> = candidates.iter().map(|(_, f)| *f).collect();
    by_file.sort_by_key(|finding| path(finding));
    let mut groups: Vec<CandidateList<'a>> = Vec::new();
    let mut last = None;
    for finding in by_file {
        let here = path(finding);
        let fits = groups
            .last()
            .is_some_and(|group| group.len() < size || here == last);
        if !fits {
            groups.push(Vec::new());
        }
        if let Some(group) = groups.last_mut() {
            group.push((group.len().saturating_add(1), finding));
        }
        last = here;
    }
    groups
}

fn format_kept_core_findings(
    core_candidates: &[(usize, &Finding<CodePrDomain>)],
    verdicts: &[FindingVerdict],
) -> Vec<String> {
    kept_of(core_candidates.iter().map(|(_, f)| *f), verdicts)
        .iter()
        .map(|(_, f)| format!("[{}] {} {}", f.ext.severity.as_str(), anchor_of(f), f.title))
        .collect()
}

/// The findings that the verdicts keep, numbered from 1.
fn kept_of<'a>(
    findings: impl Iterator<Item = &'a Finding<CodePrDomain>>,
    verdicts: &[FindingVerdict],
) -> CandidateList<'a> {
    findings
        .filter(|finding| {
            verdicts.iter().any(|verdict| {
                verdict.fingerprint == finding.fingerprint
                    && matches!(verdict.decision, VerifierDecision::Keep)
            })
        })
        .zip(1..)
        .map(|(finding, id)| (id, finding))
        .collect()
}

/// The id that a "Duplicate of #N" verdict names.
fn original_of(copy: &VerifierDecision) -> Option<usize> {
    let VerifierDecision::Dismiss { reason } = copy else {
        return None;
    };
    let id = reason.strip_prefix("Duplicate of #")?;
    let digits = id.find(|c: char| !c.is_ascii_digit()).unwrap_or(id.len());
    id.get(..digits)?.parse().ok()
}

/// The severity of a finding: the verifier's grade, or the lens's when the verifier gave none.
fn graded(grades: &BTreeMap<Fingerprint, Grade>, finding: &Finding<CodePrDomain>) -> PrSeverity {
    grades
        .get(&finding.fingerprint)
        .and_then(|grade| grade.risk)
        .unwrap_or(finding.ext.severity)
}

/// Where a finding points: `path:line`, or `(unanchored)`.
fn anchor_of(finding: &Finding<CodePrDomain>) -> String {
    finding.anchor.as_ref().map_or_else(
        || "(unanchored)".to_owned(),
        |a| format!("{}:{}", a.path, a.start_line),
    )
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
        let schema_hint = format!(
            "{VERIFIER_OUTPUT_SCHEMA} (every candidate id 1..={} must appear exactly once)",
            candidates.len()
        );
        self.ask(system_prompt, user_prompt, true, &schema_hint, |raw| {
            let verdicts = decode_and_validate_verdicts(raw, candidates)?;
            self.note_grades(raw, candidates);
            Ok(verdicts)
        })
    }

    /// Asks one conversation and decodes its JSON answer; a bad answer gets one repair turn.
    /// `tools` lets it use the shell, when this verifier has one.
    fn ask<T>(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        tools: bool,
        schema_hint: &str,
        decode: impl Fn(&str) -> Result<T, String>,
    ) -> Result<T, VerifierError> {
        let (messages, raw_content) = if let (true, Some(isolation)) = (tools, &self.isolation) {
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
        let (answer, _) = decode_or_repair_json(
            self.client.as_ref(),
            &messages,
            &raw_content,
            &self.agent_config,
            schema_hint,
            decode,
        )
        .map_err(|err| VerifierError::new(err.to_string()))?;
        Ok(answer)
    }

    /// The last look at the findings that the checks kept, all in one conversation: which ones a
    /// maintainer must see before the merge.
    ///
    /// A finding that it cuts stays in the review as a note with the severity `info`; each other
    /// finding keeps the severity that its check gave it. A cut that fails changes nothing.
    fn cut(&self, findings: &[Finding<CodePrDomain>], verdicts: &[FindingVerdict]) {
        let kept = kept_of(findings.iter(), verdicts);
        if kept.len() < 2 {
            return;
        }
        let mut texts: Vec<(usize, &str, String)> = Vec::new();
        if let Ok(grades) = self.grades.lock() {
            for &(id, finding) in &kept {
                let text = format!(
                    "## Finding #{id}\n- title: {}\n- kind: {}\n- severity: {}\n- anchor: {}\n- summary: {}\n- the verifier:\n{}\n",
                    finding.title,
                    finding.ext.kind.as_str(),
                    graded(&grades, finding).as_str(),
                    anchor_of(finding),
                    finding.summary,
                    grades
                        .get(&finding.fingerprint)
                        .map_or("", |grade| grade.notes.as_str()),
                );
                texts.push((id, finding.title.as_str(), text));
            }
        }
        let task = prompt!("verifier/cut.md");
        let decode = |raw: &str| {
            serde_json::from_str::<RawCuts>(raw).map_err(|e| format!("invalid JSON: {e}"))
        };
        let answer = self
            .at_seat(Ask::Cut, &self.system_base, task, &texts)
            .map_or_else(
                || {
                    let list = listed(&texts);
                    let output = fill(
                        prompt!("verifier/cut-output.md"),
                        &[("schema", CUT_OUTPUT_SCHEMA), ("findings", &list)],
                    );
                    let prompt = format!("{task}\n{output}");
                    self.ask(&self.system_base, &prompt, false, CUT_OUTPUT_SCHEMA, decode)
                },
                |raw| decode(&raw?).map_err(VerifierError::new),
            );
        let Ok(answer) = answer else {
            return;
        };
        let Ok(mut grades) = self.grades.lock() else {
            return;
        };
        for row in answer.cuts {
            let Ok(fingerprint) = resolve_fingerprint(row.id, None, &kept) else {
                continue;
            };
            if row.cut.eq_ignore_ascii_case("note") {
                let grade = grades.entry(fingerprint).or_default();
                grade.risk = Some(PrSeverity::Info);
                let why = row.why.as_deref().map_or("", str::trim);
                let _ = writeln!(grade.notes, "- A note, not needed before the merge: {why}");
            }
        }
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
            let check = |group: &CandidateList<'_>| {
                if let Some(checked) = self.check_at_seat(&system_prompt, &source, group) {
                    return checked;
                }
                let instructions = build_pass_a_instructions(with_shell, false);
                let evidence = render_verifier_evidence_pack(&source, group);
                self.run_pass(
                    &system_prompt,
                    &format!("{instructions}\n\n{evidence}"),
                    group,
                )
            };
            let pass_a = match self.plan.group_size {
                Some(size) if core_candidates.len() > size => {
                    let groups = groups_by_file(&core_candidates, size);
                    let mut verdicts = Vec::with_capacity(core_candidates.len());
                    for group in at_the_same_time(&groups, check) {
                        let group = group.ok_or_else(|| {
                            VerifierError::new("a verifier group stopped".to_owned())
                        })?;
                        verdicts.extend(group?);
                    }
                    self.merge_copies(&core_candidates, &mut verdicts);
                    verdicts
                }
                _ => check(&core_candidates)?,
            };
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
        if self.plan.final_cut {
            self.cut(findings, &all_verdicts);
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
        let said = |words: &[&str]| words.iter().any(|w| item.decision.eq_ignore_ascii_case(w));
        let keeps = said(&["pass", "elevate", "keep"]);
        let decision = if keeps {
            VerifierDecision::Keep
        } else if said(&["filter", "dismiss"]) {
            VerifierDecision::Dismiss {
                reason: item.reason.or(item.why).unwrap_or_default(),
            }
        } else {
            return Err(format!(
                "unknown verdict decision '{}'; expected 'pass', 'filter' or 'elevate'",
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
            CandidateIdField::Str(s) => {
                let trimmed = s.trim();
                trimmed
                    .strip_prefix('#')
                    .unwrap_or(trimmed)
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid candidate id '{s}'"))?
            }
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
        severity: PrSeverity,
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
    fn pass_b_instructions_include_pass_a_kept_list_only_when_present() {
        let kept_item = "[high] src/auth.rs:42 Missing token expiry check";
        let empty_kept = build_pass_b_instructions(false, &[]);
        assert!(empty_kept.contains(VERIFIER_OUTPUT_SCHEMA));
        assert!(!empty_kept.contains(kept_item));

        let with_kept = build_pass_b_instructions(true, &[kept_item.to_owned()]);
        assert!(with_kept.contains(VERIFIER_OUTPUT_SCHEMA));
        assert!(with_kept.contains(kept_item));
    }
}
