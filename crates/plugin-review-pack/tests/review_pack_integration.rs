//! End-to-end integration tests for `plugin-review-pack` wired with `TriageEngine`,
//! `GitPluginPack`, `DocsPluginPack`, and `GitHubPluginPack` against real temporary git repos.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use plugin_docs::DocsPluginPack;
use plugin_git::GitPluginPack;
use plugin_github::GitHubPluginPack;
use plugin_review_pack::response::{
    StructuredAnalyzerResponse, StructuredFinding, StructuredRuledOut, encode_analyzer_response,
};
use plugin_review_pack::{
    AnalyzerSpec, LlmBriefSynthesizer, LlmSkepticVerifierBackend, PLUGIN_ID_ARCHITECTURE,
    PLUGIN_ID_BUSYWORK, PLUGIN_ID_CONTRACTS, PLUGIN_ID_INTENT, PLUGIN_ID_LOGIC, PLUGIN_ID_SECURITY,
    PLUGIN_ID_SIMPLICITY, ReasoningStrategy, ReviewPluginPack, default_analyzer_specs,
    is_security_sensitive_path,
};
use serde::{Deserialize, Serialize};
use triage_git::CodePrDomain;
use triage_git::domain::{
    CodeAnchor, LinkedDoc, PrBlockingPolicy, PrEvent, PrFindingExt, PrOutboundAction, PrOutcome,
    PrPolicyExt, PrReviewContext, PrSeverity, PrSignalKind, PrTrigger,
};
use triage_llm::client::{
    ChatRequest, ChatResponse, ChatRole, MockLlmClient, ReasoningEffort, TokenUsage, ToolCall,
};
use triage_llm::shell::MockIsolation;
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience,
    ContextSection, TypedBlobStore,
};
use triage_proto::builtin::verifier::SkepticVerifierPostHook;
use triage_proto::domain::{Finding, GateMode, Policy, RuleMode, RulePolicy};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::isolation::{IsolatedOutput, IsolationPolicy, NetworkPolicy};
use triage_proto::keys::{
    Fingerprint, KeyError, PluginId, PluginVersion, RevisionKey, RuleId, RunId, SubjectKey,
};
use triage_proto::stages::{
    BriefStageInput, BriefSynthesizer, GatherPlugin, ReadOnlyContext, ReviewPlan, RunMeta,
    VerificationStatus,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static REPO_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempGitRepo {
    root: PathBuf,
}

impl TempGitRepo {
    fn create(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = REPO_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("triage-review-pack-{label}-{pid}-{nanos}-{seq}"));
        fs::create_dir_all(&root)?;
        let repo = Self { root };
        repo.git(&["init"])?;
        repo.git(&["config", "user.name", "Triage Test"])?;
        repo.git(&["config", "user.email", "triage@example.com"])?;
        Ok(repo)
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write_file(&self, rel: &str, content: &str) -> Result<(), Box<dyn std::error::Error>> {
        let full = self.root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(full, content)?;
        Ok(())
    }

    fn commit_all(&self, message: &str) -> Result<String, Box<dyn std::error::Error>> {
        self.git(&["add", "-A"])?;
        self.git(&["commit", "-m", message])?;
        self.git(&["rev-parse", "HEAD"])
    }

    fn git(&self, args: &[&str]) -> Result<String, Box<dyn std::error::Error>> {
        let output = Command::new("git")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .arg("-C")
            .arg(&self.root)
            .args(args)
            .output()?;
        if !output.status.success() {
            return Err(format!(
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        Ok(String::from_utf8(output.stdout)?.trim().to_owned())
    }
}

impl Drop for TempGitRepo {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn empty_analyzer_json() -> String {
    encode_analyzer_response(&StructuredAnalyzerResponse::default())
}

fn ok_response(content: impl Into<String>) -> ChatResponse {
    ChatResponse {
        content: content.into(),
        tool_calls: Vec::new(),
        usage: TokenUsage {
            input_tokens: 1_000,
            output_tokens: 120,
            cached_input_tokens: 800,
        },
    }
}

fn build_pr_trigger(
    repo_root: &Path,
    base_sha: &str,
    head_sha: &str,
    pr_title: &str,
    linked_docs: Vec<LinkedDoc>,
) -> Result<PrTrigger, Box<dyn std::error::Error>> {
    Ok(PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse("run-review-pack-1")?,
        repo: "acme/triage-demo".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse(head_sha)?,
        author: "alice".to_owned(),
        context: PrReviewContext {
            repo_root: repo_root.to_path_buf(),
            base_ref: base_sha.to_owned(),
            head_ref: head_sha.to_owned(),
            pr_title: pr_title.to_owned(),
            pr_body: "Hardens token handling and preserves API behavior.".to_owned(),
            linked_docs,
            changed_paths_override: None,
            review_round: 1,
        },
    })))
}

fn assert_nested_kv_prefixes(recorded: &[ChatRequest]) -> TestResult {
    let mut full_prefixes: Vec<(&str, &str)> = Vec::new();

    for req in recorded.iter().filter(|r| r.enable_shell_tool) {
        let msg0 = req.messages.first().ok_or("missing messages[0]")?;
        let msg1 = req.messages.get(1).ok_or("missing messages[1]")?;
        assert_eq!(msg0.role, ChatRole::System);
        assert_eq!(msg1.role, ChatRole::User);
        if msg1.content.contains("Intent, Necessity & Scope") {
            full_prefixes.push((PLUGIN_ID_INTENT, msg0.content.as_str()));
        } else if msg1.content.contains("Architecture, Patterns & Ownership") {
            full_prefixes.push((PLUGIN_ID_ARCHITECTURE, msg0.content.as_str()));
        } else if msg1.content.contains("Simplicity & Deletion Discipline") {
            full_prefixes.push((PLUGIN_ID_SIMPLICITY, msg0.content.as_str()));
        } else if msg1.content.contains("Busywork & Maintenance Drag") {
            full_prefixes.push((PLUGIN_ID_BUSYWORK, msg0.content.as_str()));
        } else if msg1.content.contains("Line-by-Line Logic") {
            full_prefixes.push((PLUGIN_ID_LOGIC, msg0.content.as_str()));
        } else if msg1.content.contains("Cross-File Contracts") {
            full_prefixes.push((PLUGIN_ID_CONTRACTS, msg0.content.as_str()));
        } else if msg1.content.contains("Systems & Security Audit") {
            full_prefixes.push((PLUGIN_ID_SECURITY, msg0.content.as_str()));
        }
    }

    assert!(
        full_prefixes
            .iter()
            .any(|(id, _)| *id == PLUGIN_ID_SECURITY)
    );
    assert!(full_prefixes.len() >= 7);

    let canonical_full = full_prefixes
        .first()
        .map(|(_, prefix)| *prefix)
        .ok_or("missing full prefix")?;
    for (name, prefix) in &full_prefixes {
        assert_eq!(
            prefix.as_bytes(),
            canonical_full.as_bytes(),
            "full analyzer {name} broke byte-for-byte full KV-cache prefix sharing"
        );
        assert!(prefix.contains("SEC-101"));
    }

    Ok(())
}

struct VerifierFixture {
    repo: TempGitRepo,
    base_sha: String,
    head_sha: String,
    payload: StructuredAnalyzerResponse,
    fp_keep: Fingerprint,
    fp_dismiss: Fingerprint,
}

fn build_verifier_fixture_repo(label: &str) -> Result<VerifierFixture, Box<dyn std::error::Error>> {
    let repo = TempGitRepo::create(label)?;
    let mut base_lines = String::new();
    for i in 1..=35 {
        let _ = writeln!(base_lines, "// line {i}");
    }
    base_lines
        .push_str("pub fn parse_port(raw: &str) -> u16 {\n    raw.parse().unwrap_or(80)\n}\n");
    repo.write_file("src/config.rs", &base_lines)?;
    let base_sha = repo.commit_all("initial config")?;

    let mut head_lines = String::new();
    for i in 1..=35 {
        let _ = writeln!(head_lines, "// line {i}");
    }
    head_lines.push_str(
        "pub fn parse_port(raw: &str) -> u16 {\n    if raw.is_empty() { return 443; }\n    raw.parse().unwrap_or(0)\n}\n",
    );
    repo.write_file("src/config.rs", &head_lines)?;
    let head_sha = repo.commit_all("update parse_port")?;

    let payload = StructuredAnalyzerResponse {
        findings: vec![
            StructuredFinding {
                kind: None,
                rule: "zero-port-fallback".to_owned(),
                title: "Invalid port falls back to zero".to_owned(),
                summary: "Malformed port strings silently bind port 0.".to_owned(),
                severity: PrSeverity::High,
                confidence_bps: 9_000,
                anchor: Some(CodeAnchor::single_line("src/config.rs", 38)),
                evidence: "raw.parse().unwrap_or(0)".to_owned(),
                fixes: Vec::new(),
            },
            StructuredFinding {
                kind: None,
                rule: "empty-input-panic".to_owned(),
                title: "Empty input unhandled".to_owned(),
                summary: "Empty string causes unexpected parse path.".to_owned(),
                severity: PrSeverity::Medium,
                confidence_bps: 7_000,
                anchor: Some(CodeAnchor::single_line("src/config.rs", 37)),
                evidence: "if raw.is_empty()".to_owned(),
                fixes: Vec::new(),
            },
        ],
        ruled_out: Vec::new(),
        notes: Vec::new(),
    };

    let rule_keep = RuleId::parse("triage.review.logic/zero-port-fallback")?;
    let fp_keep = Fingerprint::derive(
        &rule_keep,
        "src/config.rs",
        "38..=38:Invalid port falls back to zero",
    );
    let rule_dismiss = RuleId::parse("triage.review.logic/empty-input-panic")?;
    let fp_dismiss = Fingerprint::derive(
        &rule_dismiss,
        "src/config.rs",
        "37..=37:Empty input unhandled",
    );

    Ok(VerifierFixture {
        repo,
        base_sha,
        head_sha,
        payload,
        fp_keep,
        fp_dismiss,
    })
}

fn find_spec(plugin_id: &str) -> Result<AnalyzerSpec, Box<dyn std::error::Error>> {
    default_analyzer_specs()?
        .into_iter()
        .find(|s| s.plugin_id == plugin_id)
        .ok_or_else(|| format!("missing spec {plugin_id}").into())
}

#[test]
fn full_seven_analyzer_parallel_pipeline_shares_exact_nested_kv_prefixes() -> TestResult {
    let repo = TempGitRepo::create("kv-prefix")?;
    repo.write_file(
        "src/auth/token.rs",
        "pub fn verify(token: &str) -> bool {\n    token == \"legacy\"\n}\n",
    )?;
    let base_sha = repo.commit_all("initial auth token")?;

    repo.write_file(
        "src/auth/token.rs",
        "pub fn verify(token: &str) -> bool {\n    token.len() == 6 && token.as_bytes() == b\"legacy\"\n}\n",
    )?;
    let head_sha = repo.commit_all("update token check")?;

    // 7 parallel analyzers (one runs a read-only shell tool turn) + 1 brief turn = 9 LLM calls.
    let client = Arc::new(MockLlmClient::new(vec![
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_inspect".to_owned(),
                name: "shell".to_owned(),
                command: "rg -n verify src".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage {
                input_tokens: 1_000,
                output_tokens: 30,
                cached_input_tokens: 800,
            },
        },
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(
            "{\"summary\":\"All seven analyzers found zero defects on this change.\",\"open_questions\":[]}",
        ),
    ]));
    let isolation = Arc::new(MockIsolation::new(vec![IsolatedOutput {
        exit_code: 0,
        stdout: "src/auth/token.rs:1:pub fn verify(token: &str) -> bool {\n".to_owned(),
        stderr: String::new(),
        truncated: false,
        timed_out: false,
    }]));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(DocsPluginPack::new())?
        .with_pack(ReviewPluginPack::new(
            Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
            Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
            "qwen2.5-coder-32b",
        ))?
        .with_pack(GitHubPluginPack::new())?;

    let docs = vec![LinkedDoc {
        id: "SEC-101".to_owned(),
        title: "Constant-time token verification".to_owned(),
        source: "linear".to_owned(),
        content: "All bearer token comparisons must avoid early exit timing leaks.".to_owned(),
    }];
    let trigger = build_pr_trigger(
        repo.path(),
        &base_sha,
        &head_sha,
        "Harden token verification",
        docs,
    )?;

    let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
    assert_eq!(dispatch.reviews.len(), 1);
    let report = dispatch.reviews.first().ok_or("missing review report")?;

    let analyzer_ids: Vec<&str> = report
        .analyze
        .per_analyzer
        .iter()
        .map(|out| out.plugin_id.as_str())
        .collect();
    for expected in [
        PLUGIN_ID_INTENT,
        PLUGIN_ID_ARCHITECTURE,
        PLUGIN_ID_LOGIC,
        PLUGIN_ID_CONTRACTS,
        PLUGIN_ID_SECURITY,
        PLUGIN_ID_SIMPLICITY,
        PLUGIN_ID_BUSYWORK,
    ] {
        assert!(analyzer_ids.contains(&expected));
    }
    assert_eq!(
        isolation.recorded_command_strings(),
        vec!["rg -n verify src"]
    );

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 9);
    assert_nested_kv_prefixes(&recorded)?;

    let brief_req = recorded.last().ok_or("missing brief request")?;
    assert!(!brief_req.enable_shell_tool);
    assert!(brief_req.json_mode);
    Ok(())
}

#[test]
fn default_security_analyzer_runs_always_on_while_opt_in_path_filter_still_skips() -> TestResult {
    assert!(is_security_sensitive_path("src/auth/token.rs"));
    assert!(is_security_sensitive_path(".github/workflows/release.yml"));
    assert!(is_security_sensitive_path("db/migrations/002_users.sql"));
    assert!(!is_security_sensitive_path("src/math.rs"));
    assert!(!is_security_sensitive_path("src/author.rs"));

    let repo = TempGitRepo::create("no-sec")?;
    repo.write_file(
        "src/math.rs",
        "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
    )?;
    let base_sha = repo.commit_all("initial math")?;
    repo.write_file(
        "src/math.rs",
        "pub fn add(a: i32, b: i32) -> i32 {\n    a.saturating_add(b)\n}\n",
    )?;
    let head_sha = repo.commit_all("saturating add")?;

    // Default specs run all 7 lenses (including always-on security) + 1 brief = 8 LLM calls.
    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response("{\"summary\":\"This change uses saturating addition cleanly.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    // Deliberately omit DocsPluginPack to verify graceful code-only CI degradation.
    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen2.5-coder-32b",
            )
            .without_verifier(),
        )?
        .with_pack(GitHubPluginPack::new())?;

    let trigger = build_pr_trigger(
        repo.path(),
        &base_sha,
        &head_sha,
        "Use saturating add",
        Vec::new(),
    )?;
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        auto_merge_on_clean: true,
        ..PrPolicyExt::default()
    });
    let dispatch = engine.handle_trigger(trigger, &policy)?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 8);
    assert!(recorded.iter().filter(|r| r.enable_shell_tool).any(|r| {
        r.messages
            .get(1)
            .is_some_and(|m| m.content.contains("Systems & Security Audit"))
    }));

    let security_out = report
        .analyze
        .per_analyzer
        .iter()
        .find(|out| out.plugin_id.as_str() == PLUGIN_ID_SECURITY)
        .ok_or("missing security analyzer output")?;
    assert_eq!(security_out.findings.len(), 0);
    assert!(security_out.notes.iter().all(|n| !n.contains("skipped")));
    assert_eq!(report.analyze.verification, VerificationStatus::NotRun);

    let gate = report.action_gate.as_ref().ok_or("missing action gate")?;
    assert!(gate.emitted.iter().any(|action| matches!(
        action,
        PrOutboundAction::AutoMerge { repo, pr_number, .. }
            if repo == "acme/triage-demo" && *pr_number == 42
    )));

    assert_opt_in_security_filter_skips(repo.path(), &base_sha, &head_sha, isolation)
}

fn assert_opt_in_security_filter_skips(
    repo_root: &Path,
    base_sha: &str,
    head_sha: &str,
    isolation: Arc<MockIsolation>,
) -> TestResult {
    // Opt-in `only_when_security_paths: true` still skips non-security diffs with 0 LLM calls.
    let mut conditional_security = find_spec(PLUGIN_ID_SECURITY)?;
    assert!(!conditional_security.only_when_security_paths);
    conditional_security.only_when_security_paths = true;

    let opt_in_client = Arc::new(MockLlmClient::new(vec![ok_response(
        "{\"summary\":\"No security-sensitive paths changed.\"}",
    )]));
    let opt_in_engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&opt_in_client) as Arc<dyn triage_llm::LlmClient>,
                isolation as Arc<dyn triage_proto::Isolation>,
                "qwen2.5-coder-32b",
            )
            .with_specs(vec![conditional_security])
            .without_verifier(),
        )?;
    let opt_in_trigger = build_pr_trigger(
        repo_root,
        base_sha,
        head_sha,
        "Use saturating add",
        Vec::new(),
    )?;
    let opt_in_dispatch =
        opt_in_engine.handle_trigger(opt_in_trigger, &Policy::new(GateMode::Active))?;
    let opt_in_report = opt_in_dispatch
        .reviews
        .first()
        .ok_or("missing opt-in report")?;
    assert_eq!(opt_in_client.recorded_requests().len(), 1);
    let opt_in_sec = opt_in_report
        .analyze
        .per_analyzer
        .iter()
        .find(|out| out.plugin_id.as_str() == PLUGIN_ID_SECURITY)
        .ok_or("missing opt-in security output")?;
    assert!(opt_in_sec.notes.iter().any(|n| n.contains("skipped")));
    Ok(())
}

#[test]
fn conditional_security_analyzer_runs_when_security_path_changes() -> TestResult {
    let repo = TempGitRepo::create("with-sec")?;
    repo.write_file(
        "src/auth/token.rs",
        "pub fn check(t: &str) -> bool { !t.is_empty() }\n",
    )?;
    let base_sha = repo.commit_all("base token")?;
    repo.write_file(
        "src/auth/token.rs",
        "pub fn check(t: &str) -> bool { t.len() > 8 }\n",
    )?;
    let head_sha = repo.commit_all("head token")?;

    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(empty_analyzer_json()),
        ok_response("{\"summary\":\"Security check passed with zero findings.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen2.5-coder-32b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_SECURITY)?]),
        )?;

    let trigger = build_pr_trigger(
        repo.path(),
        &base_sha,
        &head_sha,
        "Tighten token length",
        Vec::new(),
    )?;
    let _ = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;

    let requests = client.recorded_requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests
            .first()
            .and_then(|r| r.messages.get(1))
            .is_some_and(|m| m.content.contains("Systems & Security Audit"))
    );
    Ok(())
}

#[test]
fn skeptic_verifier_preloads_25_line_excerpts_and_dismisses_disproven_finding() -> TestResult {
    let fixture = build_verifier_fixture_repo("verifier-ok")?;

    // Mix integer id (1) and stringified id ("2") to prove deterministic id -> Fingerprint mapping.
    let verifier_json = r#"{"verdicts":[{"id":1,"decision":"keep"},{"id":"2","decision":"dismiss","reason":"Line 37 returns 443 immediately on empty input."}]}"#;
    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(encode_analyzer_response(&fixture.payload)),
        ok_response(verifier_json),
        ok_response(
            "{\"summary\":\"One high-severity port fallback defect remains.\",\"open_questions\":[\"Should invalid ports return an error instead of 0?\"]}",
        ),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen2.5-coder-32b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_LOGIC)?]),
        )?
        .with_pack(GitHubPluginPack::new())?;

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;

    assert_eq!(
        report.analyze.verification,
        VerificationStatus::Verified {
            kept: 1,
            dismissed: 1,
        }
    );
    assert_eq!(report.analyze.findings.len(), 1);
    assert_eq!(
        report.analyze.findings.first().map(|f| &f.fingerprint),
        Some(&fixture.fp_keep)
    );

    let rule_dismiss = RuleId::parse("triage.review.logic/empty-input-panic")?;
    assert!(
        report
            .analyze
            .ruled_out
            .iter()
            .any(|ro| ro.rule_id == rule_dismiss && ro.reason.contains("Line 37 returns 443"))
    );

    // Confirm short numeric candidate IDs (not 64-hex hashes) and real +/-25 line excerpts
    // from disk (lines 13..=39) were pre-loaded into the prompt.
    let requests = client.recorded_requests();
    let verifier_req = requests.get(1).ok_or("missing verifier request")?;
    assert!(verifier_req.enable_shell_tool);
    let verifier_prompt = verifier_req
        .messages
        .get(1)
        .map(|m| m.content.as_str())
        .ok_or("missing verifier user prompt")?;
    assert!(verifier_prompt.contains("## Candidate #1\n- id: 1\n"));
    assert!(verifier_prompt.contains("## Candidate #2\n- id: 2\n"));
    assert!(!verifier_prompt.contains(fixture.fp_keep.as_str()));
    assert!(!verifier_prompt.contains(fixture.fp_dismiss.as_str()));
    assert!(verifier_prompt.contains("13: // line 13"));
    assert!(verifier_prompt.contains("37:     if raw.is_empty() { return 443; }"));
    assert!(verifier_prompt.contains("38:     raw.parse().unwrap_or(0)"));
    Ok(())
}

#[test]
fn skeptic_verifier_falls_back_fail_open_on_partial_and_malformed_output() -> TestResult {
    let fixture = build_verifier_fixture_repo("verifier-fallback")?;
    let logic_spec = find_spec(PLUGIN_ID_LOGIC)?;

    let partial_json = r#"{"verdicts":[{"id":1,"decision":"keep"}]}"#.to_owned();
    for bad_verifier_reply in [partial_json, "not valid json {{{".to_owned()] {
        let client = Arc::new(MockLlmClient::new(vec![
            ok_response(encode_analyzer_response(&fixture.payload)),
            ok_response(bad_verifier_reply.clone()),
            ok_response(bad_verifier_reply),
            ok_response("{\"summary\":\"Preserved both raw findings after verifier fallback.\"}"),
        ]));
        let isolation = Arc::new(MockIsolation::new(Vec::new()));

        let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
            .with_pack(GitPluginPack::new())?
            .with_pack(
                ReviewPluginPack::new(
                    Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                    Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                    "qwen2.5-coder-32b",
                )
                .with_specs(vec![logic_spec.clone()])
                .without_verifier_shell(),
            )?;

        let trigger = build_pr_trigger(
            fixture.repo.path(),
            &fixture.base_sha,
            &fixture.head_sha,
            "Update port parser",
            Vec::new(),
        )?;
        let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
        let report = dispatch.reviews.first().ok_or("missing review report")?;
        assert!(matches!(
            report.analyze.verification,
            VerificationStatus::FallbackPreservedRaw { raw_count: 2, .. }
        ));
        assert_eq!(report.analyze.findings.len(), 2);

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 4);
        let initial_verifier = recorded.get(1).ok_or("missing initial verifier request")?;
        assert!(!initial_verifier.enable_shell_tool);
        assert!(initial_verifier.json_mode);
        let repair_verifier = recorded.get(2).ok_or("missing verifier repair request")?;
        assert!(!repair_verifier.enable_shell_tool);
        assert!(repair_verifier.json_mode);
    }

    Ok(())
}

#[test]
fn skeptic_verifier_runs_shell_reproduction_via_isolation_before_verdicts() -> TestResult {
    let fixture = build_verifier_fixture_repo("verifier-shell-repro")?;
    let repro_cmd = "python3 -c 'print(\"empty->443, invalid->0\")'";
    let verifier_json = r#"{"verdicts":[{"id":1,"decision":"keep"},{"id":2,"decision":"dismiss","reason":"Observed repro output empty->443 confirms empty input returns 443."}]}"#;

    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(encode_analyzer_response(&fixture.payload)),
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "repro_1".to_owned(),
                name: "shell".to_owned(),
                command: repro_cmd.to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        },
        ok_response(verifier_json),
        ok_response("{\"summary\":\"One invalid-port fallback defect requires a fix.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(vec![IsolatedOutput {
        exit_code: 0,
        stdout: "empty->443, invalid->0\n".to_owned(),
        stderr: String::new(),
        truncated: false,
        timed_out: false,
    }]));

    let mut engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_LOGIC)?])
            .without_verifier(),
        )?;

    let backend = LlmSkepticVerifierBackend::new(
        Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
        "qwen4-35b-a3b",
    )
    .with_isolation(Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>)
    .with_reasoning_effort(Some(ReasoningEffort::High))
    .with_routine_reasoning_effort(Some(ReasoningEffort::Medium));
    engine
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(backend));

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;

    assert_eq!(
        report.analyze.verification,
        VerificationStatus::Verified {
            kept: 1,
            dismissed: 1,
        }
    );
    assert_eq!(isolation.recorded_command_strings(), vec![repro_cmd]);
    assert!(
        report
            .analyze
            .ruled_out
            .iter()
            .any(|ro| ro.reason.contains("Observed repro output empty->443"))
    );

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 4);
    let verifier_turn1 = recorded.get(1).ok_or("missing verifier turn 1")?;
    assert!(verifier_turn1.enable_shell_tool);
    assert_eq!(verifier_turn1.reasoning_effort, Some(ReasoningEffort::High));
    let sys_prompt = verifier_turn1
        .messages
        .first()
        .map_or("", |m| m.content.as_str());
    assert!(sys_prompt.contains("## Unified Diff"));
    let user_prompt = verifier_turn1
        .messages
        .get(1)
        .map_or("", |m| m.content.as_str());
    assert!(user_prompt.contains("### Skeptic Verifier Task"));
    assert!(user_prompt.contains("via `shell`"));
    assert!(user_prompt.contains("/tmp"));

    let verifier_turn2 = recorded.get(2).ok_or("missing verifier turn 2")?;
    assert!(verifier_turn2.enable_shell_tool);
    assert_eq!(
        verifier_turn2.reasoning_effort,
        Some(ReasoningEffort::Medium)
    );
    assert!(
        verifier_turn2
            .messages
            .iter()
            .any(|m| m.role == ChatRole::Tool && m.content.contains("empty->443, invalid->0"))
    );
    Ok(())
}

fn assert_hot_cache_verifier_repair(
    recorded: &[ChatRequest],
    initial_reply: &str,
    expected_err_hint: &str,
    expect_empty_previous: bool,
) -> TestResult {
    assert_eq!(recorded.len(), 5);
    let verifier_turn2 = recorded.get(2).ok_or("missing verifier turn 2 request")?;
    let repair_req = recorded.get(3).ok_or("missing verifier repair request")?;
    assert!(!repair_req.enable_shell_tool);
    assert!(repair_req.json_mode);
    assert_eq!(repair_req.reasoning_effort, Some(ReasoningEffort::High));

    // Hot-cache invariant: prior system prompt, evidence pack, and shell tool outputs stay intact.
    assert_eq!(
        repair_req.messages.get(..verifier_turn2.messages.len()),
        Some(verifier_turn2.messages.as_slice())
    );
    assert!(
        repair_req
            .messages
            .iter()
            .any(|m| m.role == ChatRole::Tool && m.content.contains("repro-checked"))
    );
    if expect_empty_previous {
        assert_eq!(repair_req.messages.len(), verifier_turn2.messages.len() + 1);
    } else {
        assert_eq!(repair_req.messages.len(), verifier_turn2.messages.len() + 2);
        let assistant_msg = repair_req
            .messages
            .get(verifier_turn2.messages.len())
            .ok_or("missing previous assistant message")?;
        assert_eq!(assistant_msg.role, ChatRole::Assistant);
        assert_eq!(assistant_msg.content, initial_reply);
    }

    let repair_user = repair_req
        .messages
        .last()
        .ok_or("missing repair user turn")?;
    assert_eq!(repair_user.role, ChatRole::User);
    assert!(repair_user.content.contains(expected_err_hint));
    assert!(repair_user.content.contains("1..=2"));
    Ok(())
}

#[test]
fn skeptic_verifier_recovers_via_hot_cache_repair_on_malformed_missing_and_empty_output()
-> TestResult {
    let fixture = build_verifier_fixture_repo("verifier-repair")?;
    let logic_spec = find_spec(PLUGIN_ID_LOGIC)?;
    let repro_cmd = "python3 -c 'print(\"repro-checked\")'";
    let valid_verdicts = r#"{"verdicts":[{"id":1,"decision":"keep"},{"id":2,"decision":"dismiss","reason":"Line 37 returns 443 on empty input."}]}"#;
    let partial_verdicts = r#"{"verdicts":[{"id":1,"decision":"keep"}]}"#;

    for (initial_reply, expected_err_hint, expect_empty_previous) in [
        ("Not valid verifier JSON {{{", "invalid JSON", false),
        (partial_verdicts, "missing candidate id(s): #2", false),
        ("", "previous response was empty", true),
    ] {
        let client = Arc::new(MockLlmClient::new(vec![
            ok_response(encode_analyzer_response(&fixture.payload)),
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "repro_repair".to_owned(),
                    name: "shell".to_owned(),
                    command: repro_cmd.to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage::default(),
            },
            ok_response(initial_reply),
            ok_response(valid_verdicts),
            ok_response("{\"summary\":\"One invalid-port fallback defect remains.\"}"),
        ]));
        let isolation = Arc::new(MockIsolation::new(vec![IsolatedOutput {
            exit_code: 0,
            stdout: "repro-checked\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        }]));

        let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
            .with_pack(GitPluginPack::new())?
            .with_pack(
                ReviewPluginPack::new(
                    Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                    Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                    "qwen4-35b-a3b",
                )
                .with_specs(vec![logic_spec.clone()])
                .with_reasoning_strategy(ReasoningStrategy::Uniform(ReasoningEffort::High)),
            )?;

        let trigger = build_pr_trigger(
            fixture.repo.path(),
            &fixture.base_sha,
            &fixture.head_sha,
            "Update port parser",
            Vec::new(),
        )?;
        let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
        let report = dispatch.reviews.first().ok_or("missing review report")?;

        assert_eq!(
            report.analyze.verification,
            VerificationStatus::Verified {
                kept: 1,
                dismissed: 1,
            }
        );
        assert_eq!(report.analyze.findings.len(), 1);
        assert_eq!(
            report.analyze.findings.first().map(|f| &f.fingerprint),
            Some(&fixture.fp_keep)
        );
        assert_hot_cache_verifier_repair(
            &client.recorded_requests(),
            initial_reply,
            expected_err_hint,
            expect_empty_previous,
        )?;
    }

    Ok(())
}

fn build_sorting_findings() -> Result<Vec<Finding<CodePrDomain>>, Box<dyn std::error::Error>> {
    let mut findings = Vec::new();
    for idx in 0..10u32 {
        let (rule_name, severity) = match idx {
            7 => ("triage.review.logic/block-low-weight", PrSeverity::Low),
            8 => ("triage.review.logic/block-high-weight", PrSeverity::Medium),
            9 => ("triage.review.logic/comment-critical", PrSeverity::Critical),
            _ => ("triage.review.logic/comment-medium", PrSeverity::Medium),
        };
        let rule_id = RuleId::parse(rule_name)?;
        let fp = Fingerprint::derive(&rule_id, "src/app.rs", &format!("line-{idx}"));
        findings.push(Finding {
            rule_id,
            fingerprint: fp,
            title: format!("Finding {idx}"),
            summary: format!("Detail for finding {idx}."),
            anchor: Some(CodeAnchor::single_line("src/app.rs", idx + 1)),
            confidence_bps: 8_500,
            ext: PrFindingExt {
                kind: PrSignalKind::Defect,
                severity,
                evidence: format!("line {idx}"),
                fixes: Vec::new(),
            },
        });
    }
    Ok(findings)
}

#[test]
fn brief_synthesizer_has_zero_caps_sorts_deterministically_and_honors_blocking_policy() -> TestResult
{
    let plan = ReviewPlan {
        run_id: RunId::parse("run-brief-sort")?,
        subject: SubjectKey::parse("github:acme/repo#7")?,
        revision: RevisionKey::parse("deadbeef")?,
        review: PrReviewContext {
            repo_root: PathBuf::from("."),
            base_ref: "main".to_owned(),
            head_ref: "HEAD".to_owned(),
            pr_title: "Refactor".to_owned(),
            pr_body: String::new(),
            linked_docs: Vec::new(),
            changed_paths_override: None,
            review_round: 1,
        },
    };
    let base_policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(
            RuleId::parse("triage.review.logic/block-low-weight")?,
            RulePolicy::new(RuleMode::Block, 5_000),
        )
        .with_exact_rule(
            RuleId::parse("triage.review.logic/block-high-weight")?,
            RulePolicy::new(RuleMode::Block, 15_000),
        )
        .with_exact_rule(
            RuleId::parse("triage.review.logic/comment-critical")?,
            RulePolicy::new(RuleMode::Comment, 10_000),
        );
    let input = BriefStageInput {
        findings: build_sorting_findings()?,
        ruled_out: Vec::new(),
        verification: VerificationStatus::Verified {
            kept: 10,
            dismissed: 0,
        },
        failed_analyzers: Vec::new(),
    };

    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(
            "{\"summary\":\"Ten findings require attention.\",\"open_questions\":[\"Confirm rollout plan.\"]}",
        ),
        ok_response("{\"summary\":\"Blocking defects found.\"}"),
    ]));
    let synth = LlmBriefSynthesizer::new(
        Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
        "qwen2.5-coder-32b",
    );

    let advisory_policy = base_policy.clone().with_ext(PrPolicyExt {
        blocking_policy: PrBlockingPolicy::AdvisoryOnly,
        ..PrPolicyExt::default()
    });
    let advisory_ctx = ReadOnlyContext::new(
        RunMeta::from_plan(plan.clone(), advisory_policy.snapshot()),
        TypedBlobStore::new(),
    );
    let advisory_brief = synth.synthesize(&input, &advisory_ctx)?;
    assert!(!advisory_brief.blocking);
    assert_eq!(advisory_brief.outcome, PrOutcome::AuthorFix);
    assert_eq!(advisory_brief.findings.len(), 10);
    assert_eq!(advisory_brief.open_questions, vec!["Confirm rollout plan."]);

    let top3: Vec<&str> = advisory_brief
        .findings
        .iter()
        .take(3)
        .map(|bf| bf.finding.rule_id.as_str())
        .collect();
    assert_eq!(
        top3,
        vec![
            "triage.review.logic/block-high-weight",
            "triage.review.logic/block-low-weight",
            "triage.review.logic/comment-critical",
        ]
    );

    let strict_policy = base_policy.with_ext(PrPolicyExt {
        blocking_policy: PrBlockingPolicy::BlockRulesOnly,
        ..PrPolicyExt::default()
    });
    let strict_ctx = ReadOnlyContext::new(
        RunMeta::from_plan(plan, strict_policy.snapshot()),
        TypedBlobStore::new(),
    );
    let strict_brief = synth.synthesize(&input, &strict_ctx)?;
    assert!(strict_brief.blocking);
    assert_eq!(strict_brief.findings.len(), 10);
    Ok(())
}

fn assert_security_adaptive_efforts(trigger: PrTrigger) -> TestResult {
    let security_spec = find_spec(PLUGIN_ID_SECURITY)?;
    assert!(!security_spec.only_when_security_paths);
    assert_eq!(
        security_spec.adaptive_reasoning_effort(),
        (ReasoningEffort::High, Some(ReasoningEffort::Medium))
    );

    let sec_client = Arc::new(MockLlmClient::new(vec![
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "s1".to_owned(),
                name: "shell".to_owned(),
                command: "rg -n parse_port src".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        },
        ok_response(empty_analyzer_json()),
        ok_response("{\"summary\":\"No security defects found.\"}"),
    ]));
    let sec_isolation = Arc::new(MockIsolation::new(vec![IsolatedOutput {
        exit_code: 0,
        stdout: "src/config.rs:36:pub fn parse_port\n".to_owned(),
        stderr: String::new(),
        truncated: false,
        timed_out: false,
    }]));
    let sec_engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&sec_client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&sec_isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![security_spec])
            .with_reasoning_strategy(ReasoningStrategy::Adaptive)
            .without_verifier(),
        )?;
    let _ = sec_engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;

    let sec_recorded = sec_client.recorded_requests();
    assert_eq!(sec_recorded.len(), 3);
    let security_efforts: Vec<Option<ReasoningEffort>> = sec_recorded
        .iter()
        .take(2)
        .map(|req| req.reasoning_effort)
        .collect();
    assert_eq!(
        security_efforts,
        vec![Some(ReasoningEffort::High), Some(ReasoningEffort::Medium)]
    );
    Ok(())
}

#[test]
fn adaptive_reasoning_sets_per_role_efforts_across_lenses_verifier_and_brief() -> TestResult {
    let fixture = build_verifier_fixture_repo("adaptive-effort")?;
    let verifier_json = r#"{"verdicts":[{"id":1,"decision":"keep"},{"id":2,"decision":"keep"}]}"#;

    let client = Arc::new(MockLlmClient::new(vec![
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "c1".to_owned(),
                name: "shell".to_owned(),
                command: "git log -n 3".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        },
        ok_response(encode_analyzer_response(&fixture.payload)),
        ok_response(verifier_json),
        ok_response("{\"summary\":\"Adaptive reasoning completed.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(vec![IsolatedOutput {
        exit_code: 0,
        stdout: "abc123 update parse_port\n".to_owned(),
        stderr: String::new(),
        truncated: false,
        timed_out: false,
    }]));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_LOGIC)?])
            .with_reasoning_strategy(ReasoningStrategy::Adaptive),
        )?;

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let _ = engine.handle_trigger(trigger.clone(), &Policy::new(GateMode::Active))?;

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 4);

    let mut logic_efforts = Vec::new();
    let mut verifier_effort = None;
    let mut brief_effort = None;

    for req in &recorded {
        let sys = req.messages.first().map_or("", |m| m.content.as_str());
        let user = req.messages.get(1).map_or("", |m| m.content.as_str());
        if user.contains("### Skeptic Verifier Task") {
            verifier_effort = Some(req.reasoning_effort);
        } else if sys.starts_with("You are the Triage Brief Synthesizer.") {
            brief_effort = Some(req.reasoning_effort);
        } else if user.contains("Line-by-Line Logic") {
            logic_efforts.push(req.reasoning_effort);
        }
    }

    assert_eq!(
        logic_efforts,
        vec![Some(ReasoningEffort::Medium), Some(ReasoningEffort::Medium)]
    );
    assert_eq!(verifier_effort, Some(Some(ReasoningEffort::High)));
    assert_eq!(brief_effort, Some(Some(ReasoningEffort::Medium)));

    assert_security_adaptive_efforts(trigger.clone())?;
    assert_explicit_reasoning_propagates_to_brief(trigger)
}

fn assert_explicit_reasoning_propagates_to_brief(trigger: PrTrigger) -> TestResult {
    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(empty_analyzer_json()),
        ok_response("{\"summary\":\"Explicit reasoning completed.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));
    let mut agent_config = triage_llm::agent::AgentLoopConfig::new("qwen4-35b-a3b");
    agent_config.reasoning_effort = Some(ReasoningEffort::High);
    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_agent_config(agent_config)
            .with_specs(vec![find_spec(PLUGIN_ID_LOGIC)?])
            .with_reasoning_strategy(ReasoningStrategy::Explicit)
            .without_verifier(),
        )?;
    let _ = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 2);
    let brief_req = recorded.last().ok_or("missing brief request")?;
    assert_eq!(brief_req.reasoning_effort, Some(ReasoningEffort::High));
    Ok(())
}

#[test]
fn brief_synthesizer_emits_route_to_person_and_preserves_default_outcomes() -> TestResult {
    let plan = ReviewPlan {
        run_id: RunId::parse("run-brief-route")?,
        subject: SubjectKey::parse("github:acme/repo#9")?,
        revision: RevisionKey::parse("cafebabe")?,
        review: PrReviewContext {
            repo_root: PathBuf::from("."),
            base_ref: "main".to_owned(),
            head_ref: "HEAD".to_owned(),
            pr_title: "Update billing retention policy".to_owned(),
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

    let empty_input = BriefStageInput {
        findings: Vec::new(),
        ruled_out: Vec::new(),
        verification: VerificationStatus::NotRun,
        failed_analyzers: Vec::new(),
    };
    let rule_id = RuleId::parse("triage.review.intent/policy-change")?;
    let finding_input = BriefStageInput {
        findings: vec![Finding {
            rule_id: rule_id.clone(),
            fingerprint: Fingerprint::derive(&rule_id, "src/billing.rs", "retention"),
            title: "Retention window shortened".to_owned(),
            summary: "Audit logs drop after 7 days instead of 365 days.".to_owned(),
            anchor: Some(CodeAnchor::single_line("src/billing.rs", 12)),
            confidence_bps: 9_000,
            ext: PrFindingExt {
                kind: PrSignalKind::IntentDrift,
                severity: PrSeverity::High,
                evidence: "const RETENTION_DAYS: u32 = 7;".to_owned(),
                fixes: Vec::new(),
            },
        }],
        ruled_out: Vec::new(),
        verification: VerificationStatus::Verified {
            kept: 1,
            dismissed: 0,
        },
        failed_analyzers: Vec::new(),
    };

    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(
            "{\"summary\":\"Requires legal sign-off before shortening retention.\",\"open_questions\":[\"Has Legal approved 7-day audit retention?\"],\"route_to_person\":{\"owner\":\"Legal & Compliance\",\"reason\":\"Unapproved audit log retention reduction.\"}}",
        ),
        ok_response(
            "{\"summary\":\"Policy exception needs product approval.\",\"route_to_person\":{\"owner\":\"Product Lead\",\"reason\":\"Changes customer-facing billing guarantee.\"}}",
        ),
        ok_response("{\"summary\":\"No issues found.\",\"route_to_person\":null}"),
        ok_response("{\"summary\":\"Fix the retention constant before merge.\"}"),
    ]));
    let synth = LlmBriefSynthesizer::new(
        Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
        "qwen2.5-coder-32b",
    );

    let routed_from_pass = synth.synthesize(&empty_input, &ctx)?;
    assert_eq!(
        routed_from_pass.outcome,
        PrOutcome::RouteToPerson {
            owner: "Legal & Compliance".to_owned(),
            reason: "Unapproved audit log retention reduction.".to_owned(),
        }
    );
    assert_eq!(
        routed_from_pass.open_questions,
        vec!["Has Legal approved 7-day audit retention?"]
    );

    let routed_from_fix = synth.synthesize(&finding_input, &ctx)?;
    assert_eq!(
        routed_from_fix.outcome,
        PrOutcome::RouteToPerson {
            owner: "Product Lead".to_owned(),
            reason: "Changes customer-facing billing guarantee.".to_owned(),
        }
    );

    let pass_brief = synth.synthesize(&empty_input, &ctx)?;
    assert_eq!(pass_brief.outcome, PrOutcome::Pass);

    let fix_brief = synth.synthesize(&finding_input, &ctx)?;
    assert_eq!(fix_brief.outcome, PrOutcome::AuthorFix);
    Ok(())
}

#[test]
fn analyzer_and_brief_recover_from_invalid_json_via_single_repair_turn() -> TestResult {
    let fixture = build_verifier_fixture_repo("json-repair")?;

    let malformed_analyzer = "Found a zero-port fallback bug but omitted JSON structure.";
    let repaired_analyzer = r#"{"findings":[{"rule":"zero-port-fallback","title":"Invalid port falls back to zero","summary":"Malformed port strings silently bind port 0.","severity":"high","confidence_bps":9000,"anchor":{"path":"src/config.rs","start_line":38,"end_line":38},"evidence":"raw.parse().unwrap_or(0)","fixes":[]}],"ruled_out":[],"notes":"repaired via single turn"}"#;
    let malformed_brief = "Not a JSON brief payload.";
    let repaired_brief = r#"{"summary":"One port fallback bug requires a fix.","open_questions":"Should invalid ports return an error?"}"#;

    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(malformed_analyzer),
        ok_response(repaired_analyzer),
        ok_response(malformed_brief),
        ok_response(repaired_brief),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_LOGIC)?])
            .with_reasoning_strategy(ReasoningStrategy::Uniform(ReasoningEffort::Medium))
            .without_verifier(),
        )?;

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;

    assert_eq!(report.analyze.findings.len(), 1);
    let analyzer_out = report
        .analyze
        .per_analyzer
        .iter()
        .find(|out| out.plugin_id.as_str() == PLUGIN_ID_LOGIC)
        .ok_or("missing logic analyzer output")?;
    assert!(
        analyzer_out
            .notes
            .iter()
            .any(|note| note == "repaired via single turn")
    );
    let brief = report.brief.as_ref().ok_or("missing brief")?;
    assert_eq!(brief.summary, "One port fallback bug requires a fix.");
    assert_eq!(
        brief.open_questions,
        vec!["Should invalid ports return an error?"]
    );

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 4);

    let analyzer_initial = recorded.first().ok_or("missing initial analyzer request")?;
    let analyzer_repair = recorded.get(1).ok_or("missing analyzer repair request")?;
    assert_hot_repair_turn(analyzer_initial, analyzer_repair, malformed_analyzer)?;

    let brief_initial = recorded.get(2).ok_or("missing initial brief request")?;
    let brief_repair = recorded.get(3).ok_or("missing brief repair request")?;
    assert_hot_repair_turn(brief_initial, brief_repair, malformed_brief)?;
    Ok(())
}

fn assert_hot_repair_turn(
    initial: &ChatRequest,
    repair: &ChatRequest,
    malformed: &str,
) -> TestResult {
    assert!(!repair.enable_shell_tool);
    assert!(repair.json_mode);
    assert_eq!(repair.reasoning_effort, Some(ReasoningEffort::Medium));
    assert_eq!(
        repair.messages.get(..initial.messages.len()),
        Some(initial.messages.as_slice())
    );
    let assistant = repair
        .messages
        .get(2)
        .ok_or("missing malformed assistant reply")?;
    assert_eq!(assistant.role, ChatRole::Assistant);
    assert_eq!(assistant.content, malformed);
    let user = repair
        .messages
        .last()
        .ok_or("missing repair user message")?;
    assert_eq!(user.role, ChatRole::User);
    assert!(user.content.contains("failed schema validation"));
    Ok(())
}

#[test]
fn analyzer_empty_final_output_repairs_with_full_tool_conversation_context() -> TestResult {
    let fixture = build_verifier_fixture_repo("empty-json-repair")?;
    let repaired_analyzer =
        r#"{"findings":[],"ruled_out":[],"notes":["synthesized after empty final turn"]}"#;

    let client = Arc::new(MockLlmClient::new(vec![
        ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_read".to_owned(),
                name: "shell".to_owned(),
                command: "sed -n '35,40p' src/config.rs".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        },
        ok_response(""),
        ok_response(repaired_analyzer),
        ok_response("{\"summary\":\"No defects confirmed.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(vec![IsolatedOutput {
        exit_code: 0,
        stdout: "37: if raw.is_empty() { return 443; }\n".to_owned(),
        stderr: String::new(),
        truncated: false,
        timed_out: false,
    }]));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_CONTRACTS)?])
            .without_verifier(),
        )?;

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;

    let contracts_out = report
        .analyze
        .per_analyzer
        .iter()
        .find(|out| out.plugin_id.as_str() == PLUGIN_ID_CONTRACTS)
        .ok_or("missing contracts analyzer output")?;
    assert!(
        contracts_out
            .notes
            .iter()
            .any(|note| note == "synthesized after empty final turn")
    );

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 4);
    let turn2 = recorded.get(1).ok_or("missing turn 2 request")?;
    let repair = recorded.get(2).ok_or("missing repair request")?;
    assert!(!repair.enable_shell_tool);
    assert!(repair.json_mode);
    // Exact conversation history (system prefix + lens + tool call + tool output) stays hot,
    // without inserting an empty assistant message.
    assert_eq!(repair.messages.len(), turn2.messages.len() + 1);
    assert_eq!(
        repair.messages.get(..turn2.messages.len()),
        Some(turn2.messages.as_slice())
    );
    assert!(
        repair
            .messages
            .iter()
            .any(|m| m.role == ChatRole::Tool && m.content.contains("return 443"))
    );
    let repair_user = repair.messages.last().ok_or("missing repair user turn")?;
    assert_eq!(repair_user.role, ChatRole::User);
    assert!(repair_user.content.contains("previous response was empty"));
    Ok(())
}

macro_rules! define_section_artifact {
    ($name:ident, $member:literal, $schema:literal, $audience:expr) => {
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        struct $name(String);

        impl ArtifactSpec for $name {
            const PLUGIN: &'static str = "test.custom_sections";
            const NAME: &'static str = $member;
            const SCHEMA: &'static str = $schema;
            const AUDIENCE: Audience = $audience;
        }
    };
}

define_section_artifact!(
    CustomLeanDepsArtifact,
    "a_dep_delta",
    "test.custom_sections.deps.v1",
    Audience::Lean
);
define_section_artifact!(
    CustomBlankArtifact,
    "b_blank",
    "test.custom_sections.blank.v1",
    Audience::Lean
);
define_section_artifact!(
    CustomLeanGraphArtifact,
    "c_code_graph",
    "test.custom_sections.graph.v1",
    Audience::Lean
);
define_section_artifact!(
    CustomFullNotesArtifact,
    "d_arch_notes",
    "test.custom_sections.arch.v1",
    Audience::Full
);

struct CustomSectionsGatherer {
    id: PluginId,
    version: PluginVersion,
}

impl CustomSectionsGatherer {
    fn new() -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("test.custom_sections")?,
            version: PluginVersion::parse("0.1.0")?,
        })
    }
}

impl GatherPlugin<CodePrDomain> for CustomSectionsGatherer {
    fn id(&self) -> PluginId {
        self.id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![
            CustomLeanDepsArtifact::descriptor()?,
            CustomBlankArtifact::descriptor()?,
            CustomLeanGraphArtifact::descriptor()?,
            CustomFullNotesArtifact::descriptor()?,
        ])
    }

    fn gather(&self, _meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        builder.put_with_section(
            &CustomLeanDepsArtifact("serde".to_owned()),
            ContextSection::new("Dependency Deltas", "| cargo | serde | 1.0 |"),
        )?;
        builder.put_with_section(
            &CustomBlankArtifact("empty".to_owned()),
            ContextSection::new("Empty Section", "   \n "),
        )?;
        builder.put_with_section(
            &CustomLeanGraphArtifact("rust".to_owned()),
            ContextSection::new("Code Graph", "Languages loaded: rust"),
        )?;
        builder.put_with_section(
            &CustomFullNotesArtifact("arch".to_owned()),
            ContextSection::new("Architecture Notes", "Service owns port validation."),
        )?;
        Ok(builder.finish())
    }
}

#[test]
fn self_describing_context_sections_auto_flow_with_strict_audience_isolation() -> TestResult {
    let fixture = build_verifier_fixture_repo("auto-context-sections")?;
    let empty_analyzer = encode_analyzer_response(&StructuredAnalyzerResponse::default());
    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(&empty_analyzer),
        ok_response(&empty_analyzer),
        ok_response("{\"summary\":\"Clean review.\",\"open_questions\":[]}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let mut lean_spec = find_spec(PLUGIN_ID_SECURITY)?;
    lean_spec.scope = triage_proto::artifact::ContextScope::LeanOnly;
    let mut engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(DocsPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![lean_spec, find_spec(PLUGIN_ID_INTENT)?])
            .without_verifier(),
        )?;
    engine.add_gather_plugin(CustomSectionsGatherer::new()?);

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        vec![LinkedDoc {
            id: "ADR-042".to_owned(),
            title: "Port validation".to_owned(),
            source: "docs".to_owned(),
            content: "Invalid ports must return a typed error.".to_owned(),
        }],
    )?;
    let _dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 3);

    let mut lean_sys = None;
    let mut full_sys = None;
    for req in recorded.iter().take(2) {
        let sys = req.messages.first().map_or("", |m| m.content.as_str());
        if sys.contains("## Linked Context Documents") {
            full_sys = Some(sys);
        } else {
            lean_sys = Some(sys);
        }
    }
    let lean = lean_sys.ok_or("missing lean lens system prompt")?;
    let full = full_sys.ok_or("missing full lens system prompt")?;

    // LeanOnly automatically gets Lean sections in sorted key order, never Full sections.
    assert!(lean.contains("## Workspace Resource Map"));
    assert!(lean.contains("Unified Diff, Dependency Deltas, Code Graph, Git & Stack Lineage\n"));
    assert!(!lean.contains("Empty Section"));
    assert!(lean.contains("## Dependency Deltas\n| cargo | serde | 1.0 |"));
    assert!(lean.contains("## Code Graph\nLanguages loaded: rust"));
    assert!(!lean.contains("## Empty Section"));
    assert!(!lean.contains("## Architecture Notes"));
    assert!(!lean.contains("Service owns port validation."));

    // Full lens shares byte-identical lean prefix, then Linked Context Documents, then Full sections.
    assert!(full.starts_with(lean));
    assert!(full.contains("## Architecture Notes\nService owns port validation."));
    let dep_pos = full
        .find("## Dependency Deltas")
        .ok_or("missing Dependency Deltas in full prompt")?;
    let graph_pos = full
        .find("## Code Graph")
        .ok_or("missing Code Graph in full prompt")?;
    let docs_pos = full
        .find("## Linked Context Documents")
        .ok_or("missing Linked Context Documents in full prompt")?;
    let full_sec_pos = full
        .find("## Architecture Notes")
        .ok_or("missing Architecture Notes in full prompt")?;
    assert!(dep_pos < graph_pos && graph_pos < docs_pos && docs_pos < full_sec_pos);
    Ok(())
}

#[test]
fn review_plugin_pack_enforces_network_isolation_policy_by_default() -> TestResult {
    let client: Arc<dyn triage_llm::LlmClient> = Arc::new(MockLlmClient::new(Vec::new()));
    let public_net_policy = IsolationPolicy {
        network: NetworkPolicy::PublicNoPrivateIps,
        ..IsolationPolicy::read_only_offline()
    };
    let public_isolation: Arc<dyn triage_proto::Isolation> =
        Arc::new(MockIsolation::new(Vec::new()).with_policy(public_net_policy));

    let rejected = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router()).with_pack(
        ReviewPluginPack::new(
            Arc::clone(&client),
            Arc::clone(&public_isolation),
            "qwen4-35b-a3b",
        ),
    );
    match rejected {
        Err(StageError::InvalidPipelineConfiguration { reason }) => {
            assert!(reason.contains("NetworkPolicy::Denied"));
            assert!(reason.contains("PublicNoPrivateIps"));
        }
        Ok(_) => return Err("expected PublicNoPrivateIps isolation to be rejected".into()),
        Err(other) => return Err(format!("unexpected error variant: {other:?}").into()),
    }

    let allowlist_isolation: Arc<dyn triage_proto::Isolation> =
        Arc::new(MockIsolation::new(Vec::new()).with_policy(IsolationPolicy {
            network: NetworkPolicy::Allowlist(vec!["api.github.com".to_owned()]),
            ..IsolationPolicy::read_only_offline()
        }));
    assert!(matches!(
        TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router()).with_pack(
            ReviewPluginPack::new(Arc::clone(&client), allowlist_isolation, "qwen4-35b-a3b"),
        ),
        Err(StageError::InvalidPipelineConfiguration { .. })
    ));

    // Explicitly opting into network egress accepts PublicNoPrivateIps.
    let _allowed_engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(
            ReviewPluginPack::new(Arc::clone(&client), public_isolation, "qwen4-35b-a3b")
                .with_allow_network(true),
        )?;

    // Default read-only offline isolation (NetworkPolicy::Denied) succeeds without opt-in.
    let offline_isolation: Arc<dyn triage_proto::Isolation> =
        Arc::new(MockIsolation::new(Vec::new()));
    let _offline_engine =
        TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router()).with_pack(
            ReviewPluginPack::new(client, offline_isolation, "qwen4-35b-a3b"),
        )?;
    Ok(())
}

#[test]
fn followup_review_round_appends_user_prompt_focus_without_mutating_system_prefix() -> TestResult {
    let fixture = build_verifier_fixture_repo("followup-round")?;
    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(empty_analyzer_json()),
        ok_response("{\"summary\":\"Round 1 clean.\"}"),
        ok_response(empty_analyzer_json()),
        ok_response("{\"summary\":\"Round 2 clean.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_LOGIC)?])
            .without_verifier(),
        )?;

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let round1_trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let _ = engine.handle_trigger(round1_trigger.clone(), &policy)?;

    let PrTrigger::PrOpened(mut round2_ev) = round1_trigger else {
        return Err("expected PrTrigger::PrOpened".into());
    };
    round2_ev.run_id = RunId::parse("run-review-pack-2")?;
    round2_ev.context.review_round = 2;
    let _ = engine.handle_trigger(PrTrigger::PrSynchronized(round2_ev), &policy)?;

    let analyzer_reqs: Vec<ChatRequest> = client
        .recorded_requests()
        .into_iter()
        .filter(|req| req.enable_shell_tool)
        .collect();
    assert_eq!(analyzer_reqs.len(), 2);

    let r1 = analyzer_reqs.first().ok_or("missing round 1 request")?;
    let r2 = analyzer_reqs.get(1).ok_or("missing round 2 request")?;
    let r1_sys = r1
        .messages
        .first()
        .ok_or("missing r1 system")?
        .content
        .as_str();
    let r2_sys = r2
        .messages
        .first()
        .ok_or("missing r2 system")?
        .content
        .as_str();
    let r1_user = r1
        .messages
        .get(1)
        .ok_or("missing r1 user")?
        .content
        .as_str();
    let r2_user = r2
        .messages
        .get(1)
        .ok_or("missing r2 user")?
        .content
        .as_str();

    assert_eq!(r1_sys.as_bytes(), r2_sys.as_bytes());
    assert!(!r1_user.contains("Follow-up review round"));
    assert!(r2_user.starts_with(r1_user));
    assert!(r2_user.contains(
        "Follow-up review round 2: verify fixes for prior findings and report only concrete regressions introduced in this revision."
    ));
    Ok(())
}

#[test]
fn verifier_shares_exact_full_system_prompt_and_reads_head_ref_blobs() -> TestResult {
    let fixture = build_verifier_fixture_repo("verifier-kv-head-ref")?;
    // Dirty the working tree after head_sha commit to prove pre-loaded excerpts read git head_ref.
    fixture
        .repo
        .write_file("src/config.rs", "// STALE WORKING TREE CONTENT\n")?;

    let verifier_json = r#"{"verdicts":[{"id":1,"decision":"keep"},{"id":2,"decision":"dismiss","reason":"Line 37 returns 443 immediately on empty input."}]}"#;
    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(encode_analyzer_response(&fixture.payload)),
        ok_response(verifier_json),
        ok_response("{\"summary\":\"One invalid-port fallback defect remains.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(DocsPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![find_spec(PLUGIN_ID_INTENT)?]),
        )?;

    let docs = vec![LinkedDoc {
        id: "SPEC-901".to_owned(),
        title: "Port Fallback Rules".to_owned(),
        source: "linear".to_owned(),
        content: "Invalid ports must not silently bind zero.".to_owned(),
    }];
    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        docs,
    )?;
    let _ = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;

    let recorded = client.recorded_requests();
    assert_eq!(recorded.len(), 3);
    let intent_req = recorded.first().ok_or("missing intent request")?;
    let verifier_req = recorded.get(1).ok_or("missing verifier request")?;
    let brief_req = recorded.get(2).ok_or("missing brief request")?;

    let intent_sys = intent_req
        .messages
        .first()
        .ok_or("missing intent system prompt")?
        .content
        .as_str();
    let verifier_sys = verifier_req
        .messages
        .first()
        .ok_or("missing verifier system prompt")?
        .content
        .as_str();
    assert_eq!(
        verifier_sys.as_bytes(),
        intent_sys.as_bytes(),
        "verifier messages[0] must match Full analyzer messages[0] byte-for-byte"
    );
    assert!(verifier_sys.contains("SPEC-901"));
    assert!(verifier_sys.contains("## Unified Diff"));

    let verifier_user = verifier_req
        .messages
        .get(1)
        .ok_or("missing verifier user prompt")?
        .content
        .as_str();
    assert!(verifier_user.contains("### Skeptic Verifier Task"));
    assert!(verifier_user.contains("38:     raw.parse().unwrap_or(0)"));
    assert!(!verifier_user.contains("STALE WORKING TREE CONTENT"));

    let brief_user = brief_req
        .messages
        .get(1)
        .ok_or("missing brief user prompt")?
        .content
        .as_str();
    assert!(brief_user.contains("## Changed Files (1)"));
    assert!(brief_user.contains("- src/config.rs"));
    Ok(())
}

#[test]
fn simplicity_and_busywork_lenses_clamp_severity_to_low_and_never_block_escalate_critical()
-> TestResult {
    let fixture = build_verifier_fixture_repo("advisory-clamp")?;
    let simplicity = find_spec(PLUGIN_ID_SIMPLICITY)?;
    let busywork = find_spec(PLUGIN_ID_BUSYWORK)?;
    assert_eq!(simplicity.max_turns, None);
    assert_eq!(simplicity.max_severity, Some(PrSeverity::Low));
    assert_eq!(busywork.max_turns, None);
    assert_eq!(busywork.max_severity, Some(PrSeverity::Low));

    let critical_payload = StructuredAnalyzerResponse {
        findings: vec![StructuredFinding {
            kind: None,
            rule: "parallel-wrapper".to_owned(),
            title: "Duplicates existing helper".to_owned(),
            summary: "Adds a wrapper duplicating an existing helper.".to_owned(),
            severity: PrSeverity::Critical,
            confidence_bps: 8_800,
            anchor: Some(CodeAnchor::single_line("src/config.rs", 37)),
            evidence: "if raw.is_empty()".to_owned(),
            fixes: Vec::new(),
        }],
        ruled_out: Vec::new(),
        notes: Vec::new(),
    };
    let high_payload = StructuredAnalyzerResponse {
        findings: vec![StructuredFinding {
            kind: None,
            rule: "speculative-knob".to_owned(),
            title: "Unused speculative knob".to_owned(),
            summary: "Introduces an unrequested config toggle.".to_owned(),
            severity: PrSeverity::High,
            confidence_bps: 8_200,
            anchor: Some(CodeAnchor::single_line("src/config.rs", 38)),
            evidence: "raw.parse().unwrap_or(0)".to_owned(),
            fixes: Vec::new(),
        }],
        ruled_out: Vec::new(),
        notes: Vec::new(),
    };

    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(encode_analyzer_response(&critical_payload)),
        ok_response(encode_analyzer_response(&high_payload)),
        ok_response("not valid verifier json"),
        ok_response("still not valid verifier json"),
        ok_response("{\"summary\":\"Two low-severity advisory observations remain.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![simplicity, busywork])
            .without_verifier_shell(),
        )?;

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        blocking_policy: PrBlockingPolicy::EscalateCritical,
        ..PrPolicyExt::default()
    });
    let dispatch = engine.handle_trigger(trigger, &policy)?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;

    assert_eq!(report.analyze.findings.len(), 2);
    for finding in &report.analyze.findings {
        assert_eq!(finding.ext.severity, PrSeverity::Low);
        assert_eq!(finding.ext.kind, PrSignalKind::ChurnBloat);
    }
    let brief = report.brief.as_ref().ok_or("missing brief")?;
    assert!(!brief.blocking);
    assert_eq!(brief.outcome, PrOutcome::Pass);

    // Also verify brief prompt surfaces explicit verification fallback notice.
    let brief_req = client
        .recorded_requests()
        .last()
        .cloned()
        .ok_or("missing brief request")?;
    let brief_user = brief_req
        .messages
        .get(1)
        .ok_or("missing brief user prompt")?
        .content
        .as_str();
    assert!(brief_user.contains("Verification fallback:"));
    assert!(brief_user.contains("## Visible Findings (Unverified Fallback)"));
    Ok(())
}

fn assert_verifier_peer_ruled_out_and_kv_parity(recorded: &[ChatRequest]) -> TestResult {
    assert_eq!(recorded.len(), 9);
    assert_nested_kv_prefixes(recorded)?;

    let intent_req = recorded
        .iter()
        .find(|r| {
            r.messages
                .get(1)
                .is_some_and(|m| m.content.contains("Intent, Necessity & Scope"))
        })
        .ok_or("missing intent analyzer request")?;
    let verifier_req = recorded
        .iter()
        .find(|r| {
            r.messages
                .get(1)
                .is_some_and(|m| m.content.contains("### Skeptic Verifier Task"))
        })
        .ok_or("missing verifier request")?;

    let full_sys = intent_req
        .messages
        .first()
        .ok_or("missing intent system prompt")?
        .content
        .as_str();
    let verifier_sys = verifier_req
        .messages
        .first()
        .ok_or("missing verifier system prompt")?
        .content
        .as_str();
    assert_eq!(
        verifier_sys.as_bytes(),
        full_sys.as_bytes(),
        "verifier messages[0] must remain byte-identical to all 7 Full lenses"
    );

    let verifier_user = verifier_req
        .messages
        .get(1)
        .ok_or("missing verifier user prompt")?
        .content
        .as_str();
    assert!(verifier_user.contains(
        "### Peer Analyzer Ruled-Out Notes (Leads to Cross-Check — Verify Directly on Disk Before Dismissing)"
    ));
    assert_eq!(
        verifier_user
            .matches("Confirmed unit test covers empty input returning 443.")
            .count(),
        1,
        "duplicate overlapping peer ruled_out entry must be deduplicated"
    );
    assert!(!verifier_user.contains("src/unrelated.rs"));
    assert!(!verifier_user.contains("Unrelated file path checked and dismissed."));
    assert!(!verifier_user.contains("Unanchored dismissal should not enter"));
    Ok(())
}

#[test]
fn verifier_receives_overlapping_peer_ruled_out_and_keeps_full_kv_cache_parity() -> TestResult {
    let fixture = build_verifier_fixture_repo("verifier-peer-ruled-out")?;
    let finding_payload = StructuredAnalyzerResponse {
        findings: vec![StructuredFinding {
            kind: Some(PrSignalKind::Defect),
            rule: "zero-port-fallback".to_owned(),
            title: "Invalid port falls back to zero".to_owned(),
            summary: "Malformed port strings silently bind port 0.".to_owned(),
            severity: PrSeverity::High,
            confidence_bps: 9_000,
            anchor: Some(CodeAnchor::single_line("src/config.rs", 38)),
            evidence: "raw.parse().unwrap_or(0)".to_owned(),
            fixes: Vec::new(),
        }],
        ruled_out: Vec::new(),
        notes: Vec::new(),
    };
    let peer_ruled_out_payload = StructuredAnalyzerResponse {
        findings: Vec::new(),
        ruled_out: vec![
            StructuredRuledOut {
                rule: "empty-input-guard".to_owned(),
                anchor: Some(CodeAnchor::single_line("src/config.rs", 37)),
                reason: "Confirmed unit test covers empty input returning 443.".to_owned(),
            },
            StructuredRuledOut {
                rule: "empty-input-guard".to_owned(),
                anchor: Some(CodeAnchor::single_line("src/config.rs", 37)),
                reason: "Confirmed unit test covers empty input returning 443.".to_owned(),
            },
            StructuredRuledOut {
                rule: "unrelated-module".to_owned(),
                anchor: Some(CodeAnchor::single_line("src/unrelated.rs", 12)),
                reason: "Unrelated file path checked and dismissed.".to_owned(),
            },
            StructuredRuledOut {
                rule: "unanchored-note".to_owned(),
                anchor: None,
                reason: "Unanchored dismissal should not enter overlapping file section."
                    .to_owned(),
            },
        ],
        notes: Vec::new(),
    };

    // 7 default Full lenses + 1 Verifier + 1 Brief = 9 LLM calls.
    let verifier_json = r#"{"verdicts":[{"id":1,"decision":"keep"}]}"#;
    let client = Arc::new(MockLlmClient::new(vec![
        ok_response(encode_analyzer_response(&finding_payload)),
        ok_response(encode_analyzer_response(&peer_ruled_out_payload)),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(empty_analyzer_json()),
        ok_response(verifier_json),
        ok_response("{\"summary\":\"One verified port fallback defect remains.\"}"),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(DocsPluginPack::new())?
        .with_pack(ReviewPluginPack::new(
            Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
            Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
            "qwen4-35b-a3b",
        ))?;

    let docs = vec![LinkedDoc {
        id: "SEC-101".to_owned(),
        title: "Port Parser Spec".to_owned(),
        source: "linear".to_owned(),
        content: "Invalid ports must not silently fall back to port zero.".to_owned(),
    }];
    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        docs,
    )?;
    let dispatch = engine.handle_trigger(trigger, &Policy::new(GateMode::Active))?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;
    assert_eq!(
        report.analyze.verification,
        VerificationStatus::Verified {
            kept: 1,
            dismissed: 0,
        }
    );

    assert_verifier_peer_ruled_out_and_kv_parity(&client.recorded_requests())
}

#[test]
fn partial_lens_failure_with_zero_findings_never_passes_or_auto_merges() -> TestResult {
    use triage_git::domain::{CiConclusion, PrOutboundAction};
    use triage_llm::error::LlmError;

    let fixture = build_verifier_fixture_repo("partial-lens-failsafe")?;
    let client = Arc::new(MockLlmClient::from_results(vec![
        Ok(ok_response(empty_analyzer_json())),
        Err(LlmError::ApiError {
            status_code: Some(503),
            body: "upstream lens overloaded".to_owned(),
        }),
        Ok(ok_response(
            "{\"summary\":\"Partial review finished with one lens unavailable.\",\"route_to_person\":null}",
        )),
    ]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));
    let specs = vec![find_spec(PLUGIN_ID_LOGIC)?, find_spec(PLUGIN_ID_CONTRACTS)?];

    let engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(specs)
            .without_verifier(),
        )?
        .with_pack(GitHubPluginPack::new())?;

    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        auto_merge_on_clean: true,
        emit_ci_check: true,
        ..PrPolicyExt::default()
    });
    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;

    let dispatch = engine.handle_trigger(trigger, &policy)?;
    let report = dispatch.reviews.first().ok_or("missing review report")?;
    assert_eq!(report.analyze.failed_analyzers.len(), 1);
    let failed_id = report
        .analyze
        .failed_analyzers
        .first()
        .ok_or("missing failed analyzer")?
        .plugin_id
        .as_str();

    let brief = report.brief.as_ref().ok_or("missing brief")?;
    assert_ne!(brief.outcome, PrOutcome::Pass);
    assert!(matches!(
        &brief.outcome,
        PrOutcome::RouteToPerson { reason, .. } if reason.contains(failed_id)
    ));
    assert_eq!(brief.failed_analyzers.len(), 1);

    let brief_prompt = client
        .recorded_requests()
        .into_iter()
        .find(|req| {
            req.messages.first().is_some_and(|m| {
                m.content
                    .starts_with("You are the Triage Brief Synthesizer.")
            })
        })
        .and_then(|req| req.messages.get(1).map(|m| m.content.clone()))
        .ok_or("missing brief LLM request")?;
    assert!(brief_prompt.contains(failed_id));

    let gate = report.action_gate.as_ref().ok_or("missing action_gate")?;
    assert!(
        !gate
            .emitted
            .iter()
            .any(|action| matches!(action, PrOutboundAction::AutoMerge { .. }))
    );
    let check_run = gate
        .emitted
        .iter()
        .find_map(|action| match action {
            PrOutboundAction::CheckRun { conclusion, .. } => Some(*conclusion),
            _ => None,
        })
        .ok_or("missing CheckRun action")?;
    assert_eq!(check_run, CiConclusion::ActionRequired);

    let summary_body = gate
        .emitted
        .iter()
        .find_map(|action| match action {
            PrOutboundAction::SummaryComment { body, .. } => Some(body.as_str()),
            _ => None,
        })
        .ok_or("missing SummaryComment action")?;
    assert!(summary_body.contains("Failed Analyzers (Partial Review)"));
    assert!(summary_body.contains(failed_id));
    Ok(())
}

#[test]
fn skipped_security_lens_and_fatal_auth_errors_fail_closed() -> TestResult {
    use triage_llm::error::LlmError;

    let fixture = build_verifier_fixture_repo("skipped-and-fatal")?;
    let mut security_skip_spec = find_spec(PLUGIN_ID_SECURITY)?;
    security_skip_spec.only_when_security_paths = true;
    let logic_spec = find_spec(PLUGIN_ID_LOGIC)?;

    // When security skips (non-security diff) and the only active lens fails, Stage 3 fails closed.
    let skip_fail_client = Arc::new(MockLlmClient::from_results(vec![Err(LlmError::ApiError {
        status_code: Some(503),
        body: "logic lens transient outage".to_owned(),
    })]));
    let isolation = Arc::new(MockIsolation::new(Vec::new()));
    let skip_fail_engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&skip_fail_client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![security_skip_spec, logic_spec.clone()])
            .without_verifier(),
        )?;

    let trigger = build_pr_trigger(
        fixture.repo.path(),
        &fixture.base_sha,
        &fixture.head_sha,
        "Update port parser",
        Vec::new(),
    )?;
    let skip_fail_err =
        skip_fail_engine.handle_trigger(trigger.clone(), &Policy::new(GateMode::Active));
    assert!(
        matches!(
            skip_fail_err,
            Err(StageError::Execution {
                stage: "analyze",
                ..
            })
        ),
        "expected Stage 3 to fail closed when security skips and all active lenses fail, got {skip_fail_err:?}"
    );

    // HTTP 401 auth error is classified as Fatal and fails closed even if a sibling lens succeeds.
    let auth_fail_client = Arc::new(MockLlmClient::from_results(vec![
        Ok(ok_response(empty_analyzer_json())),
        Err(LlmError::ApiError {
            status_code: Some(401),
            body: "invalid API key".to_owned(),
        }),
    ]));
    let auth_fail_engine = TriageEngine::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(GitPluginPack::new())?
        .with_pack(
            ReviewPluginPack::new(
                Arc::clone(&auth_fail_client) as Arc<dyn triage_llm::LlmClient>,
                Arc::clone(&isolation) as Arc<dyn triage_proto::Isolation>,
                "qwen4-35b-a3b",
            )
            .with_specs(vec![logic_spec, find_spec(PLUGIN_ID_CONTRACTS)?])
            .without_verifier(),
        )?;
    let auth_err = auth_fail_engine.handle_trigger(trigger, &Policy::new(GateMode::Active));
    assert!(
        matches!(
            auth_err,
            Err(StageError::Fatal {
                stage: "analyze",
                ..
            })
        ),
        "expected HTTP 401 to fail closed as StageError::Fatal, got {auth_err:?}"
    );
    Ok(())
}
