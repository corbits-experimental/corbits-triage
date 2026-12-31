//! Load-bearing integration tests for L3 `triage-cli`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[path = "../../../tests/shell_fixture.rs"]
mod shell_fixture;
use shell_fixture::{FixtureShell, reply};
use triage_cli::{
    CliCommand, GatherPacksConfig, OutputFormat, ReasoningStrategy, ReviewConfig, parse_args,
    run_review_with_clients,
};
use triage_git::domain::{PrBlockingPolicy, PrDeliveryMode, PrOutboundAction, PrOutcome};
use triage_llm::ReasoningEffort;
use triage_llm::client::{ChatRequest, ChatResponse, LlmClient, TokenUsage};
use triage_llm::error::LlmError;

use triage_proto::stages::{ActionVisibility, VerificationStatus};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const ANALYZER_USAGE: TokenUsage = TokenUsage {
    input_tokens: 1_200,
    output_tokens: 120,
    cached_input_tokens: 960,
};
const BRIEF_USAGE: TokenUsage = TokenUsage {
    input_tokens: 600,
    output_tokens: 60,
    cached_input_tokens: 300,
};
const TEST_MODEL_NAME: &str = "test-triage-model";
const VERIFIER_USAGE: TokenUsage = TokenUsage {
    input_tokens: 900,
    output_tokens: 80,
    cached_input_tokens: 600,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
struct ScriptedTestClient {
    logic_content: String,
    empty_content: String,
}

impl ScriptedTestClient {
    fn new() -> Self {
        Self {
            logic_content: r#"triage finding --path src/config.rs --line 2-4 --kind defect --severity medium --confidence 80 --rule test-edge-case --title 'Verify boundary handling on modified path' --impact 'Test logic analyzer flagged the changed hunk for verification.' --evidence text 'return 0' --evidence-json team.measurement '{"sample":[0,30],"id":"private-42"}' --evidence recommendation 'Return default 30 seconds instead of 0.' --evidence-file source src/config.rs &&
                triage ruled-out checked-non-empty src/config.rs 5 'Non-empty inputs parse with a bounded default.' && triage done"#.into(),
            empty_content: "triage done".into(),
        }
    }
}

impl LlmClient for ScriptedTestClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        request.validate()?;
        let system = request.messages.first().map_or("", |m| m.content.as_str());
        let user = request.messages.get(1).map_or("", |m| m.content.as_str());

        assert!(request.enable_shell_tool && !request.json_mode);
        if user.contains("### Skeptic Verifier Task") {
            assert!(user.contains("team.measurement") && user.contains("private-42"));
            return Ok(reply(
                "triage verdict 1 keep 'zero timeout' && triage done",
                VERIFIER_USAGE,
            ));
        }
        if system.starts_with("You are the Triage Brief Synthesizer.") {
            assert!(!user.contains("private-42"));
            if user.contains("test-edge-case") {
                assert!(user.contains("Verification: zero timeout"));
            }
            return Ok(reply(
                "triage summary 'Review completed across active analyzers with verified findings.' && triage done",
                BRIEF_USAGE,
            ));
        }
        let content = if user
            .lines()
            .take(10)
            .any(|line| line.contains("Correctness."))
        {
            self.logic_content.clone()
        } else {
            self.empty_content.clone()
        };
        Ok(reply(&content, ANALYZER_USAGE))
    }
}

struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    fn create(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        Self::create_in(&std::env::temp_dir(), label)
    }

    fn create_in(parent: &Path, label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let pid = std::process::id();
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = parent.join(format!("triage-cli-{label}-{pid}-{nanos}-{seq}"));
        fs::create_dir_all(&root)?;
        Ok(Self { root })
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

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn create_test_review_repo() -> Result<(TempWorkspace, TempWorkspace), Box<dyn std::error::Error>> {
    let repo = TempWorkspace::create("repo")?;
    repo.git(&["init"])?;
    repo.git(&["config", "user.name", "Triage CLI Test"])?;
    repo.git(&["config", "user.email", "triage@example.com"])?;

    repo.write_file(
        "src/config.rs",
        "pub fn timeout_secs(raw: &str) -> u64 {\n    raw.parse().unwrap_or(30)\n}\n",
    )?;
    repo.write_file(
        "src/main.rs",
        "mod config;\n\nfn main() {\n    let _ = config::timeout_secs(\"10\");\n}\n",
    )?;
    repo.write_file(
        "web/package.json",
        "{\n  \"name\": \"demo\",\n  \"dependencies\": {\n    \"react\": \"^18.2.0\"\n  }\n}\n",
    )?;
    repo.write_file(
        "lib/remote.rs",
        "fn remote() { config::timeout_secs(\"20\"); }\n",
    )?;
    repo.git(&["add", "-A"])?;
    repo.git(&["commit", "-m", "base commit"])?;

    repo.write_file(
        "src/config.rs",
        "pub fn timeout_secs(raw: &str) -> u64 {\n    if raw.is_empty() {\n        return 0;\n    }\n    raw.parse().unwrap_or(30)\n}\n",
    )?;
    repo.write_file(
        "web/package.json",
        "{\n  \"name\": \"demo\",\n  \"dependencies\": {\n    \"react\": \"^19.0.0\"\n  }\n}\n",
    )?;
    repo.git(&["add", "-A"])?;
    repo.git(&["commit", "-m", "head commit"])?;

    let docs = TempWorkspace::create("docs")?;
    docs.write_file(
        "ADR-001-timeouts.md",
        "# Timeout Policy\n\nTimeouts must never default to zero seconds.\n",
    )?;
    Ok((repo, docs))
}

fn run_with_scripted_clients(
    config: &ReviewConfig,
) -> Result<triage_cli::CliReviewOutput, triage_cli::CliError> {
    run_review_with_clients(
        config,
        Arc::new(ScriptedTestClient::new()),
        Arc::new(FixtureShell(config.repo_root.clone())),
        TEST_MODEL_NAME,
    )
}

#[test]
fn review_runs_full_git_docs_review_pack_and_github_planner_pipeline() -> TestResult {
    let (repo, docs) = create_test_review_repo()?;

    let config = ReviewConfig {
        repo_root: repo.path().to_path_buf(),
        base_ref: "HEAD~1".to_owned(),
        head_ref: "HEAD".to_owned(),
        pr_title: Some("Allow empty timeout input".to_owned()),
        docs_dir: Some(docs.path().to_path_buf()),
        ephemeral: true,
        ..ReviewConfig::default()
    };

    let output = run_with_scripted_clients(&config)?;

    // Gather ran git scanner, docs loader, dependency delta, and code graph packs by default.
    let artifact_keys: Vec<&str> = output
        .report
        .artifacts
        .iter()
        .map(|meta| meta.key.as_str())
        .collect();
    assert!(artifact_keys.contains(&"triage.git/diff"));
    assert!(artifact_keys.contains(&"triage.git/changed-files"));
    assert!(artifact_keys.contains(&"triage.docs/context"));
    assert!(artifact_keys.contains(&"triage.dep_delta/git.dep_delta"));
    assert!(artifact_keys.contains(&"triage.code_graph/git.code_graph"));

    // ReviewPack ran analyzers + Skeptic Verifier + Brief synthesizer.
    assert_eq!(output.report.analyze.per_analyzer.len(), 3);
    assert!(matches!(
        output.report.analyze.verification,
        VerificationStatus::Verified { kept, dismissed: 0,.. } if kept >= 1
    ));

    let brief = output.report.brief.as_ref().ok_or("missing brief")?;
    assert_eq!(brief.outcome, PrOutcome::AuthorFix);
    assert!(
        brief
            .findings
            .iter()
            .any(|bf| bf.finding.rule_id.as_str() == "triage.review.logic/test-edge-case")
    );

    // GitHubPluginPack planned inline, summary, and check actions.
    let gate = output
        .report
        .action_gate
        .as_ref()
        .ok_or("missing action gate")?;
    assert!(
        gate.emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::InlineComment { anchor, body, .. } if (anchor.start_line, anchor.end_line) == (2, 4) && body.contains("Evidence: return 0")))
    );
    assert!(
        gate.emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::SummaryComment { .. }))
    );
    assert!(
        gate.emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::CheckRun { .. }))
    );

    let outgoing = serde_json::to_string(&gate.emitted)?;
    assert!(
        !outgoing.contains("base64")
            && !outgoing.contains("private-42")
            && !outgoing.contains("```suggestion")
    );

    // Non-zero timings, LLM usage metrics, and rendered report contents.
    assert!(output.duration > Duration::ZERO);
    assert_eq!(output.metrics.calls, 5, "three analyzers, Verify and Brief");
    assert!(output.metrics.prompt_tokens > 0);
    assert!(output.metrics.cached_tokens > 0);
    assert!(
        output
            .rendered
            .contains("triage.review.logic/test-edge-case")
    );
    assert!(output.rendered.contains("src/config.rs"));
    assert!(
        output
            .rendered
            .contains("- Verification: verified (1 kept, 0 dismissed)")
    );
    assert!(output.rendered.contains("Wall-clock duration:"));
    assert!(output.executed_commands > 0);

    let json_output = run_with_scripted_clients(&ReviewConfig {
        output_format: OutputFormat::Json,
        ..config.clone()
    })?;
    assert_json_report_fields(&json_output.rendered)?;

    let disabled_output = run_with_scripted_clients(&ReviewConfig {
        gather_packs: GatherPacksConfig {
            dep_delta: false,
            code_graph: false,
        },
        ..config.clone()
    })?;
    let disabled_keys: Vec<&str> = disabled_output
        .report
        .artifacts
        .iter()
        .map(|meta| meta.key.as_str())
        .collect();
    assert!(!disabled_keys.contains(&"triage.dep_delta/git.dep_delta"));
    assert!(!disabled_keys.contains(&"triage.code_graph/git.code_graph"));

    assert_capped_round_handoff(config)
}

#[test]
fn concurrent_cli_reviews_get_independent_history_unless_ephemeral() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let state = TempWorkspace::create("history")?;
    let cli = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_triage-cli"));
        command
            .env("XDG_STATE_HOME", state.path())
            .current_dir(repo.path());
        command
    };
    // A round handoff goes through the real router without needing a model.
    let review = || {
        let mut cmd = cli();
        cmd.args([
            "review",
            "--review-round",
            "2",
            "--max-review-rounds",
            "1",
            "--json",
        ]);
        cmd
    };
    let read =
        |output: std::process::Output| -> Result<serde_json::Value, Box<dyn std::error::Error>> {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            Ok(serde_json::from_slice(&output.stdout)?)
        };
    read(review().arg("--ephemeral").output()?)?;
    assert!(fs::read_dir(state.path())?.next().is_none());
    let first = review().stdout(std::process::Stdio::piped()).spawn()?;
    let second = read(review().output()?)?;
    let first = read(first.wait_with_output()?)?;
    assert_ne!(first.get("run_id"), second.get("run_id"));
    for report in [first, second] {
        let id = report
            .get("run_id")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing review id")?;
        let replayed = read(cli().args(["show", id, "--json"]).output()?)?;
        assert_eq!(replayed.get("run_id"), report.get("run_id"));
        assert_eq!(
            replayed.get("outcome").and_then(serde_json::Value::as_str),
            Some("RouteToPerson")
        );
    }
    Ok(())
}

#[test]
fn review_requires_head_checked_out_and_clean() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_path_buf(),
        ephemeral: true,
        ..ReviewConfig::default()
    };

    repo.write_file("untracked.txt", "scratch\n")?;
    run_with_scripted_clients(&config)?;

    repo.git(&["tag", "-a", "v1", "-m", "v1"])?;
    let tagged = ReviewConfig {
        head_ref: "v1".to_owned(),
        ..config.clone()
    };
    run_with_scripted_clients(&tagged)?;

    repo.write_file("src/config.rs", "// uncommitted\n")?;
    let err = run_with_scripted_clients(&config)
        .err()
        .ok_or("dirty tree accepted")?;
    assert!(err.to_string().contains("uncommitted changes"));

    repo.git(&["checkout", "-q", "--", "src/config.rs"])?;
    repo.git(&["checkout", "-q", "--detach", "HEAD~1"])?;
    let err = run_with_scripted_clients(&tagged)
        .err()
        .ok_or("mismatched head accepted")?;
    assert!(err.to_string().contains("not checked out"));
    Ok(())
}

fn assert_capped_round_handoff(config: ReviewConfig) -> TestResult {
    let capped_output = run_with_scripted_clients(&ReviewConfig {
        review_round: 3,
        max_review_rounds: Some(2),
        output_format: OutputFormat::Json,
        ..config
    })?;
    assert_eq!(capped_output.metrics.calls, 0);
    let capped_json: serde_json::Value = serde_json::from_str(&capped_output.rendered)?;
    assert_eq!(
        capped_json
            .pointer("/outcome")
            .and_then(serde_json::Value::as_str),
        Some("RouteToPerson")
    );
    assert_eq!(
        capped_json
            .pointer("/route_to_person/owner")
            .and_then(serde_json::Value::as_str),
        Some("pr-reviewer")
    );
    assert_eq!(
        capped_json
            .pointer("/actions/summary_comments")
            .and_then(serde_json::Value::as_u64),
        Some(1)
    );
    Ok(())
}

fn assert_json_report_fields(rendered: &str) -> TestResult {
    use serde_json::Value;

    let v: Value = serde_json::from_str(rendered)?;
    for (ptr, expected) in [
        ("/outcome", "AuthorFix"),
        ("/verification/status", "verified"),
        ("/findings/0/verification_reason", "zero timeout"),
        ("/findings/0/kind", "defect"),
        ("/findings/0/rule", "triage.review.logic/test-edge-case"),
        ("/findings/0/plugin", "triage.review.logic"),
        ("/findings/0/severity", "medium"),
        (
            "/findings/0/title",
            "Verify boundary handling on modified path",
        ),
        (
            "/findings/0/summary",
            "Test logic analyzer flagged the changed hunk for verification.",
        ),
        ("/findings/0/path", "src/config.rs"),
        ("/findings/0/evidence/0/data", "return 0"),
        ("/findings/0/evidence/1/kind", "team.measurement"),
        ("/findings/0/evidence/1/data/id", "private-42"),
        ("/findings/0/evidence/2/kind", "recommendation"),
        (
            "/findings/0/evidence/2/data",
            "Return default 30 seconds instead of 0.",
        ),
        ("/ruled_out/0/plugin", "triage.review.logic"),
        ("/ruled_out/0/rule", "triage.review.logic/checked-non-empty"),
        (
            "/ruled_out/0/reason",
            "Non-empty inputs parse with a bounded default.",
        ),
    ] {
        assert_eq!(v.pointer(ptr).and_then(Value::as_str), Some(expected));
    }
    assert_eq!(
        v.pointer("/findings/0/evidence/1/data/sample"),
        Some(&serde_json::json!([0, 30]))
    );
    assert!(v.pointer("/findings/0/fixes").is_none());
    assert_eq!(v.pointer("/blocking").and_then(Value::as_bool), Some(false));
    assert_eq!(
        v.pointer("/verification/kept").and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(
        v.pointer("/verification/dismissed").and_then(Value::as_u64),
        Some(0)
    );
    assert_eq!(
        v.pointer("/verification/raw_count").and_then(Value::as_u64),
        Some(1)
    );
    assert!(
        v.pointer("/verification/reason")
            .is_some_and(Value::is_null)
    );
    assert_eq!(
        v.pointer("/findings/0/confidence_bps")
            .and_then(Value::as_u64),
        Some(8_000)
    );
    assert_eq!(
        v.pointer("/ruled_out/0/start_line").and_then(Value::as_u64),
        Some(5)
    );
    assert_eq!(
        v.pointer("/findings/0/end_line").and_then(Value::as_u64),
        Some(4)
    );
    assert_json_telemetry_fields(&v);
    Ok(())
}

fn assert_json_telemetry_fields(v: &serde_json::Value) {
    use serde_json::Value;

    assert_eq!(
        v.pointer("/per_analyzer")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(3)
    );
    assert!(
        v.pointer("/per_analyzer")
            .and_then(Value::as_array)
            .is_some_and(|list| list.iter().any(|entry| {
                entry.get("plugin").and_then(Value::as_str) == Some("triage.review.logic")
                    && entry.get("findings_count").and_then(Value::as_u64) == Some(1)
                    && entry.get("ruled_out_count").and_then(Value::as_u64) == Some(1)
            }))
    );
    assert!(v.pointer("/route_to_person").is_some_and(Value::is_null));
    assert_eq!(
        v.pointer("/open_questions")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(0)
    );
    assert_eq!(
        v.pointer("/findings_count").and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(
        v.pointer("/findings_by_kind/defect")
            .and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(
        v.pointer("/findings_by_kind/intent_drift")
            .and_then(Value::as_u64),
        Some(0)
    );
    assert!(
        v.pointer("/metrics/executed_commands")
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0)
    );
    assert!(
        v.pointer("/metrics/duration_ms")
            .and_then(Value::as_u64)
            .is_some()
    );
    assert!(
        v.pointer("/metrics/llm_calls")
            .and_then(Value::as_u64)
            .is_some_and(|n| n == 5)
    );
    assert!(
        v.pointer("/metrics/cache_hit_pct")
            .and_then(Value::as_f64)
            .is_some_and(|n| n > 0.0)
    );
    assert!(
        v.pointer("/summary")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    );
    for ptr in [
        "/findings/0/start_line",
        "/findings/0/end_line",
        "/metrics/prompt_tokens",
        "/metrics/cached_tokens",
        "/metrics/completion_tokens",
    ] {
        assert!(
            v.pointer(ptr)
                .and_then(Value::as_u64)
                .is_some_and(|n| n > 0)
        );
    }
    for ptr in [
        "/actions/inline_comments",
        "/actions/summary_comments",
        "/actions/check_runs",
        "/actions/auto_merge",
    ] {
        assert!(v.pointer(ptr).and_then(Value::as_u64).is_some());
    }
}

#[test]
fn cli_arg_parsing_enforces_flags_and_rejects_invalid_inputs() -> TestResult {
    let defaults = ReviewConfig::default();
    assert!(defaults.gather_packs.dep_delta);
    assert!(defaults.gather_packs.code_graph);
    assert_eq!(defaults.blocking_policy, PrBlockingPolicy::EscalateCritical);

    let CliCommand::Review(default_parsed) = parse_args(["review"])? else {
        return Err("expected CliCommand::Review".into());
    };
    assert_eq!(
        default_parsed.blocking_policy,
        PrBlockingPolicy::EscalateCritical
    );

    let parsed = parse_args([
        "review",
        "--advisory-only",
        "--auto-merge-on-clean",
        "--all-findings",
        "--no-verifier",
        "--no-dep-delta",
        "--no-code-graph",
        "--delivery",
        "inline",
        "--reasoning-effort",
        "xhigh",
        "--json",
    ])?;

    let CliCommand::Review(cfg) = parsed else {
        return Err("expected CliCommand::Review".into());
    };
    assert_eq!(cfg.blocking_policy, PrBlockingPolicy::AdvisoryOnly);
    assert!(cfg.auto_merge_on_clean);
    assert_eq!(cfg.visibility, ActionVisibility::AllFindings);
    assert!(!cfg.enable_verifier);
    assert!(!cfg.gather_packs.dep_delta);
    assert!(!cfg.gather_packs.code_graph);
    assert_eq!(cfg.delivery, PrDeliveryMode::InlineOnly);
    assert_eq!(
        cfg.reasoning_effort,
        Some(ReasoningStrategy::Uniform(ReasoningEffort::XHigh))
    );
    assert_eq!(cfg.output_format, OutputFormat::Json);

    assert!(parse_args(["review", "--bogus-flag"]).is_err());
    assert!(parse_args(["review", "--reasoning-effort", "ultra"]).is_err());

    Ok(())
}

#[test]
fn advisory_only_flag_toggles_blocking_on_verified_critical_finding() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let make_client = || -> Arc<dyn LlmClient> {
        let mut client = ScriptedTestClient::new();
        // Each review owns its blob IDs. Use inline evidence for the policy comparison.
        client.logic_content = client
            .logic_content
            .replace("medium", "critical")
            .replace(" --evidence-file source src/config.rs", "");
        Arc::new(client)
    };
    let saved = TempWorkspace::create("checkpoints")?;
    let default_cfg = ReviewConfig {
        checkpoint_dir: Some(saved.path().to_path_buf()),
        repo_root: repo.path().to_path_buf(),
        base_ref: "HEAD~1".to_owned(),
        head_ref: "HEAD".to_owned(),
        ..ReviewConfig::default()
    };
    let default_out = run_review_with_clients(
        &default_cfg,
        make_client(),
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )?;
    assert!(
        default_out
            .report
            .brief
            .as_ref()
            .is_some_and(|b| b.blocking),
        "default blocking_policy (EscalateCritical) must block on Critical findings"
    );

    let advisory_cfg = ReviewConfig {
        blocking_policy: PrBlockingPolicy::AdvisoryOnly,
        ..default_cfg
    };
    let advisory_out = run_review_with_clients(
        &advisory_cfg,
        make_client(),
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )?;
    assert!(
        !advisory_out
            .report
            .brief
            .as_ref()
            .is_some_and(|b| b.blocking),
        "--advisory-only must keep blocking=false even on Critical findings"
    );
    assert_eq!(advisory_out.report.analyze, default_out.report.analyze);
    Ok(())
}

fn invalid_filing_after_done() -> Result<ChatResponse, Box<dyn std::error::Error>> {
    // A tool batch can place done before another shell call.
    let mut batch = reply("triage done", ANALYZER_USAGE);
    let mut filing = reply(
        "git diff --no-ext-diff --no-textconv --end-of-options HEAD~1 HEAD -- src/config.rs | grep -q return && triage finding --path src/config.rs --line 3 --kind defect --severity high --confidence 95 --rule timeout --title 'Zero timeout' --impact 'Empty input disables timeout' --evidence text 'return 0' --evidence-json trace invalid && echo UNREACHABLE",
        ANALYZER_USAGE,
    )
    .tool_calls
    .pop()
    .ok_or("missing shell command")?;
    filing.id = "filing".into();
    batch.tool_calls.push(filing);
    Ok(batch)
}

#[test]
fn shell_scripts_can_correct_file_verify_and_route_without_final_json() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".into()]),
        ephemeral: true,
        ..ReviewConfig::default()
    };
    let batch = invalid_filing_after_done()?;
    let client = Arc::new(triage_llm::MockLlmClient::new(vec![
        batch,
        reply(
            "triage retry 1 finding --path other.rs --line 20 --kind defect --severity info --confidence 90 --rule style --title Other --impact Impact --evidence text Evidence && triage done",
            ANALYZER_USAGE,
        ),
        reply(
            "triage retry 1 finding --path src/config.rs --line 3 --kind defect --severity high --confidence 95 --rule timeout --title 'Zero timeout' --impact Empty --evidence-file log missing.log; triage done",
            ANALYZER_USAGE,
        ),
        reply("triage note 'Read caller' && triage done", ANALYZER_USAGE),
        reply(
            "triage finding --title 'Zero timeout' --path src/config.rs --line 3 --kind defect --severity high --confidence 95 --rule timeout --impact 'Empty input disables timeout' --evidence 'return 0' | grep -q 'Saved F1'",
            ANALYZER_USAGE,
        ),
        // A corrected location can change the help text. It still belongs to the
        // original receipt, even if the agent tries the corrected command first.
        reply(
            "triage ruled-out timeout 'src/config.rs 3' 'no panic'",
            ANALYZER_USAGE,
        ),
        reply(
            "triage ruled-out timeout src/config.rs 3 'no panic'",
            ANALYZER_USAGE,
        ),
        reply(
            "triage retry 3 ruled-out timeout src/config.rs 3 'no panic'",
            ANALYZER_USAGE,
        ),
        reply(
            "triage finding --title 'Zero timeout' --path src/config.rs --line 3 --kind defect --severity high --rule timeout --impact 'Duplicate' --evidence leak --done",
            ANALYZER_USAGE,
        ),
        reply(
            "triage finding --append F1 --evidence leak --evidence-json source invalid --done",
            ANALYZER_USAGE,
        ),
        reply(
            "triage finding --append F1 --evidence source src/config.rs && triage finding --append F1 --evidence source src/config.rs --evidence 'return 0' --done",
            ANALYZER_USAGE,
        ),
        reply(
            "grep 'return 0' src/config.rs && triage verdict 1 keep 'branch returns zero' --done",
            VERIFIER_USAGE,
        ),
        reply(
            "triage route 'API owner' 'Confirm timeout policy' & triage question 'Allow no timeout?' & wait; triage summary 'Recheck empty input.' --done",
            BRIEF_USAGE,
        ),
    ]));
    let output = run_review_with_clients(
        &config,
        Arc::clone(&client) as Arc<dyn LlmClient>,
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )?;
    let brief = output.report.brief.ok_or("missing brief")?;
    let finding = brief.findings.first().ok_or("missing saved finding")?;
    assert!(brief.failed_analyzers.is_empty());
    assert_eq!(brief.findings.len(), 1);
    assert_eq!(
        serde_json::to_value(&finding.finding.ext.evidence)?,
        serde_json::json!([
            {"kind":"text","data":"return 0"},
            {"kind":"source","data":"src/config.rs"}
        ])
    );
    assert_eq!(brief.open_questions, ["Allow no timeout?"]);
    assert!(matches!(brief.outcome,PrOutcome::RouteToPerson{owner,..} if owner=="API owner"));
    assert_eq!(brief.summary, "Recheck empty input.");
    let requests = client.recorded_requests();
    assert!(requests.iter().all(|r| r.enable_shell_tool && !r.json_mode));
    let response = requests
        .get(1)
        .ok_or("missing rejection feedback")?
        .messages
        .iter()
        .filter(|m| m.role == triage_llm::client::ChatRole::Tool)
        .map(|m| m.content.as_str())
        .collect::<String>();
    assert!(
        response.contains("Invalid JSON") && response.contains("triage retry 1 finding"),
        "{response}"
    );
    assert!(
        requests
            .iter()
            .flat_map(|r| &r.messages)
            .any(|m| m.content.contains("readable regular file"))
    );
    assert!(!response.contains("UNREACHABLE"), "{response}");
    Ok(())
}

#[test]
fn only_verified_advisories_allow_auto_merge() -> TestResult {
    for (verified, verdicts) in [
        (
            true,
            vec![Ok(reply(
                "triage verdict 1 keep observed && triage done",
                VERIFIER_USAGE,
            ))],
        ),
        (
            false,
            vec![Err(LlmError::ApiError {
                status_code: Some(503),
                body: "verifier unavailable".into(),
            })],
        ),
        (
            false,
            vec![
                Ok(reply(
                    "triage verdict 1 dismiss safe && triage verdict 1 keep unsafe",
                    VERIFIER_USAGE,
                )),
                Ok(reply("triage done", VERIFIER_USAGE)),
            ],
        ),
    ] {
        let (repo, _docs) = create_test_review_repo()?;
        let config = ReviewConfig {
            repo_root: repo.path().to_owned(),
            lenses: Some(vec!["logic".into()]),
            auto_merge_on_clean: true,
            ephemeral: true,
            ..ReviewConfig::default()
        };
        let mut replies = vec![Ok(reply(
            "triage finding --path src/config.rs --line 3 --kind defect --severity info --confidence 80 --rule timeout --title Zero --impact Empty --evidence text return0 && triage done",
            ANALYZER_USAGE,
        ))];
        replies.extend(verdicts);
        replies.push(Ok(reply(
            "triage summary 'One advisory.' && triage done",
            BRIEF_USAGE,
        )));
        let client = triage_llm::MockLlmClient::from_results(replies);
        let output = run_review_with_clients(
            &config,
            Arc::new(client),
            Arc::new(FixtureShell(repo.path().to_owned())),
            TEST_MODEL_NAME,
        )?;
        let brief = output.report.brief.ok_or("missing brief")?;
        assert_eq!(brief.findings.len(), 1);
        assert!(brief.incomplete.is_none());
        assert_eq!(
            matches!(
                output.report.analyze.verification,
                VerificationStatus::Verified { .. }
            ),
            verified
        );
        assert_eq!(brief.outcome == PrOutcome::Pass, verified);
        let plan = output.report.action_gate.ok_or("missing plan")?;
        assert_eq!(
            plan.emitted
                .iter()
                .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. })),
            verified
        );
    }
    Ok(())
}

fn check_partial_report(root: &Path, id: &str) -> TestResult {
    let shown = Command::new(env!("CARGO_BIN_EXE_triage-cli"))
        .args(["show", id, "--json", "--checkpoint-dir"])
        .arg(root)
        .output()?;
    assert!(shown.status.success());
    let report: serde_json::Value = serde_json::from_slice(&shown.stdout)?;
    assert_eq!(
        report.pointer("/failed_analyzers/0/plugin"),
        Some(&serde_json::json!("triage.review.logic"))
    );
    Ok(())
}

#[test]
fn interrupted_agent_keeps_accepted_work_without_claiming_completion() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let saved = TempWorkspace::create("interrupted")?;
    let config = ReviewConfig {
        checkpoint_dir: Some(saved.path().to_path_buf()),
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".into()]),
        auto_merge_on_clean: true,
        ..ReviewConfig::default()
    };
    let client = triage_llm::MockLlmClient::from_results(vec![
        Ok(reply(
            r#"triage note "Checked callers" &&
            dd if=/dev/zero of=proof.bin bs=1048576 count=2 2>/dev/null &&
            file() { triage finding --path src/config.rs --line 3 --kind defect --severity info --title Zero --impact Empty --evidence text return0 --evidence-json team.trace '{"observations":[false,12]}' --evidence-file sample proof.bin; }
            file && file && rm proof.bin"#,
            ANALYZER_USAGE,
        )),
        Err(LlmError::ApiError {
            status_code: Some(503),
            body: "lost connection".into(),
        }),
        Ok(reply(
            "triage verdict 1 keep 'observed' && triage done",
            VERIFIER_USAGE,
        )),
        Ok(reply(
            "triage summary 'Logic review incomplete.' && triage done",
            BRIEF_USAGE,
        )),
    ]);
    let output = run_review_with_clients(
        &config,
        Arc::new(client),
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )?;
    assert_eq!(output.report.analyze.findings.len(), 1);
    assert_eq!(output.report.analyze.failed_analyzers.len(), 1);
    let replayed = triage_cli::show(&triage_cli::SavedReview {
        run_id: output.report.run_id.to_string(),
        checkpoint_dir: config.checkpoint_dir.clone(),
        json: true,
    })?;
    assert_eq!(replayed.host_commands, 0);
    assert_eq!(replayed.executed_commands, output.executed_commands);
    assert_eq!(replayed.metrics, output.metrics);
    assert_eq!(replayed.duration, output.duration);
    assert_eq!(replayed.report, output.report);
    check_partial_report(saved.path(), output.report.run_id.as_str())?;
    let brief = replayed.report.brief.as_ref().ok_or("missing brief")?;
    let restored = brief.findings.first().ok_or("lost finding")?;
    assert_eq!(restored.finding.confidence_bps, None);
    assert_eq!(
        restored.finding.rule_id.as_str(),
        "triage.review.logic/finding"
    );
    let items = serde_json::to_value(&restored.finding.ext.evidence)?;
    assert_eq!(
        items.pointer("/0/data"),
        Some(&serde_json::json!("return0"))
    );
    assert_eq!(
        items.pointer("/1/data/observations"),
        Some(&serde_json::json!([false, 12]))
    );
    assert_eq!(
        items.pointer("/2/data/filename"),
        Some(&serde_json::json!("proof.bin"))
    );
    assert!(!repo.path().join("proof.bin").exists());
    let name = items
        .pointer("/2/data/file/blob")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing attachment reference")?;
    assert!(!replayed.rendered.contains("base64"));
    assert!(!serde_json::to_string(&output.report.action_gate)?.contains(name));
    check_saved_file(saved.path(), output.report.run_id.as_str(), name)?;
    let fresh = run_review_with_clients(
        &config,
        Arc::new(ScriptedTestClient::new()),
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )?;
    assert_ne!(fresh.report.run_id, output.report.run_id);
    assert!(fresh.metrics.calls > 0);
    assert!(fresh.report.analyze.failed_analyzers.is_empty());
    let brief = output.report.brief.ok_or("missing partial report")?;
    assert!(matches!(brief.outcome, PrOutcome::RouteToPerson { .. }));
    assert!(
        !output
            .report
            .action_gate
            .ok_or("missing plan")?
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );
    Ok(())
}

fn check_saved_file(root: &Path, id: &str, name: &str) -> TestResult {
    use corbits_core::{Id, blobs::store::BlobPart};
    let stores = corbits_core_sqlite::open(&root.join(id).join("reviews.sqlite3"), "triage")?;
    let blobs = stores.blobs.clone().ok_or("missing store")?;
    let host = triage_llm::agent::ReviewHost::new(stores, Id::new(id)?)?;
    host.block_on(async {
        let run = host.runtime.open(id).await?;
        let fork = run.fork(run.state().await?.head).await?;
        for review in [run, fork] {
            let result = review.report().await?.output.ok_or("missing report")?;
            let reference = result
                .pointer("/Ok/analyze/findings/0/ext/evidence/2/data/file/blob")
                .and_then(serde_json::Value::as_str)
                .ok_or("missing reference")?;
            if review.id().as_str() == id {
                assert_eq!(reference, name);
            }

            let body = blobs
                .get(review.id(), reference, BlobPart::Content)
                .await?
                .ok_or_else(|| format!("missing file for {} (original {})", review.id(), id))?;
            assert!(body.bytes == vec![0; 2 * 1024 * 1024]);
        }
        host.runtime.shutdown().await;
        Ok(())
    })
}

#[test]
fn failed_shell_batch_and_plain_reply_require_a_fresh_completion() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".into()]),
        ephemeral: true,
        ..ReviewConfig::default()
    };
    let mut batch = reply("triage findng wrong", ANALYZER_USAGE);
    let mut done = reply("triage done", ANALYZER_USAGE)
        .tool_calls
        .pop()
        .ok_or("missing done")?;
    done.id = "done".into();
    batch.tool_calls.push(done);
    let client = Arc::new(triage_llm::MockLlmClient::new(vec![
        batch,
        ChatResponse {
            content: "Looks fine".into(),
            tool_calls: vec![],
            usage: ANALYZER_USAGE,
        },
        reply(
            "triage finding --kind defect --severity high --confidence 95 --rule timeout --title Zero --impact Empty --evidence text 'return 0' && triage done --done",
            ANALYZER_USAGE,
        ),
        reply("triage done", ANALYZER_USAGE),
        reply(
            "triage verdict 1 keep observed && triage done",
            VERIFIER_USAGE,
        ),
        reply(
            "triage summary 'Fix the timeout' && triage done",
            BRIEF_USAGE,
        ),
    ]));
    let output = run_review_with_clients(
        &config,
        Arc::clone(&client) as Arc<dyn LlmClient>,
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )?;
    assert_eq!(output.metrics.calls, 6);
    assert_eq!(output.metrics.prompt_tokens, 6300);
    assert_eq!(output.metrics.cached_tokens, 4740);
    assert_eq!(output.metrics.completion_tokens, 620);
    let requests = client.recorded_requests();
    assert!(requests.get(1).is_some_and(|r| {
        r.messages
            .iter()
            .any(|m| m.content.contains("stage is still open"))
    }));
    assert!(requests.get(2).is_some_and(|r| {
        r.messages
            .iter()
            .any(|m| m.content.contains("Text cannot submit work"))
    }));
    assert!(requests.get(3).is_some_and(|r| {
        r.messages
            .iter()
            .any(|m| m.content.contains("Run triage done with no flags"))
    }));
    let brief = output.report.brief.ok_or("missing brief")?;
    assert_eq!(brief.outcome, PrOutcome::AuthorFix);
    assert!(
        brief
            .findings
            .first()
            .is_some_and(|bf| bf.finding.anchor.is_none())
    );
    Ok(())
}

#[test]
fn final_json_alone_cannot_pass_an_unfinished_review() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".into()]),
        ephemeral: true,
        ..ReviewConfig::default()
    };
    let client = triage_llm::MockLlmClient::new(vec![
        ChatResponse {
            content: r#"{"findings":[]}"#.into(),
            tool_calls: Vec::new(),
            usage: ANALYZER_USAGE,
        };
        2
    ]);
    let err = run_review_with_clients(
        &config,
        Arc::new(client),
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )
    .err()
    .ok_or("accepted a legacy reply")?;
    assert!(err.to_string().contains("triage done"), "{err}");
    Ok(())
}

#[test]
fn corrected_verdict_dismisses_false_alarm_but_unfinished_brief_cannot_clear_merge() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".into()]),
        auto_merge_on_clean: true,
        ephemeral: true,
        ..ReviewConfig::default()
    };
    let client = triage_llm::MockLlmClient::new(vec![
        reply(&ScriptedTestClient::new().logic_content, ANALYZER_USAGE),
        reply(
            "triage verdict 1 unsure 'check' && triage done",
            VERIFIER_USAGE,
        ),
        reply(
            "triage retry 1 verdict 2 keep 'different candidate' && triage done",
            VERIFIER_USAGE,
        ),
        reply(
            "triage verdict 1 dismiss 'Caller handles zero' --done",
            VERIFIER_USAGE,
        ),
        reply("triage summary 'Ready to merge'", BRIEF_USAGE),
    ]);
    let output = run_review_with_clients(
        &config,
        Arc::new(client),
        Arc::new(FixtureShell(repo.path().to_owned())),
        TEST_MODEL_NAME,
    )?;
    assert!(matches!(
        output.report.analyze.verification,
        VerificationStatus::Verified {
            kept: 0,
            dismissed: 1,
            ..
        }
    ));
    let brief = output.report.brief.ok_or("missing brief")?;
    assert!(brief.incomplete.is_some());
    assert!(brief.summary.contains("Brief incomplete"));
    assert!(!brief.summary.contains("Ready to merge"));
    assert!(matches!(brief.outcome, PrOutcome::RouteToPerson { .. }));
    assert!(
        !output
            .report
            .action_gate
            .ok_or("missing plan")?
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );
    Ok(())
}

#[test]
fn missing_agent_cli_stops_before_inference() -> TestResult {
    use triage_llm::{IsolatedOutput, MockIsolation, MockLlmClient};
    let (repo, _docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".to_owned()]),
        ephemeral: true,
        ..ReviewConfig::default()
    };
    assert!(
        config
            .sandbox
            .open_with_cli(repo.path(), &repo.path().join("missing-triage"))
            .is_err()
    );
    let client = Arc::new(MockLlmClient::new(vec![]));
    let sandbox = Arc::new(MockIsolation::new(vec![IsolatedOutput {
        stdout: String::new(),
        stderr: "triage: command not found".into(),
        exit_code: 127,
        timed_out: false,
        truncated: false,
    }]));
    let result = run_review_with_clients(
        &config,
        Arc::<MockLlmClient>::clone(&client),
        sandbox,
        TEST_MODEL_NAME,
    );
    let error = result.err().ok_or("missing agent CLI accepted")?;
    assert!(
        error.to_string().contains("triage: command not found"),
        "{error}"
    );
    assert!(client.recorded_requests().is_empty());
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "requires native sandbox permissions"]
fn native_shell_reads_history_and_blocks_workspace_writes_and_network() -> TestResult {
    use triage_cli::SandboxBackend;
    use triage_llm::IsolatedCommand;
    let (repo, _docs) = create_test_review_repo()?;
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    let connect = IsolatedCommand::new(format!(
        "/bin/bash -c 'echo test >/dev/tcp/127.0.0.1/{}'",
        listener.local_addr()?.port()
    ));
    let write = IsolatedCommand::new("touch review-probe");
    let shell = SandboxBackend::default()
        .open_with_cli(repo.path(), Path::new(env!("CARGO_BIN_EXE_triage")))?;
    let git = shell.exec(&IsolatedCommand::new(
        "git diff HEAD~1 HEAD -- src/config.rs",
    ))?;
    assert!(git.stdout.contains("return 0;"), "{}", git.stderr);
    assert_ne!(shell.exec(&write)?.exit_code, 0);
    assert!(!repo.path().join("review-probe").exists());
    assert_ne!(shell.exec(&connect)?.exit_code, 0);
    let scratch = shell.exec(&IsolatedCommand::new(
        r#"echo ok > "$HOME/probe" && cat "$HOME/probe""#,
    ))?;
    assert_eq!(scratch.stdout.trim(), "ok", "{}", scratch.stderr);
    // A different review may store its checkpoints in the system temp directory.
    let other = TempWorkspace::create_in(Path::new("/tmp"), "neighbor")?;
    let checkpoint = other.path().join("reviews.sqlite3");
    fs::write(&checkpoint, b"saved")?;
    let path = checkpoint.display();
    let read = shell.exec(&IsolatedCommand::new(format!("cat {path}")))?;
    let overwrite = shell.exec(&IsolatedCommand::new(format!("echo modified > {path}")))?;
    assert_ne!(read.exit_code, 0);
    assert_ne!(overwrite.exit_code, 0);
    assert_eq!(fs::read(&checkpoint)?, b"saved");
    let host =
        SandboxBackend::Off.open_with_cli(repo.path(), Path::new(env!("CARGO_BIN_EXE_triage")))?;
    assert_eq!(host.exec(&connect)?.exit_code, 0);
    assert_eq!(host.exec(&write)?.exit_code, 0);
    assert!(repo.path().join("review-probe").is_file());
    let unsupported = if cfg!(target_os = "linux") {
        SandboxBackend::Seatbelt
    } else {
        SandboxBackend::Bubblewrap
    };
    assert!(
        unsupported
            .open_with_cli(repo.path(), Path::new(env!("CARGO_BIN_EXE_triage")))
            .is_err()
    );
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "requires native sandbox permissions"]
fn native_shell_files_verifies_and_briefs() -> TestResult {
    let (repo, docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".into()]),
        docs_dir: Some(docs.path().to_owned()),
        ephemeral: true,
        ..ReviewConfig::default()
    };
    let mut client = ScriptedTestClient::new();
    client.logic_content = format!(
        "git diff HEAD~1 HEAD -- src/config.rs | grep -q 'return 0' && \
         map=$(triage context map) && \
         echo \"$map\" | grep -Fq '| timeout_secs | src/config.rs | lib/remote.rs |' && \
         ! echo \"$map\" | grep -q 'Timeout Policy' && {}",
        client.logic_content
    );
    let output = run_review_with_clients(
        &config,
        Arc::new(client),
        config
            .sandbox
            .open_with_cli(repo.path(), Path::new(env!("CARGO_BIN_EXE_triage")))?,
        TEST_MODEL_NAME,
    )?;
    assert_eq!(
        output.executed_commands + output.host_commands,
        4,
        "one preflight plus three actual model calls"
    );
    assert!(matches!(
        output.report.analyze.verification,
        VerificationStatus::Verified {
            kept: 1,
            dismissed: 0,
            ..
        }
    ));
    assert_eq!(
        output.report.brief.ok_or("missing brief")?.outcome,
        PrOutcome::AuthorFix
    );
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "requires native sandbox permissions"]
fn native_shell_parallel_modules_receive_only_their_own_filings() -> TestResult {
    use triage_llm::{AgentLoopConfig, agent_cli};

    #[derive(Debug, Default)]
    struct Tags(Vec<String>);
    impl agent_cli::Commands for Tags {
        fn help(&self) -> &'static str {
            "tag NAME"
        }
        fn submit(&mut self, args: &[&str]) -> Result<(), String> {
            let ["tag", name] = args else {
                return Err("Use tag NAME".into());
            };
            self.0.push((*name).to_owned());
            Ok(())
        }
    }

    let (repo, _docs) = create_test_review_repo()?;
    let sandbox = triage_cli::SandboxBackend::default()
        .open_with_cli(repo.path(), Path::new(env!("CARGO_BIN_EXE_triage")))?;
    let host = Arc::new(triage_llm::agent::ReviewHost::new(
        corbits_core::Stores::in_memory(),
        corbits_core::node::drive::random_id(),
    )?);
    let mut config = AgentLoopConfig::new(TEST_MODEL_NAME);
    config.host = Some(Arc::downgrade(&host));
    let run = |name: &str| {
        let script = format!(
            "triage --help | grep -q 'tag NAME' && triage tag {name} | grep -q 'Saved #1' && triage done"
        );
        let client = triage_llm::MockLlmClient::new(vec![reply(&script, ANALYZER_USAGE)]);
        agent_cli::run(
            Arc::new(client),
            Arc::clone(&sandbox),
            "Tag",
            name,
            &config,
            Tags::default(),
        )
    };
    std::thread::scope(|scope| -> TestResult {
        let agents = ["alpha", "beta"].map(|name| (name, scope.spawn(move || run(name))));
        for (name, agent) in agents {
            let (tags, stopped) = agent.join().map_err(|_| "agent panicked")??;
            assert!(stopped.is_none(), "{stopped:?}");
            assert_eq!(tags.0, [name]);
        }
        Ok(())
    })
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "requires native sandbox permissions"]
fn native_shell_continues_after_overflow_without_refiling() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let config = ReviewConfig {
        repo_root: repo.path().to_owned(),
        lenses: Some(vec!["logic".into()]),
        ephemeral: true,
        ..ReviewConfig::default()
    };
    let overflow = || {
        Err(LlmError::ApiError {
            status_code: Some(400),
            body: r#"{"error":{"code":"context_length_exceeded"}}"#.into(),
        })
    };
    let filing = ScriptedTestClient::new().logic_content;
    let save = filing.split(" &&").next().ok_or("no filing")?;
    let client = Arc::new(triage_llm::MockLlmClient::from_results(vec![
        overflow(),
        Ok(reply(
            &format!("triage context map | grep -q 'src/config.rs' && {save}"),
            ANALYZER_USAGE,
        )),
        Ok(ChatResponse {
            content: "I need one more check.".into(),
            tool_calls: vec![],
            usage: ANALYZER_USAGE,
        }),
        Ok(reply("printf '%4096s\\n' previous-output", ANALYZER_USAGE)),
        overflow(),
        Ok(reply(
            "triage context 2 | grep -q previous-output && triage finding --append F1 --evidence text recovered --done",
            ANALYZER_USAGE,
        )),
        Ok(reply(
            "triage verdict 1 keep 'zero timeout' --done",
            VERIFIER_USAGE,
        )),
        Ok(reply(
            "triage question 'Expected behavior?' && printf '%4096s\\n' details",
            BRIEF_USAGE,
        )),
        overflow(),
        Ok(reply("triage summary 'Checked' --done", BRIEF_USAGE)),
    ]));
    let output = run_review_with_clients(
        &config,
        Arc::<triage_llm::MockLlmClient>::clone(&client),
        config
            .sandbox
            .open_with_cli(repo.path(), Path::new(env!("CARGO_BIN_EXE_triage")))?,
        TEST_MODEL_NAME,
    )?;
    assert_eq!(output.executed_commands, 6);
    assert_eq!(output.host_commands, 1);
    assert_eq!(output.metrics.retries, 3);
    assert_eq!(output.metrics.calls, 7);
    let requests = client.recorded_requests();
    let [
        original,
        retry,
        _,
        _,
        full,
        continued,
        verifier,
        _,
        _,
        resumed_brief,
    ] = requests.as_slice()
    else {
        return Err("unexpected requests".into());
    };
    assert_eq!(original.messages.get(1), retry.messages.get(1));
    let contains = |request: &ChatRequest, text: &str| {
        request.messages.iter().any(|m| m.content.contains(text))
    };
    assert!(contains(retry, "triage context map"));
    assert!(contains(full, "previous-output"));
    assert_eq!(full.messages.first(), continued.messages.first());
    assert!(contains(
        continued,
        "Inspect saved output with `triage context 2 |"
    ));
    assert!(contains(continued, "Already saved: F1"));
    assert!(contains(resumed_brief, "Already saved: #1"));
    assert!(
        verifier
            .messages
            .iter()
            .any(|m| m.content.contains("recovered") && m.content.contains("private-42"))
    );
    assert!(matches!(
        output.report.analyze.verification,
        VerificationStatus::Verified { kept: 1, .. }
    ));
    Ok(())
}
