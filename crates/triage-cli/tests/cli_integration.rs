//! Load-bearing integration tests for L3 `triage-cli`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use plugin_review_pack::response::{
    StructuredAnalyzerResponse, StructuredFinding, StructuredRuledOut, encode_analyzer_response,
};
use serde_json::json;
use triage_cli::{
    CliCommand, GatherPacksConfig, OutputFormat, ReasoningStrategy, ReviewConfig, parse_args,
    run_review_with_clients,
};
use triage_git::diff::{DiffLineKind, ParsedDiff};
use triage_git::domain::{
    CodeAnchor, CodeFix, PrBlockingPolicy, PrDeliveryMode, PrOutboundAction, PrOutcome, PrSeverity,
};
use triage_git::git::git_diff_parsed;
use triage_llm::ReasoningEffort;
use triage_llm::client::{ChatRequest, ChatResponse, LlmClient, TokenUsage};
use triage_llm::error::LlmError;
use triage_llm::shell::MockIsolation;
use triage_proto::stages::{ActionVisibility, VerificationStatus};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const ANALYZER_USAGE: TokenUsage = TokenUsage {
    input_tokens: 1_200,
    output_tokens: 120,
    cached_input_tokens: 960,
};
const BRIEF_JSON: &str = r#"{"summary":"Review completed across active analyzers with verified findings.","open_questions":[]}"#;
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
    fn for_diff(diff: &ParsedDiff) -> Self {
        let (anchor, evidence) = first_added_anchor(diff).map_or_else(
            || (None, "diff change detected".to_owned()),
            |(anchor, line)| (Some(anchor), line.trim().to_owned()),
        );
        let logic_payload = StructuredAnalyzerResponse {
            findings: vec![StructuredFinding {
                kind: None,
                rule: "test-edge-case".to_owned(),
                title: "Verify boundary handling on modified path".to_owned(),
                summary: "Test logic analyzer flagged the changed hunk for verification."
                    .to_owned(),
                severity: PrSeverity::Medium,
                confidence_bps: 8_500,
                anchor: anchor.clone(),
                evidence,
                fixes: vec![CodeFix {
                    description: "Return default 30 seconds instead of 0.".to_owned(),
                    replacement: "return 30;".to_owned(),
                }],
            }],
            ruled_out: vec![StructuredRuledOut {
                rule: "checked-non-empty".to_owned(),
                anchor,
                reason: "Non-empty inputs parse with a bounded default.".to_owned(),
            }],
            notes: vec!["test logic pass".to_owned()],
        };
        Self {
            logic_content: encode_analyzer_response(&logic_payload),
            empty_content: encode_analyzer_response(&StructuredAnalyzerResponse::default()),
        }
    }
}

impl LlmClient for ScriptedTestClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        request.validate()?;
        let system = request.messages.first().map_or("", |m| m.content.as_str());
        let user = request.messages.get(1).map_or("", |m| m.content.as_str());

        if user.contains("### Skeptic Verifier Task") {
            let verdicts: Vec<_> = user
                .lines()
                .filter_map(|line| line.strip_prefix("- id: "))
                .filter_map(|id| id.trim().parse::<u64>().ok())
                .map(|id| json!({ "id": id, "decision": "keep" }))
                .collect();
            return Ok(text_response(
                json!({ "verdicts": verdicts }).to_string(),
                VERIFIER_USAGE,
            ));
        }
        if system.starts_with("You are the Triage Brief Synthesizer.") {
            return Ok(text_response(BRIEF_JSON.to_owned(), BRIEF_USAGE));
        }
        let content = if user
            .lines()
            .take(10)
            .any(|line| line.contains("Line-by-Line Logic"))
        {
            self.logic_content.clone()
        } else {
            self.empty_content.clone()
        };
        Ok(text_response(content, ANALYZER_USAGE))
    }
}

const fn text_response(content: String, usage: TokenUsage) -> ChatResponse {
    ChatResponse {
        content,
        tool_calls: Vec::new(),
        usage,
    }
}

fn first_added_anchor(diff: &ParsedDiff) -> Option<(CodeAnchor, String)> {
    diff.files.iter().find_map(|file| {
        let path = file.new_path.as_deref()?;
        file.hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .find_map(|line| match (line.kind, line.new_line) {
                (DiffLineKind::Added, Some(line_no)) => {
                    Some((CodeAnchor::single_line(path, line_no), line.content.clone()))
                }
                _ => None,
            })
    })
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
    diff: &ParsedDiff,
) -> Result<triage_cli::CliReviewOutput, triage_cli::CliError> {
    run_review_with_clients(
        config,
        Arc::new(ScriptedTestClient::for_diff(diff)),
        Arc::new(MockIsolation::new(Vec::new())),
        TEST_MODEL_NAME,
    )
}

#[test]
fn review_runs_full_git_docs_review_pack_and_github_planner_pipeline() -> TestResult {
    let (repo, docs) = create_test_review_repo()?;
    let diff = git_diff_parsed(repo.path(), "HEAD~1", "HEAD")?;

    let config = ReviewConfig {
        repo_root: repo.path().to_path_buf(),
        base_ref: "HEAD~1".to_owned(),
        head_ref: "HEAD".to_owned(),
        pr_title: Some("Allow empty timeout input".to_owned()),
        docs_dir: Some(docs.path().to_path_buf()),
        ..ReviewConfig::default()
    };

    let output = run_with_scripted_clients(&config, &diff)?;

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
    assert!(output.report.analyze.per_analyzer.len() >= 4);
    assert!(matches!(
        output.report.analyze.verification,
        VerificationStatus::Verified { kept, dismissed: 0 } if kept >= 1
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
            .any(|a| matches!(a, PrOutboundAction::InlineComment { .. }))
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

    // Non-zero timings, LLM usage metrics, and rendered report contents.
    assert!(output.duration > Duration::ZERO);
    assert!(output.metrics.calls >= 6);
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
    assert!(output.rendered.contains("Executed commands: 0"));
    assert_eq!(output.executed_commands, 0);

    let json_output = run_with_scripted_clients(
        &ReviewConfig {
            output_format: OutputFormat::Json,
            ..config.clone()
        },
        &diff,
    )?;
    assert_json_report_fields(&json_output.rendered)?;

    let disabled_output = run_with_scripted_clients(
        &ReviewConfig {
            gather_packs: GatherPacksConfig {
                dep_delta: false,
                code_graph: false,
            },
            ..config.clone()
        },
        &diff,
    )?;
    let disabled_keys: Vec<&str> = disabled_output
        .report
        .artifacts
        .iter()
        .map(|meta| meta.key.as_str())
        .collect();
    assert!(!disabled_keys.contains(&"triage.dep_delta/git.dep_delta"));
    assert!(!disabled_keys.contains(&"triage.code_graph/git.code_graph"));

    assert_capped_round_handoff(config, &diff)
}

#[test]
fn review_requires_head_checked_out_and_clean() -> TestResult {
    let (repo, _docs) = create_test_review_repo()?;
    let diff = git_diff_parsed(repo.path(), "HEAD~1", "HEAD")?;
    let config = ReviewConfig {
        repo_root: repo.path().to_path_buf(),
        ..ReviewConfig::default()
    };

    repo.write_file("untracked.txt", "scratch\n")?;
    run_with_scripted_clients(&config, &diff)?;

    repo.git(&["tag", "-a", "v1", "-m", "v1"])?;
    let tagged = ReviewConfig {
        head_ref: "v1".to_owned(),
        ..config.clone()
    };
    run_with_scripted_clients(&tagged, &diff)?;

    repo.write_file("src/config.rs", "// uncommitted\n")?;
    let err = run_with_scripted_clients(&config, &diff)
        .err()
        .ok_or("dirty tree accepted")?;
    assert!(err.to_string().contains("uncommitted changes"));

    repo.git(&["checkout", "-q", "--", "src/config.rs"])?;
    repo.git(&["checkout", "-q", "--detach", "HEAD~1"])?;
    let err = run_with_scripted_clients(&tagged, &diff)
        .err()
        .ok_or("mismatched head accepted")?;
    assert!(err.to_string().contains("not checked out"));
    Ok(())
}

fn assert_capped_round_handoff(config: ReviewConfig, diff: &ParsedDiff) -> TestResult {
    let capped_output = run_with_scripted_clients(
        &ReviewConfig {
            review_round: 3,
            max_review_rounds: Some(2),
            output_format: OutputFormat::Json,
            ..config
        },
        diff,
    )?;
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
        (
            "/findings/0/fixes/0/description",
            "Return default 30 seconds instead of 0.",
        ),
        ("/findings/0/fixes/0/replacement", "return 30;"),
        ("/ruled_out/0/plugin", "triage.review.logic"),
        ("/ruled_out/0/rule", "triage.review.logic/checked-non-empty"),
        ("/ruled_out/0/path", "src/config.rs"),
        (
            "/ruled_out/0/reason",
            "Non-empty inputs parse with a bounded default.",
        ),
    ] {
        assert_eq!(v.pointer(ptr).and_then(Value::as_str), Some(expected));
    }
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
        Some(8_500)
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
        Some(7)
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
    assert_eq!(
        v.pointer("/metrics/executed_commands")
            .and_then(Value::as_u64),
        Some(0)
    );
    assert!(
        v.pointer("/metrics/duration_ms")
            .and_then(Value::as_u64)
            .is_some()
    );
    assert!(
        v.pointer("/metrics/llm_calls")
            .and_then(Value::as_u64)
            .is_some_and(|n| n >= 6)
    );
    assert!(
        v.pointer("/metrics/cache_hit_pct")
            .and_then(Value::as_f64)
            .is_some_and(|n| n > 0.0)
    );
    for ptr in ["/summary", "/findings/0/evidence"] {
        assert!(
            v.pointer(ptr)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        );
    }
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
    let diff = git_diff_parsed(repo.path(), "HEAD~1", "HEAD")?;
    let (anchor, evidence) = first_added_anchor(&diff).map_or_else(
        || (None, "diff change detected".to_owned()),
        |(a, line)| (Some(a), line.trim().to_owned()),
    );
    let critical_payload = StructuredAnalyzerResponse {
        findings: vec![StructuredFinding {
            kind: None,
            rule: "critical-auth-bypass".to_owned(),
            title: "Critical auth bypass".to_owned(),
            summary: "Verified critical defect.".to_owned(),
            severity: PrSeverity::Critical,
            confidence_bps: 9_500,
            anchor,
            evidence,
            fixes: Vec::new(),
        }],
        ruled_out: Vec::new(),
        notes: Vec::new(),
    };
    let make_client = || -> Arc<dyn LlmClient> {
        Arc::new(ScriptedTestClient {
            logic_content: encode_analyzer_response(&critical_payload),
            empty_content: encode_analyzer_response(&StructuredAnalyzerResponse::default()),
        })
    };

    let default_cfg = ReviewConfig {
        repo_root: repo.path().to_path_buf(),
        base_ref: "HEAD~1".to_owned(),
        head_ref: "HEAD".to_owned(),
        ..ReviewConfig::default()
    };
    let default_out = run_review_with_clients(
        &default_cfg,
        make_client(),
        Arc::new(MockIsolation::new(Vec::new())),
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
        Arc::new(MockIsolation::new(Vec::new())),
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
    let shell = SandboxBackend::default().open(repo.path())?;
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
    let host = SandboxBackend::Off.open(repo.path())?;
    assert_eq!(host.exec(&connect)?.exit_code, 0);
    assert_eq!(host.exec(&write)?.exit_code, 0);
    assert!(repo.path().join("review-probe").is_file());
    let unsupported = if cfg!(target_os = "linux") {
        SandboxBackend::Seatbelt
    } else {
        SandboxBackend::Bubblewrap
    };
    assert!(unsupported.open(repo.path()).is_err());
    Ok(())
}
