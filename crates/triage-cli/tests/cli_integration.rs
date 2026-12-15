//! Load-bearing integration tests for L3 `triage-cli`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use triage_cli::{
    CliCommand, GatherPacksConfig, MacOsSeatbeltIsolation, OutputFormat, ReasoningStrategy,
    ReviewConfig, parse_args, run_review,
};
use triage_git::domain::{PrBlockingPolicy, PrDeliveryMode, PrOutboundAction, PrOutcome};
use triage_llm::ReasoningEffort;
use triage_proto::isolation::{
    IsolatedCommand, Isolation, IsolationError, IsolationPolicy, NetworkPolicy,
};
use triage_proto::stages::{ActionVisibility, VerificationStatus};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    fn create(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let pid = std::process::id();
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = std::env::temp_dir().join(format!("triage-cli-{label}-{pid}-{nanos}-{seq}"));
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

#[cfg(target_os = "macos")]
fn sandbox_exec_supports_nested_apply() -> bool {
    if !Path::new("/usr/bin/sandbox-exec").is_file() {
        return false;
    }
    Command::new("/usr/bin/sandbox-exec")
        .args(["-p", "(version 1)(allow default)", "/usr/bin/true"])
        .output()
        .is_ok_and(|out| out.status.success())
}

fn create_mock_review_repo() -> Result<(TempWorkspace, TempWorkspace), Box<dyn std::error::Error>> {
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

#[test]
fn mock_review_runs_full_git_docs_review_pack_and_github_planner_pipeline() -> TestResult {
    let (repo, docs) = create_mock_review_repo()?;

    let config = ReviewConfig {
        repo_root: repo.path().to_path_buf(),
        base_ref: "HEAD~1".to_owned(),
        head_ref: "HEAD".to_owned(),
        pr_title: Some("Allow empty timeout input".to_owned()),
        docs_dir: Some(docs.path().to_path_buf()),
        mock: true,
        ..ReviewConfig::default()
    };

    let output = run_review(&config)?;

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
            .any(|bf| bf.finding.rule_id.as_str() == "triage.review.logic/mock-edge-case")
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
            .contains("triage.review.logic/mock-edge-case")
    );
    assert!(output.rendered.contains("src/config.rs"));
    assert!(output.rendered.contains("Wall-clock duration:"));
    assert!(output.rendered.contains("Executed commands: 0"));
    assert_eq!(output.executed_commands, 0);

    let json_output = run_review(&ReviewConfig {
        output_format: OutputFormat::Json,
        ..config.clone()
    })?;
    assert_json_report_fields(&json_output.rendered)?;

    let disabled_output = run_review(&ReviewConfig {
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

fn assert_capped_round_handoff(config: ReviewConfig) -> TestResult {
    let capped_output = run_review(&ReviewConfig {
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
        ("/verification_status", "verified"),
        ("/findings/0/rule", "triage.review.logic/mock-edge-case"),
        ("/findings/0/plugin", "triage.review.logic"),
        ("/findings/0/severity", "medium"),
        (
            "/findings/0/title",
            "Verify boundary handling on modified path",
        ),
        (
            "/findings/0/summary",
            "Mock logic analyzer flagged the changed hunk for verification.",
        ),
        ("/findings/0/path", "src/config.rs"),
    ] {
        assert_eq!(v.pointer(ptr).and_then(Value::as_str), Some(expected));
    }
    assert_eq!(v.pointer("/blocking").and_then(Value::as_bool), Some(false));
    assert!(
        v.pointer("/verification_reason")
            .is_some_and(Value::is_null)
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
    Ok(())
}

#[test]
fn cli_arg_parsing_and_seatbelt_isolation_enforce_flags_and_cwd_bounds() -> TestResult {
    let defaults = ReviewConfig::default();
    assert!(defaults.gather_packs.dep_delta);
    assert!(defaults.gather_packs.code_graph);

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

    let unknown_err = parse_args(["review", "--bogus-flag"]);
    assert!(unknown_err.is_err());
    let bad_effort = parse_args(["review", "--reasoning-effort", "ultra"]);
    assert!(bad_effort.is_err());

    // Seatbelt isolation validates cwd bounds and rejects path escapes.
    let repo = TempWorkspace::create("seatbelt-repo")?;
    let outside = TempWorkspace::create("seatbelt-outside")?;
    let isolation = MacOsSeatbeltIsolation::new(repo.path())?;
    assert_eq!(
        isolation.policy(),
        IsolationPolicy {
            writable_scratch: true,
            network: NetworkPolicy::Denied,
        }
    );

    let profile = isolation.build_seatbelt_profile()?;
    assert!(profile.contains("(deny default)"));
    assert!(profile.contains("(deny network*)"));
    assert!(profile.contains("(deny file-write*"));

    assert!(matches!(
        isolation.clone().with_cwd(outside.path()),
        Err(IsolationError::InvalidCommand(_))
    ));
    assert!(matches!(
        isolation.clone().with_cwd(".."),
        Err(IsolationError::InvalidCommand(_))
    ));
    #[cfg(unix)]
    {
        let link_path = repo.path().join("escape_link");
        std::os::unix::fs::symlink(outside.path(), &link_path)?;
        assert!(matches!(
            isolation.clone().with_cwd(&link_path),
            Err(IsolationError::InvalidCommand(_))
        ));
    }
    assert!(matches!(
        isolation.exec(&IsolatedCommand::new("   ")),
        Err(IsolationError::InvalidCommand(_))
    ));

    #[cfg(target_os = "macos")]
    if sandbox_exec_supports_nested_apply() {
        let out = isolation.exec(&IsolatedCommand::new("pwd").with_timeout_ms(5_000))?;
        assert_eq!(out.exit_code, 0, "pwd stderr: {}", out.stderr);
        assert!(!out.timed_out);
        assert_eq!(Path::new(out.stdout.trim()), isolation.repo_root());

        let orphan_start = std::time::Instant::now();
        let orphan_out = isolation
            .exec(&IsolatedCommand::new("(sleep 30) & echo done").with_timeout_ms(5_000))?;
        assert!(
            orphan_start.elapsed() < Duration::from_secs(2),
            "seatbelt exec hung on background grandchild: elapsed={:?}",
            orphan_start.elapsed()
        );
        assert_eq!(orphan_out.exit_code, 0, "stderr: {}", orphan_out.stderr);
        assert!(!orphan_out.timed_out);
        assert_eq!(orphan_out.stdout.trim(), "done");
    }

    Ok(())
}
