use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use plugin_git::history::{gather_file_history, render_file_history_section};
use plugin_git::regression::{gather_regression_surface, render_regression_section};
use plugin_git::{
    GitContextGatherPlugin, GitGatherConfig, GitPluginPack, build_mermaid_flowchart,
    extract_changed_files,
};
use triage_git::CodePrDomain;
use triage_git::artifacts::{
    ChangedFileEntry, ChangedFilesArtifact, DiffArtifact, FlowchartArtifact, LineageArtifact,
};
use triage_git::diff::{DiffLineKind, FileStatus};
use triage_git::domain::{LinkedDoc, PrEvent, PrReviewContext, PrTrigger};
use triage_git::git::{git_diff_parsed, git_rev_parse};
use triage_proto::artifact::{
    ArtifactReader, ArtifactSpec as _, Audience, ContextScope, ContextSection, StoreError,
};
use triage_proto::builtin::cache::InMemoryGatherCache;
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, GateMode, Policy, PolicySnapshot};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{
    ArtifactKey, KeyError, PluginId, PluginVersion, RevisionKey, RunId, SubjectKey,
};
use triage_proto::stages::{Analyzer, EventRouter, ReviewPlan, RouteCommand, RouteOutput, RunMeta};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct TestPrRouter;

impl EventRouter<CodePrDomain> for TestPrRouter {
    fn route(
        &self,
        trigger: &PrTrigger,
        _policy: &PolicySnapshot<CodePrDomain>,
    ) -> Result<RouteOutput<CodePrDomain>, StageError> {
        let commands = match trigger {
            PrTrigger::PrOpened(ev) | PrTrigger::PrSynchronized(ev) => {
                vec![RouteCommand::RunReview(ReviewPlan {
                    run_id: ev.run_id.clone(),
                    subject: SubjectKey::parse(format!("github:{}#{}", ev.repo, ev.pr_number))?,
                    revision: ev.head_sha.clone(),
                    review: ev.context.clone(),
                })]
            }
            PrTrigger::ReviewComment(_) | PrTrigger::ChatMention(_) | PrTrigger::CronTick(_) => {
                vec![RouteCommand::Ignore {
                    reason: "not a PR review trigger".to_owned(),
                }]
            }
        };
        Ok(RouteOutput { commands })
    }
}

struct AudienceProbeAnalyzer {
    id: PluginId,
    version: PluginVersion,
    scope: ContextScope,
}

impl AudienceProbeAnalyzer {
    fn new(id: &str, scope: ContextScope) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse(id)?,
            version: PluginVersion::parse("0.1.0")?,
            scope,
        })
    }
}

impl Analyzer<CodePrDomain> for AudienceProbeAnalyzer {
    fn id(&self) -> PluginId {
        self.id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::PureCompute
    }

    fn context_scope(&self) -> ContextScope {
        self.scope
    }

    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError> {
        Ok(vec![DiffArtifact::key()?, ChangedFilesArtifact::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let diff = artifacts.get_required::<DiffArtifact>()?;
        let changed = artifacts.get_required::<ChangedFilesArtifact>()?;
        let flowchart_note = match self.scope {
            ContextScope::LeanOnly => match artifacts.get::<FlowchartArtifact>() {
                Err(StoreError::AudienceDenied { .. }) => "flowchart-denied".to_owned(),
                other => {
                    return Err(StageError::execution(
                        "analyze",
                        format!("expected AudienceDenied for flowchart, got {other:?}"),
                    ));
                }
            },
            ContextScope::Full => {
                let chart = artifacts.get_required::<FlowchartArtifact>()?;
                format!("flowchart:{}", chart.payload.title)
            }
        };
        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings: Vec::new(),
            ruled_out: Vec::new(),
            notes: vec![
                format!("diff-files:{}", diff.payload.diff.files.len()),
                format!("changed-files:{}", changed.payload.files.len()),
                flowchart_note,
            ],
            skipped: false,
        })
    }
}

fn run_git(repo: &Path, args: &[&str]) -> TestResult {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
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
    Ok(())
}

fn setup_sample_repo(repo: &Path) -> Result<(String, String), Box<dyn std::error::Error>> {
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    let api_src = repo.join("packages/api/src");
    let migrations = repo.join("migrations");
    fs::create_dir_all(&api_src)?;
    fs::create_dir_all(&migrations)?;

    fs::write(
        api_src.join("routes.ts"),
        "export function registerRoutes() {\n  return ['/v1/health'];\n}\n",
    )?;
    fs::write(repo.join("Dockerfile"), "FROM node:20.11-alpine\n")?;

    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(
        api_src.join("routes.ts"),
        "export function registerRoutes() {\n  return ['/v1/health', '/v1/ready'];\n}\n",
    )?;
    fs::write(
        migrations.join("001_init.sql"),
        "CREATE TABLE sessions (id TEXT PRIMARY KEY);\n",
    )?;
    fs::write(repo.join("Dockerfile"), "FROM node:22-alpine\n")?;

    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "head"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    Ok((base_sha, head_sha))
}

fn make_pr_trigger(
    run_id: &str,
    repo_root: &Path,
    base_sha: &str,
    head_sha: &str,
    pr_body: &str,
) -> Result<PrTrigger, Box<dyn std::error::Error>> {
    Ok(PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse(run_id)?,
        repo: "acme/payments".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse(head_sha)?,
        author: "alice".to_owned(),
        context: PrReviewContext {
            repo_root: repo_root.to_path_buf(),
            base_ref: base_sha.to_owned(),
            head_ref: head_sha.to_owned(),
            pr_title: "Add readiness endpoint".to_owned(),
            pr_body: pr_body.to_owned(),
            linked_docs: vec![LinkedDoc {
                id: "ISSUE-101".to_owned(),
                title: "Readiness probe".to_owned(),
                source: "linear".to_owned(),
                content: "Expose /v1/ready.".to_owned(),
            }],
            changed_paths_override: None,
            review_round: 1,
        },
    })))
}

#[test]
fn real_git_repo_extracts_changed_files_and_mermaid_flowchart() -> TestResult {
    let tmp = TempDir::new("plugin-git-gather")?;
    let (base_sha, head_sha) = setup_sample_repo(tmp.path())?;

    let diff = git_diff_parsed(tmp.path(), &base_sha, &head_sha)?;
    let changed = extract_changed_files(&diff);
    assert_eq!(changed.files.len(), 3);

    let by_path: BTreeMap<&str, &ChangedFileEntry> = changed
        .files
        .iter()
        .map(|entry| (entry.path.as_str(), entry))
        .collect();
    assert_eq!(
        by_path.get("migrations/001_init.sql").map(|f| f.status),
        Some(FileStatus::Added)
    );
    assert_eq!(
        by_path.get("packages/api/src/routes.ts").map(|f| f.status),
        Some(FileStatus::Modified)
    );

    let flowchart = build_mermaid_flowchart(&changed, None);
    assert_eq!(flowchart.title, "Change Map (3 files)");
    assert!(flowchart.mermaid.starts_with("flowchart LR\n"));
    assert!(flowchart.mermaid.contains("subgraph g0[\"migrations\"]"));
    assert!(flowchart.mermaid.contains("packages/api"));
    assert!(flowchart.mermaid.contains("src/routes.ts"));

    // Flowchart is unlimited by default (None) and caps deterministically under Some(limit).
    let many_files = ChangedFilesArtifact {
        files: (0..25)
            .map(|idx| ChangedFileEntry {
                path: format!("src/file_{idx:02}.rs"),
                status: FileStatus::Modified,
                additions: idx + 1,
                deletions: 0,
            })
            .collect(),
    };
    let unlimited_chart = build_mermaid_flowchart(&many_files, None);
    assert_eq!(unlimited_chart.title, "Change Map (25 files)");
    assert!(unlimited_chart.mermaid.contains("n24["));
    assert!(!unlimited_chart.mermaid.contains("n25["));

    let capped_chart = build_mermaid_flowchart(&many_files, Some(20));
    assert_eq!(capped_chart.title, "Change Map (25 files)");
    assert!(capped_chart.mermaid.contains("n19["));
    assert!(!capped_chart.mermaid.contains("n20["));

    Ok(())
}

#[test]
fn engine_gather_emits_three_artifacts_and_enforces_audience() -> TestResult {
    let tmp = TempDir::new("plugin-git-audience")?;
    let (base_sha, head_sha) = setup_sample_repo(tmp.path())?;

    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(GitPluginPack::new())?;
    engine.add_analyzer(AudienceProbeAnalyzer::new(
        "test.lean-probe",
        ContextScope::LeanOnly,
    )?);
    engine.add_analyzer(AudienceProbeAnalyzer::new(
        "test.full-probe",
        ContextScope::Full,
    )?);

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let trigger = make_pr_trigger("run-1", tmp.path(), &base_sha, &head_sha, "initial body")?;
    let report = engine.handle_trigger(trigger, &policy)?;
    let review = report.reviews.first().ok_or("expected one review report")?;

    let keys: BTreeSet<&str> = review
        .artifacts
        .iter()
        .map(|meta| meta.key.as_str())
        .collect();
    assert_eq!(
        keys,
        BTreeSet::from([
            "triage.git/diff",
            "triage.git/changed-files",
            "triage.git/change-clusters",
            "triage.git/flowchart",
            "triage.git/git.lineage",
            "triage.git/file-history",
            "triage.git/regression-surface",
            "triage.git/blast-radius",
            "triage.git/size-fit",
            "triage.git/change-risk",
            "triage.git/review-routing",
        ])
    );

    let notes: BTreeSet<&str> = review
        .analyze
        .per_analyzer
        .iter()
        .flat_map(|out| out.notes.iter().map(String::as_str))
        .collect();
    assert!(notes.contains("diff-files:3"));
    assert!(notes.contains("changed-files:3"));
    assert!(notes.contains("flowchart-denied"));
    assert!(notes.contains("flowchart:Change Map (3 files)"));

    Ok(())
}

#[test]
fn gather_cache_hashes_only_git_inputs_and_enforces_diff_limit() -> TestResult {
    let tmp = TempDir::new("plugin-git-cache")?;
    let (base_sha, head_sha) = setup_sample_repo(tmp.path())?;

    let cache_store = InMemoryGatherCache::new();
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(GitPluginPack::new())?;
    engine.set_gather_cache(cache_store.clone());

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let trigger1 = make_pr_trigger("run-1", tmp.path(), &base_sha, &head_sha, "initial body")?;
    let report1 = engine.handle_trigger(trigger1, &policy)?;
    let call1 = report1
        .reviews
        .first()
        .and_then(|r| r.gather.calls.first())
        .ok_or("expected gather call 1")?;
    assert!(!call1.from_cache);

    // Mutating non-git PR metadata must still hit cache because cache_input_hash hashes only git inputs.
    let trigger2 = PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse("run-2")?,
        repo: "acme/payments".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse(&head_sha)?,
        author: "alice".to_owned(),
        context: PrReviewContext {
            repo_root: tmp.path().to_path_buf(),
            base_ref: base_sha.clone(),
            head_ref: head_sha.clone(),
            pr_title: "Completely different title".to_owned(),
            pr_body: "Completely different body with extra constraints.".to_owned(),
            linked_docs: vec![LinkedDoc {
                id: "ISSUE-999".to_owned(),
                title: "Different doc".to_owned(),
                source: "jira".to_owned(),
                content: "Totally different linked doc content.".to_owned(),
            }],
            changed_paths_override: Some(vec!["ignored.rs".to_owned()]),
            review_round: 1,
        },
    }));
    let report2 = engine.handle_trigger(trigger2, &policy)?;
    let call2 = report2
        .reviews
        .first()
        .and_then(|r| r.gather.calls.first())
        .ok_or("expected gather call 2")?;
    assert!(call2.from_cache);
    assert_eq!(cache_store.misses(), 1);
    assert_eq!(cache_store.writes(), 1);
    assert_eq!(cache_store.hits(), 1);

    // Changing a GitGatherConfig limit produces a distinct cache key and misses cache.
    let mut engine_capped = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    let capped_cfg = GitGatherConfig::new().with_max_flowchart_nodes(Some(2));
    engine_capped.add_gather_plugin(GitContextGatherPlugin::new()?.with_config(capped_cfg));
    engine_capped.set_gather_cache(cache_store.clone());

    let trigger3 = make_pr_trigger("run-3", tmp.path(), &base_sha, &head_sha, "initial body")?;
    let report3 = engine_capped.handle_trigger(trigger3, &policy)?;
    let call3 = report3
        .reviews
        .first()
        .and_then(|r| r.gather.calls.first())
        .ok_or("expected gather call 3")?;
    assert!(!call3.from_cache);
    assert_eq!(cache_store.misses(), 2);
    assert_eq!(cache_store.writes(), 2);

    // Tiny max_diff_bytes degrades gracefully via numstat/name-status instead of hard-failing Stage 2.
    let captured_fallback: CapturedGatherSnapshot = Arc::new(Mutex::new(None));
    let mut engine_tiny_diff = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    let tiny_cfg = GitGatherConfig::new().with_max_diff_bytes(Some(16));
    engine_tiny_diff.register_pack(GitPluginPack::new().with_config(tiny_cfg))?;
    engine_tiny_diff.add_analyzer(GatherSnapshotProbe {
        id: PluginId::parse("test.fallback-probe")?,
        version: PluginVersion::parse("0.1.0")?,
        captured: Arc::clone(&captured_fallback),
    });
    let trigger4 = make_pr_trigger("run-4", tmp.path(), &base_sha, &head_sha, "initial body")?;
    engine_tiny_diff.handle_trigger(trigger4, &policy)?;
    let (fallback_diff, fallback_changed, _) = captured_fallback
        .lock()
        .map_err(|_| "lock poisoned")?
        .take()
        .ok_or("expected fallback snapshot")?;
    assert_eq!(fallback_changed.files.len(), 3);
    assert_eq!(fallback_diff.diff.files.len(), 3);
    assert!(fallback_diff.diff.files.iter().all(|f| f.hunks.is_empty()));
    let routes = fallback_diff
        .diff
        .files
        .iter()
        .find(|f| f.display_path() == Some("packages/api/src/routes.ts"))
        .ok_or("missing routes.ts in fallback diff")?;
    assert_eq!(routes.status, FileStatus::Modified);
    assert_eq!(routes.additions, 1);
    assert_eq!(routes.deletions, 1);

    Ok(())
}

#[test]
fn mermaid_sanitization_strips_backslash_hash_controls_and_empty_labels() {
    let changed = ChangedFilesArtifact {
        files: vec![
            ChangedFileEntry {
                path: "###/\x07\u{0085}\u{2028}\u{2029}\\".to_owned(),
                status: FileStatus::Modified,
                additions: 3,
                deletions: 1,
            },
            ChangedFileEntry {
                path: "pkg/dir#quot;/file\\".to_owned(),
                status: FileStatus::Added,
                additions: 2,
                deletions: 0,
            },
        ],
    };

    let chart = build_mermaid_flowchart(&changed, None);
    assert!(!chart.mermaid.contains('\\'));
    assert!(!chart.mermaid.contains('#'));
    assert!(!chart.mermaid.contains('\x07'));
    assert!(!chart.mermaid.contains('\u{0085}'));
    assert!(!chart.mermaid.contains('\u{2028}'));
    assert!(!chart.mermaid.contains('\u{2029}'));
    assert!(chart.mermaid.contains("subgraph g0[\"unnamed\"]"));
    assert!(chart.mermaid.contains("n0[\"unnamed (+3/-1)\"]"));
    assert!(chart.mermaid.contains("dirquot;/file (+2/-0)"));
}

type CapturedLineage = Arc<Mutex<Option<(LineageArtifact, Vec<ContextSection>)>>>;

struct LineageProbeAnalyzer {
    id: PluginId,
    version: PluginVersion,
    captured: CapturedLineage,
}

impl Analyzer<CodePrDomain> for LineageProbeAnalyzer {
    fn id(&self) -> PluginId {
        self.id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::PureCompute
    }
    fn context_scope(&self) -> ContextScope {
        ContextScope::Full
    }
    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError> {
        Ok(vec![LineageArtifact::key()?])
    }
    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let lineage = artifacts.get_required::<LineageArtifact>()?.payload;
        assert!(
            artifacts
                .context_sections_for(Audience::Lean)
                .iter()
                .all(|s| s.heading != "Git & Stack Lineage" && s.heading != "Change Clusters")
        );
        let sections = artifacts.context_sections_for(Audience::Full);
        *self
            .captured
            .lock()
            .map_err(|_| StageError::execution("analyze", "lineage probe lock poisoned"))? =
            Some((lineage, sections));
        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings: Vec::new(),
            ruled_out: Vec::new(),
            notes: Vec::new(),
            skipped: false,
        })
    }
}

fn setup_stacked_repo(repo: &Path) -> Result<(String, String), Box<dyn std::error::Error>> {
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::create_dir_all(repo.join("src"))?;
    fs::write(repo.join("src/lib.rs"), "pub fn base() -> u32 { 1 }\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "chore: initial main"])?;

    run_git(repo, &["checkout", "-q", "-b", "feat/parent"])?;
    fs::write(
        repo.join("src/parent_contract.rs"),
        "pub struct Token(pub u64);\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "feat: add parent contract"])?;
    fs::write(repo.join("src/shared.rs"), "pub const VERSION: u32 = 2;\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "feat: add shared version"])?;
    let parent_sha = git_rev_parse(repo, "HEAD")?;

    run_git(repo, &["checkout", "-q", "-b", "feat/child"])?;
    fs::write(
        repo.join("src/child_feature.rs"),
        "pub fn use_token() -> u64 { 42 }\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "feat: wire child feature"])?;
    fs::write(
        repo.join("src/child_feature.rs"),
        "pub fn use_token() -> u64 { 99 }\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "fix: child return value"])?;
    let child_sha = git_rev_parse(repo, "HEAD")?;

    // Advance main after the stack branched to verify merge-base and behind-base counts.
    run_git(repo, &["checkout", "-q", "main"])?;
    fs::write(repo.join("README.md"), "# Main\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "docs: update main readme"])?;

    Ok((parent_sha, child_sha))
}

fn gather_lineage_via_engine(
    repo: &Path,
    base_ref: &str,
    head_ref: &str,
) -> Result<(LineageArtifact, ContextSection), Box<dyn std::error::Error>> {
    let captured: CapturedLineage = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(GitPluginPack::new())?;
    engine.add_analyzer(LineageProbeAnalyzer {
        id: PluginId::parse("test.lineage-probe")?,
        version: PluginVersion::parse("0.1.0")?,
        captured: Arc::clone(&captured),
    });

    let trigger = make_pr_trigger("run-lineage", repo, base_ref, head_ref, "")?;
    let _report = engine.handle_trigger(trigger, &Policy::<CodePrDomain>::new(GateMode::Active))?;
    let (lineage, sections) = captured
        .lock()
        .map_err(|_| "lock poisoned")?
        .take()
        .ok_or("probe analyzer did not capture lineage")?;
    let section = sections
        .into_iter()
        .find(|s| s.heading == "Git & Stack Lineage")
        .ok_or("missing Git & Stack Lineage section")?;
    Ok((lineage, section))
}

#[test]
fn stacked_pr_detects_named_branch_and_rejects_raw_sha_or_relative_refs() -> TestResult {
    let tmp = TempDir::new("plugin-git-stacked")?;
    let (parent_sha, child_sha) = setup_stacked_repo(tmp.path())?;

    let (lineage, section) = gather_lineage_via_engine(tmp.path(), "feat/parent", "feat/child")?;
    assert!(lineage.is_stacked);
    assert_eq!(lineage.default_branch.as_deref(), Some("main"));
    assert_eq!(lineage.own_commit_count, 2);
    assert_eq!(lineage.stack_commit_count, 2);
    assert_eq!(lineage.stack_changed_file_count, 2);
    assert_eq!(
        lineage.stack_changed_files,
        vec!["src/parent_contract.rs", "src/shared.rs"]
    );
    let own_subjects: Vec<&str> = lineage
        .own_commits
        .iter()
        .map(|c| c.subject.as_str())
        .collect();
    assert_eq!(
        own_subjects,
        vec!["fix: child return value", "feat: wire child feature"]
    );
    let stack_subjects: Vec<&str> = lineage
        .stack_commits
        .iter()
        .map(|c| c.subject.as_str())
        .collect();
    assert_eq!(
        stack_subjects,
        vec!["feat: add shared version", "feat: add parent contract"]
    );

    assert!(section.body.contains("feat: wire child feature"));
    assert!(section.body.contains("feat: add parent contract"));
    assert!(section.body.contains("src/parent_contract.rs"));
    assert!(section.body.contains("src/shared.rs"));

    // Raw commit SHA base_ref and HEAD~1 relative base_ref must NOT trigger false stacked detection.
    let (sha_lineage, sha_section) =
        gather_lineage_via_engine(tmp.path(), parent_sha.as_str(), child_sha.as_str())?;
    assert!(!sha_lineage.is_stacked);
    assert_eq!(sha_lineage.stack_commit_count, 0);
    assert!(!sha_section.body.contains("src/parent_contract.rs"));

    run_git(tmp.path(), &["checkout", "-q", "feat/child"])?;
    let (rel_lineage, rel_section) = gather_lineage_via_engine(tmp.path(), "HEAD~1", "HEAD")?;
    assert!(!rel_lineage.is_stacked);
    assert_eq!(rel_lineage.stack_commit_count, 0);
    assert!(!rel_section.body.contains("src/parent_contract.rs"));

    Ok(())
}

#[test]
fn non_stacked_pr_emits_own_commits_without_foundation_stack() -> TestResult {
    let tmp = TempDir::new("plugin-git-non-stacked")?;
    let (_parent_sha, _child_sha) = setup_stacked_repo(tmp.path())?;

    let (lineage, section) = gather_lineage_via_engine(tmp.path(), "main", "feat/parent")?;
    assert!(!lineage.is_stacked);
    assert_eq!(lineage.default_branch.as_deref(), Some("main"));
    assert_eq!(lineage.behind_base_count, 1);
    assert_eq!(lineage.own_commit_count, 2);
    assert_eq!(lineage.stack_commit_count, 0);
    assert_eq!(lineage.stack_commits, Vec::new());
    assert_eq!(lineage.stack_changed_files, Vec::<String>::new());

    assert!(section.body.contains("feat: add parent contract"));
    assert!(section.body.contains("feat: add shared version"));

    Ok(())
}

type CapturedGatherSnapshot =
    Arc<Mutex<Option<(DiffArtifact, ChangedFilesArtifact, Vec<ContextSection>)>>>;

struct GatherSnapshotProbe {
    id: PluginId,
    version: PluginVersion,
    captured: CapturedGatherSnapshot,
}

impl Analyzer<CodePrDomain> for GatherSnapshotProbe {
    fn id(&self) -> PluginId {
        self.id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::PureCompute
    }
    fn context_scope(&self) -> ContextScope {
        ContextScope::Full
    }
    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError> {
        Ok(vec![DiffArtifact::key()?, ChangedFilesArtifact::key()?])
    }
    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let diff = artifacts.get_required::<DiffArtifact>()?.payload;
        let changed = artifacts.get_required::<ChangedFilesArtifact>()?.payload;
        assert!(
            artifacts
                .context_sections_for(Audience::Lean)
                .iter()
                .all(|s| s.heading != "Change Clusters" && s.heading != "Git & Stack Lineage")
        );
        // Every section a full-context lens gets: the lean ones and the full ones.
        let sections = artifacts.context_sections();
        *self
            .captured
            .lock()
            .map_err(|_| StageError::execution("analyze", "snapshot probe lock poisoned"))? =
            Some((diff, changed, sections));
        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings: Vec::new(),
            ruled_out: Vec::new(),
            notes: Vec::new(),
            skipped: false,
        })
    }
}

fn gather_snapshot_via_engine(
    repo: &Path,
    base_ref: &str,
    head_ref: &str,
) -> Result<(DiffArtifact, ChangedFilesArtifact, Vec<ContextSection>), Box<dyn std::error::Error>> {
    let captured: CapturedGatherSnapshot = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(GitPluginPack::new())?;
    engine.add_analyzer(GatherSnapshotProbe {
        id: PluginId::parse("test.snapshot-probe")?,
        version: PluginVersion::parse("0.1.0")?,
        captured: Arc::clone(&captured),
    });
    let trigger = make_pr_trigger("run-snapshot", repo, base_ref, head_ref, "")?;
    let _ = engine.handle_trigger(trigger, &Policy::<CodePrDomain>::new(GateMode::Active))?;
    captured
        .lock()
        .map_err(|_| "lock poisoned")?
        .take()
        .ok_or_else(|| "snapshot probe did not capture artifacts".into())
}

#[test]
fn diverged_base_commits_do_not_pollute_diff_or_changed_files() -> TestResult {
    let tmp = TempDir::new("plugin-git-merge-base-diff")?;
    let (_parent_sha, _child_sha) = setup_stacked_repo(tmp.path())?;

    // `main` has a post-split commit touching `README.md`; merge-base diffing must exclude it.
    let (diff, changed, sections) = gather_snapshot_via_engine(tmp.path(), "main", "feat/parent")?;
    let changed_paths: Vec<&str> = changed.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        changed_paths,
        vec!["src/parent_contract.rs", "src/shared.rs"]
    );
    assert_eq!(diff.diff.files.len(), 2);
    assert!(
        diff.diff
            .files
            .iter()
            .all(|f| f.display_path() != Some("README.md"))
    );
    // Single cluster (`src`) with only 2 files does not emit Change Clusters.
    assert!(sections.iter().all(|s| s.heading != "Change Clusters"));
    Ok(())
}

#[test]
fn change_clusters_section_emits_deterministically_with_churn_sorting_and_overflow() -> TestResult {
    let tmp = TempDir::new("plugin-git-clusters")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(repo.join("README.md"), "# Repo\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    // Multi-subsystem diff: packages/api has highest churn, crates/core second, migrations third.
    fs::create_dir_all(repo.join("packages/api/src"))?;
    fs::create_dir_all(repo.join("crates/core/src"))?;
    fs::create_dir_all(repo.join("migrations"))?;
    fs::write(
        repo.join("packages/api/src/routes.ts"),
        "a\nb\nc\nd\ne\nf\ng\nh\n",
    )?;
    fs::write(repo.join("packages/api/src/types.ts"), "x\ny\n")?;
    fs::write(repo.join("crates/core/src/lib.rs"), "1\n2\n3\n4\n")?;
    fs::write(repo.join("migrations/001.sql"), "SELECT 1;\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "multi-subsystem"])?;
    let multi_sha = git_rev_parse(repo, "HEAD")?;

    let (_, _, sections) = gather_snapshot_via_engine(repo, &base_sha, &multi_sha)?;
    // Small/medium diffs (<= 15 files) do not duplicate the changed-files list with Change Clusters.
    assert!(sections.iter().all(|s| s.heading != "Change Clusters"));

    // 15 files stays below the > 15 threshold; 16 files triggers Change Clusters with `+4 more` cap.
    run_git(repo, &["checkout", "-q", "-b", "single-large", &base_sha])?;
    fs::create_dir_all(repo.join("crates/big/src"))?;
    for idx in 0..15_usize {
        let body = "line\n".repeat(idx + 1);
        fs::write(repo.join(format!("crates/big/src/f{idx:02}.rs")), body)?;
    }
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "15 files in one cluster"])?;
    let fifteen_sha = git_rev_parse(repo, "HEAD")?;
    let (_, _, fifteen_sections) = gather_snapshot_via_engine(repo, &base_sha, &fifteen_sha)?;
    assert!(
        fifteen_sections
            .iter()
            .all(|s| s.heading != "Change Clusters")
    );

    fs::write(repo.join("crates/big/src/f15.rs"), "line\n".repeat(16))?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "16th file triggers clusters"])?;
    let large_sha = git_rev_parse(repo, "HEAD")?;

    let (_, _, large_sections) = gather_snapshot_via_engine(repo, &base_sha, &large_sha)?;
    let large_clusters = large_sections
        .iter()
        .find(|s| s.heading == "Change Clusters")
        .ok_or("expected Change Clusters section for 16-file diff")?;
    assert!(
        large_clusters
            .body
            .contains("**crates/big** (16 files, +136/-0)")
    );
    assert!(
        large_clusters
            .body
            .contains("`crates/big/src/f15.rs` (+16/-0)")
    );
    assert!(
        large_clusters
            .body
            .contains("`crates/big/src/f04.rs` (+5/-0)")
    );
    assert!(!large_clusters.body.contains("f03.rs"));
    assert!(large_clusters.body.ends_with(", +4 more\n"));

    // >24 distinct clusters are capped at 24 with an explicit overflow note.
    run_git(repo, &["checkout", "-q", "-b", "many-clusters", &base_sha])?;
    for idx in 0..27_usize {
        let dir = repo.join(format!("mod_{idx:02}"));
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("lib.rs"), "pub fn f() {}\n")?;
    }
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "27 clusters"])?;
    let many_clusters_sha = git_rev_parse(repo, "HEAD")?;
    let (_, _, many_sections) = gather_snapshot_via_engine(repo, &base_sha, &many_clusters_sha)?;
    let capped_clusters = many_sections
        .iter()
        .find(|s| s.heading == "Change Clusters")
        .ok_or("expected Change Clusters section for 27 clusters")?;
    assert_eq!(capped_clusters.body.lines().count(), 25);
    assert!(
        capped_clusters
            .body
            .ends_with("- ... and 3 more change cluster(s)\n")
    );

    Ok(())
}

#[test]
fn small_pr_diff_includes_wide_ten_line_context() -> TestResult {
    let tmp = TempDir::new("plugin-git-wide-context")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::create_dir_all(repo.join("src"))?;
    let mut base_src = String::new();
    for line in 1..=32_u32 {
        let _ = writeln!(base_src, "let line_{line:02} = {line};");
    }
    fs::write(repo.join("src/guard.rs"), &base_src)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    let head_src = base_src.replace("let line_20 = 20;", "let line_20 = 999;");
    fs::write(repo.join("src/guard.rs"), head_src)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "edit line 20"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let (diff, _, _) = gather_snapshot_via_engine(repo, &base_sha, &head_sha)?;
    let file = diff
        .diff
        .files
        .first()
        .ok_or("expected one diff file for src/guard.rs")?;
    let hunk = file.hunks.first().ok_or("expected one diff hunk")?;
    assert_eq!(hunk.new_line_range(), Some((10, 30)));
    for ctx_line in 11..=14_u32 {
        assert!(
            hunk.lines
                .iter()
                .any(|l| l.kind == DiffLineKind::Context && l.new_line == Some(ctx_line)),
            "expected -U10 context line {ctx_line} above edit"
        );
    }
    assert!(
        hunk.lines
            .iter()
            .all(|l| l.new_line != Some(9) && l.new_line != Some(31))
    );
    Ok(())
}

#[test]
fn oversized_wide_diff_falls_back_to_three_line_context() -> TestResult {
    let tmp = TempDir::new("plugin-git-wide-fallback")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::create_dir_all(repo.join("src"))?;
    let padding = "x".repeat(380);
    let mut base_src = String::new();
    let mut head_src = String::new();
    for section in 0..20_u32 {
        for offset in 1..=30_u32 {
            let line_no = section * 30 + offset;
            let _ = writeln!(base_src, "let line_{line_no:04} = \"{padding}\";");
            if offset == 15 {
                let _ = writeln!(head_src, "let line_{line_no:04} = \"changed_{padding}\";");
            } else {
                let _ = writeln!(head_src, "let line_{line_no:04} = \"{padding}\";");
            }
        }
    }
    fs::write(repo.join("src/big.rs"), &base_src)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(repo.join("src/big.rs"), &head_src)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "20 scattered edits"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let (diff, _, _) = gather_snapshot_via_engine(repo, &base_sha, &head_sha)?;
    let file = diff
        .diff
        .files
        .first()
        .ok_or("expected one diff file for src/big.rs")?;
    assert_eq!(file.hunks.len(), 20);
    let first_hunk = file.hunks.first().ok_or("expected first hunk")?;
    assert_eq!(first_hunk.new_line_range(), Some((12, 18)));
    assert!(
        first_hunk
            .lines
            .iter()
            .any(|l| l.kind == DiffLineKind::Context && l.new_line == Some(12))
    );
    assert!(
        first_hunk
            .lines
            .iter()
            .all(|l| l.new_line != Some(11) && l.new_line != Some(19))
    );
    Ok(())
}

#[test]
fn file_history_names_the_merged_pull_requests_behind_changed_files() -> TestResult {
    let repo_dir = TempDir::new("plugin-git-history")?;
    let repo = repo_dir.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;
    fs::write(repo.join("select.ts"), "export const all = false;\n")?;
    fs::write(repo.join("bun.lock"), "lock 1\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "init"])?;

    run_git(repo, &["checkout", "-q", "-b", "feature"])?;
    fs::write(repo.join("select.ts"), "export const all = true;\n")?;
    fs::write(repo.join("bun.lock"), "lock 2\n")?;
    run_git(repo, &["commit", "-q", "-am", "select every story"])?;
    run_git(repo, &["checkout", "-q", "main"])?;
    run_git(
        repo,
        &[
            "merge",
            "-q",
            "--no-ff",
            "feature",
            "-m",
            "Merge pull request #12 from org/feature",
            "-m",
            "feat(search): rank results by date",
        ],
    )?;
    let base = git_rev_parse(repo, "HEAD")?;
    fs::write(repo.join("select.ts"), "export const all = 1;\n")?;
    fs::write(repo.join("bun.lock"), "lock 3\n")?;
    run_git(repo, &["commit", "-q", "-am", "head"])?;
    let head = git_rev_parse(repo, "HEAD")?;

    let history = gather_file_history(repo, &base, &head);
    let section = render_file_history_section(&history).ok_or("expected a history section")?;
    let titled = history
        .entries
        .iter()
        .find(|e| e.pr_number == Some(12))
        .ok_or("expected the merge of #12")?;
    assert_eq!(titled.title, "feat(search): rank results by date");
    assert_eq!(titled.files, vec!["select.ts".to_owned()]);
    assert!(
        section
            .body
            .contains("- #12 feat(search): rank results by date")
    );
    assert!(!section.body.contains("bun.lock"));
    Ok(())
}

#[test]
fn regression_surface_names_strict_schema_outside_importer_and_weakened_test() -> TestResult {
    let repo_dir = TempDir::new("plugin-git-regression")?;
    let repo = repo_dir.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;
    fs::create_dir_all(repo.join("src"))?;
    fs::write(
        repo.join("src/prefs.ts"),
        "export const Prefs = type({\n  \"+\": \"reject\",\n  theme: \"string\",\n});\n",
    )?;
    fs::write(
        repo.join("src/load.ts"),
        "import { Prefs } from './prefs';\nexport const load = (v: unknown) => Prefs(v);\n",
    )?;
    fs::write(
        repo.join("src/prefs.test.ts"),
        "it('reads', () => {\n  expect(load({ theme: 'x' })).toEqual({ theme: 'x' });\n});\n",
    )?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base = git_rev_parse(repo, "HEAD")?;
    fs::write(
        repo.join("src/prefs.ts"),
        "export const Prefs = type({\n  \"+\": \"reject\",\n  theme: \"string\",\n  \"notifications?\": \"boolean\",\n});\n",
    )?;
    fs::write(repo.join("src/prefs.test.ts"), "it('reads', () => {});\n")?;
    run_git(repo, &["commit", "-q", "-am", "add notifications"])?;
    let head = git_rev_parse(repo, "HEAD")?;

    let diff = git_diff_parsed(repo, &base, &head)?;
    let surface = gather_regression_surface(repo, &base, &head, &diff);
    let body = render_regression_section(&surface)
        .ok_or("expected a regression section")?
        .body;
    assert!(
        body.contains("- src/prefs.ts: strict objects at lines 2"),
        "{body}"
    );
    assert!(body.contains("- src/prefs.ts <- src/load.ts"), "{body}");
    assert!(
        body.contains("- src/prefs.test.ts: 1 check lines removed, 0 added"),
        "{body}"
    );
    Ok(())
}

#[test]
fn regression_surface_names_a_stale_copy_and_the_pull_request_it_undoes() -> TestResult {
    let repo_dir = TempDir::new("plugin-git-stale-copy")?;
    let repo = repo_dir.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;
    let old_gate = "export const minLength = 10;\n";
    fs::write(repo.join("gate.ts"), old_gate)?;
    fs::write(repo.join("notes.md"), "one\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;

    // PR #34 lowers the gate and merges with a merge commit.
    run_git(repo, &["checkout", "-q", "-b", "fix/gate"])?;
    fs::write(repo.join("gate.ts"), "export const minLength = 1;\n")?;
    run_git(repo, &["commit", "-q", "-am", "accept a short name"])?;
    run_git(repo, &["checkout", "-q", "main"])?;
    run_git(
        repo,
        &[
            "merge",
            "-q",
            "--no-ff",
            "fix/gate",
            "-m",
            "Merge pull request #34 from org/fix/gate\n\nAccept a short name",
        ],
    )?;
    let base = git_rev_parse(repo, "HEAD")?;

    // A later branch rewrites the file from a copy taken before #34, and edits another file.
    run_git(repo, &["checkout", "-q", "-b", "feat/home"])?;
    fs::write(repo.join("gate.ts"), old_gate)?;
    fs::write(repo.join("notes.md"), "one\ntwo\n")?;
    run_git(repo, &["commit", "-q", "-am", "home view"])?;
    let head = git_rev_parse(repo, "HEAD")?;

    let diff = git_diff_parsed(repo, &base, &head)?;
    let surface = gather_regression_surface(repo, &base, &head, &diff);
    let body = render_regression_section(&surface)
        .ok_or("expected a regression section")?
        .body;
    assert!(
        body.contains("- gate.ts: same as at ")
            && body.contains("undoes #34 (Accept a short name)"),
        "{body}"
    );
    assert!(!body.contains("notes.md"), "{body}");
    Ok(())
}

fn commit_as(repo: &Path, name: &str, email: &str, message: &str) -> TestResult {
    let (name, email) = (format!("user.name={name}"), format!("user.email={email}"));
    run_git(
        repo,
        &["-c", &name, "-c", &email, "commit", "-q", "-am", message],
    )
}

#[test]
fn decision_sections_state_reach_size_risk_and_who_knows_the_files() -> TestResult {
    let repo_dir = TempDir::new("plugin-git-decision")?;
    let repo = repo_dir.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;
    fs::create_dir_all(repo.join("src"))?;
    let target = |step: usize| {
        format!("export const env = {{\n  CLAUDE_CODE_TMPDIR: home,\n  STEP: {step},\n}};\n")
    };
    let session = |step: usize| {
        format!("import {{ env }} from './target';\nexport const s = [env, {step}];\n")
    };
    fs::write(repo.join("src/target.ts"), target(0))?;
    fs::write(repo.join("src/session.ts"), session(0))?;
    fs::write(
        repo.join("src/target.test.ts"),
        "expect(env).toBeDefined();\n",
    )?;
    run_git(repo, &["add", "."])?;
    commit_as(
        repo,
        "Sam",
        "sam@example.com",
        "feat: add the sandbox target",
    )?;
    // Sam changes the target and the session together four more times; three are fixes.
    for (step, title) in [
        "feat: pass the step to the session",
        "fix: restore the linux sandbox",
        "fix: harden the sandbox tmpdir",
        "fix: keep the session in step",
    ]
    .into_iter()
    .enumerate()
    {
        fs::write(repo.join("src/target.ts"), target(step + 1))?;
        fs::write(repo.join("src/session.ts"), session(step + 1))?;
        commit_as(repo, "Sam", "sam@example.com", title)?;
    }
    let base = git_rev_parse(repo, "HEAD")?;
    // Dana edits the target alone: one name goes, one platform test comes.
    fs::write(
        repo.join("src/target.ts"),
        "export const env = {\n  STEP: process.platform === \"linux\" ? 5 : 4,\n};\n",
    )?;
    commit_as(
        repo,
        "Dana",
        "dana@example.com",
        "fix: start the runner in its own folder",
    )?;
    let head = git_rev_parse(repo, "HEAD")?;

    let (_, _, sections) = gather_snapshot_via_engine(repo, &base, &head)?;
    let body = |heading: &str| {
        sections
            .iter()
            .find(|s| s.heading == heading)
            .map(|s| s.body.as_str())
            .ok_or_else(|| format!("missing section {heading}"))
    };

    for (heading, facts) in [
        (
            "Blast Radius",
            vec![
                "- src/target.ts: `CLAUDE_CODE_TMPDIR`",
                "- src/target.ts: linux",
                "- src/session.ts changed with src/target.ts in 4 of its 4 commits",
                "Imports: 1 unchanged file (src 1) import 1 of the 1 changed source file checked.",
            ],
        ),
        (
            "Size and Fit",
            vec![
                "Size: +1/-2 in 1 file, lock files left out.",
                "Larger than 0 of the last 4 changes merged before it",
            ],
        ),
        (
            "Change Risk",
            vec![
                "- src/target.ts: 3 fixes in 4 commits",
                "fix: keep the session in step",
            ],
        ),
        ("Review Routing", vec!["- Sam: 4 commits, the latest on "]),
    ] {
        let text = body(heading)?;
        for fact in facts {
            assert!(text.contains(fact), "missing `{fact}` in:\n{text}");
        }
    }
    Ok(())
}
