use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use plugin_git::{
    GitContextGatherPlugin, GitGatherConfig, GitPluginPack, MechanicalRegressionsAnalyzer,
    RULE_LARGE_TEST_DELETION, RULE_REMOVED_EXPORT, RULE_REMOVED_GUARDRAIL, RULE_REMOVED_ROUTE,
    build_facts, build_mermaid_flowchart, detect_regressions, extract_changed_files,
};
use triage_git::CodePrDomain;
use triage_git::artifacts::{ChangedFileEntry, ChangedFilesArtifact};
use triage_git::diff::{
    DiffFile, DiffHunk, DiffLine, DiffLineKind, FileStatus, ParsedDiff, is_line_in_diff_hunks,
    parse_unified_diff,
};
use triage_git::domain::{LinkedDoc, PrEvent, PrReviewContext, PrTrigger};
use triage_git::git::{git_diff_parsed, git_rev_parse};
use triage_proto::artifact::{ArtifactSpec, ContextScope};
use triage_proto::builtin::cache::InMemoryGatherCache;
use triage_proto::domain::{GateMode, Policy, PolicySnapshot};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{RevisionKey, RunId, SubjectKey};
use triage_proto::stages::{EventRouter, ReviewPlan, RouteCommand, RouteOutput};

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

fn setup_regression_repo(repo: &Path) -> Result<(String, String), Box<dyn std::error::Error>> {
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    let api_src = repo.join("packages/api/src");
    let api_tests = repo.join("packages/api/tests");
    let migrations = repo.join("migrations");
    fs::create_dir_all(&api_src)?;
    fs::create_dir_all(&api_tests)?;
    fs::create_dir_all(&migrations)?;

    fs::write(
        api_src.join("routes.ts"),
        "\
export function legacyCheckout(id: string): boolean {
  return id.length > 0;
}

export function registerRoutes(app: any) {
  app.delete(\"/v1/legacy\", requireAuth, (req: any) => {
    try {
      return legacyCheckout(req.id);
    } catch (err) {
      return false;
    }
  });
  app.get(\"/v1/health\", () => \"ok\");
}
",
    )?;

    let mut base_test = String::new();
    for idx in 1..=36 {
        writeln!(
            base_test,
            "test(\"case {idx}\", () => {{ expect({idx}).toBe({idx}); }});"
        )?;
    }
    fs::write(api_tests.join("checkout.test.ts"), &base_test)?;
    fs::write(repo.join("Dockerfile"), "FROM node:20.11-alpine\n")?;

    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    // Head commit removes export, route, requireAuth + try/catch, and deletes 34 test lines.
    fs::write(
        api_src.join("routes.ts"),
        "\
export function registerRoutes(app: any) {
  app.get(\"/v1/health\", () => \"ok\");
}
",
    )?;
    fs::write(
        api_tests.join("checkout.test.ts"),
        "test(\"case 1\", () => { expect(1).toBe(1); });\ntest(\"case 2\", () => { expect(2).toBe(2); });\n",
    )?;
    fs::write(
        migrations.join("001_init.sql"),
        "CREATE TABLE sessions (id TEXT PRIMARY KEY);\n",
    )?;
    fs::write(repo.join("Dockerfile"), "FROM node:latest\n")?;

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
            pr_title: "Trim legacy checkout".to_owned(),
            pr_body: pr_body.to_owned(),
            linked_docs: vec![LinkedDoc {
                id: "ISSUE-101".to_owned(),
                title: "Checkout cleanup".to_owned(),
                source: "linear".to_owned(),
                content: "- Must not drop auth checks.\n- Wire `missingHandler` for fallback.\n"
                    .to_owned(),
            }],
            changed_paths_override: None,
        },
    })))
}

#[test]
fn real_git_repo_scanners_produce_diff_files_regressions_facts_and_flowchart() -> TestResult {
    let tmp = TempDir::new("plugin-git-scanners")?;
    let (base_sha, head_sha) = setup_regression_repo(tmp.path())?;

    let diff = git_diff_parsed(tmp.path(), &base_sha, &head_sha)?;
    let changed = extract_changed_files(&diff);
    assert_eq!(changed.files.len(), 4);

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

    let regressions = detect_regressions(&diff, None);
    let kinds: BTreeSet<&str> = regressions
        .signals
        .iter()
        .map(|sig| sig.kind.as_str())
        .collect();
    assert!(kinds.contains("removed-export"));
    assert!(kinds.contains("removed-route"));
    assert!(kinds.contains("removed-guardrail"));
    assert!(kinds.contains("large-test-deletion"));

    for signal in &regressions.signals {
        if let Some(anchor) = &signal.anchor {
            assert!(
                is_line_in_diff_hunks(&diff, anchor),
                "anchor {anchor:?} for signal {} must lie within diff hunks",
                signal.kind
            );
        }
    }

    let review = PrReviewContext {
        repo_root: tmp.path().to_path_buf(),
        base_ref: base_sha,
        head_ref: head_sha,
        pr_title: "Trim legacy checkout".to_owned(),
        pr_body: "Do not add parallel tables.\n![before](https://example.com/screen.png)\n"
            .to_owned(),
        linked_docs: vec![LinkedDoc {
            id: "ISSUE-101".to_owned(),
            title: "Checkout cleanup".to_owned(),
            source: "linear".to_owned(),
            content: "Must not drop auth checks. Ensure `missingHandler` stays wired.".to_owned(),
        }],
        changed_paths_override: None,
    };
    let facts = build_facts(&diff, &changed, &review, None, None);
    let fact_map: BTreeMap<&str, &str> = facts
        .facts
        .iter()
        .map(|fact| (fact.key.as_str(), fact.value.as_str()))
        .collect();
    assert_eq!(fact_map.get("files_changed"), Some(&"4"));
    assert_eq!(fact_map.get("touches_migrations"), Some(&"true"));
    assert_eq!(fact_map.get("visual_proof_images"), Some(&"1"));
    assert_eq!(fact_map.get("explicit_constraints_count"), Some(&"2"));
    assert_eq!(
        fact_map.get("missing_ticket_symbols"),
        Some(&"missingHandler")
    );
    assert_eq!(
        fact_map.get("unpinned_docker_images"),
        Some(&"Dockerfile:node:latest")
    );
    assert!(
        fact_map
            .get("removed_try_catch_files")
            .is_some_and(|val| val.contains("packages/api/src/routes.ts"))
    );

    let flowchart = build_mermaid_flowchart(&changed, None);
    assert_eq!(flowchart.title, "Change Map (4 files)");
    assert!(flowchart.mermaid.starts_with("flowchart LR\n"));
    assert!(flowchart.mermaid.contains("subgraph g0[\"migrations\"]"));
    assert!(flowchart.mermaid.contains("packages/api"));
    assert!(flowchart.mermaid.contains("src/routes.ts"));

    Ok(())
}

#[test]
fn engine_end_to_end_with_pack_and_gather_cache_hit() -> TestResult {
    let tmp = TempDir::new("plugin-git-engine")?;
    let (base_sha, head_sha) = setup_regression_repo(tmp.path())?;

    let cache_store = InMemoryGatherCache::new();
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(GitPluginPack::new())?;
    engine.set_gather_cache(cache_store.clone());

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let body = "Do not add parallel tables.";

    // First run populates the gather cache.
    let trigger1 = make_pr_trigger("run-1", tmp.path(), &base_sha, &head_sha, body)?;
    let report1 = engine.handle_trigger(trigger1, &policy)?;
    let review1 = report1
        .reviews
        .first()
        .ok_or("expected one review run report on run 1")?;

    assert_eq!(review1.artifacts.len(), 5);
    let gather_call1 = review1
        .gather
        .calls
        .first()
        .ok_or("expected one gather call on run 1")?;
    assert!(!gather_call1.from_cache);

    let emitted_rules: BTreeSet<&str> = review1
        .analyze
        .findings
        .iter()
        .map(|f| f.rule_id.as_str())
        .collect();
    assert!(emitted_rules.contains(RULE_REMOVED_EXPORT));
    assert!(emitted_rules.contains(RULE_REMOVED_ROUTE));
    assert!(emitted_rules.contains(RULE_REMOVED_GUARDRAIL));
    assert!(emitted_rules.contains(RULE_LARGE_TEST_DELETION));

    // Second run with identical inputs hits Gather cache and produces identical findings.
    let trigger2 = make_pr_trigger("run-2", tmp.path(), &base_sha, &head_sha, body)?;
    let report2 = engine.handle_trigger(trigger2, &policy)?;
    let review2 = report2
        .reviews
        .first()
        .ok_or("expected one review run report on run 2")?;
    let gather_call2 = review2
        .gather
        .calls
        .first()
        .ok_or("expected one gather call on run 2")?;
    assert!(gather_call2.from_cache);
    assert_eq!(review1.analyze.findings, review2.analyze.findings);

    assert_eq!(cache_store.misses(), 1);
    assert_eq!(cache_store.writes(), 1);
    assert_eq!(cache_store.hits(), 1);

    // Third run with changed PR body invalidates input hash and misses cache.
    let trigger3 = make_pr_trigger(
        "run-3",
        tmp.path(),
        &base_sha,
        &head_sha,
        "Updated PR description with new constraint: must not skip retries.",
    )?;
    let report3 = engine.handle_trigger(trigger3, &policy)?;
    let review3 = report3
        .reviews
        .first()
        .ok_or("expected one review run report on run 3")?;
    let gather_call3 = review3
        .gather
        .calls
        .first()
        .ok_or("expected one gather call on run 3")?;
    assert!(!gather_call3.from_cache);

    assert_eq!(cache_store.misses(), 2);
    assert_eq!(cache_store.writes(), 2);
    assert_eq!(cache_store.hits(), 1);

    Ok(())
}

#[test]
fn moved_export_across_files_is_not_flagged_and_individual_registration_works() -> TestResult {
    let raw_diff = "\
diff --git a/src/old_mod.ts b/src/old_mod.ts
--- a/src/old_mod.ts
+++ b/src/old_mod.ts
@@ -1,3 +1,1 @@
-export function movedFn() {
-  return 1;
-}
+// moved to new_mod.ts
diff --git a/src/new_mod.ts b/src/new_mod.ts
new file mode 100644
--- /dev/null
+++ b/src/new_mod.ts
@@ -0,0 +1,3 @@
+export function movedFn() {
+  return 1;
+}
";
    let parsed = parse_unified_diff(raw_diff);
    let regressions = detect_regressions(&parsed, None);
    assert!(
        regressions
            .signals
            .iter()
            .all(|sig| sig.kind != "removed-export"),
        "moved export should not emit removed-export signal: {:?}",
        regressions.signals
    );

    // Individual registration validates cleanly with LeanOnly scope.
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.add_gather_plugin(GitContextGatherPlugin::new()?);
    let analyzer = MechanicalRegressionsAnalyzer::new()?;
    assert_eq!(
        triage_proto::stages::Analyzer::context_scope(&analyzer),
        ContextScope::LeanOnly
    );
    assert_eq!(
        triage_proto::stages::Analyzer::requires(&analyzer)?,
        vec![triage_git::artifacts::RegressionsArtifact::key()?]
    );
    engine.add_analyzer(analyzer);
    engine.validate_configuration()?;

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
fn route_export_assertion_and_dockerfile_edge_cases() -> TestResult {
    let raw_diff = "\
diff --git a/src/service.ts b/src/service.ts
--- a/src/service.ts
+++ b/src/service.ts
@@ -1,4 +1,2 @@
-const val = map.get(\"key\");
-cache.delete(\"entry\");
-app.delete(\"/v1/items\", handler);
+const val = other();
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,3 +1,1 @@
-pub const FOO: usize = 1;
-pub const unsafe fn fast_hash(ptr: *const u8) -> u64 { 0 }
+// removed
diff --git a/tests/parser.test.ts b/tests/parser.test.ts
--- a/tests/parser.test.ts
+++ b/tests/parser.test.ts
@@ -1,5 +1,1 @@
-const parts = raw.split(\",\");
-client.init();
-bus.emit(\"ready\");
-tx.commit();
+const parts = [];
diff --git a/Dockerfile b/Dockerfile
--- a/Dockerfile
+++ b/Dockerfile
@@ -1,2 +1,2 @@
-FROM node:20.11-alpine
+FROM --platform=linux/amd64 node:20@sha256:0123456789abcdef
diff --git a/Dockerfile.dev b/Dockerfile.dev
--- a/Dockerfile.dev
+++ b/Dockerfile.dev
@@ -1,1 +1,1 @@
-FROM node:20.11-alpine
+FROM --platform=linux/amd64 node:latest
";
    let parsed = parse_unified_diff(raw_diff);
    let regressions = detect_regressions(&parsed, None);

    // P1-4: map.get("key") and cache.delete("entry") do not false-positive, while /v1/items does.
    let route_signals: Vec<&str> = regressions
        .signals
        .iter()
        .filter(|s| s.kind == "removed-route")
        .map(|s| s.detail.as_str())
        .collect();
    assert_eq!(route_signals.len(), 1);
    assert!(route_signals.iter().all(|d| d.contains("delete /v1/items")));
    assert!(route_signals.iter().all(|d| !d.contains("key")));
    assert!(route_signals.iter().all(|d| !d.contains("entry")));

    // P1-5: Rust pub const FOO and pub const unsafe fn fast_hash are both extracted.
    let export_detail = regressions
        .signals
        .iter()
        .find(|s| s.kind == "removed-export" && s.path == "src/lib.rs")
        .map(|s| s.detail.as_str())
        .ok_or("expected removed-export signal for src/lib.rs")?;
    assert!(export_detail.contains("FOO"));
    assert!(export_detail.contains("fast_hash"));

    // P1-6: .split(), .init(), .emit(), .commit() must never trigger removed-test-assertion.
    assert!(
        regressions
            .signals
            .iter()
            .all(|s| s.kind != "removed-test-assertion"),
        "non-assertion method calls must not match it(: {:?}",
        regressions.signals
    );

    // P1-9: FROM --platform=... inspects the image, not the flag.
    let changed = extract_changed_files(&parsed);
    let review = PrReviewContext {
        repo_root: PathBuf::from("."),
        base_ref: "base".to_owned(),
        head_ref: "head".to_owned(),
        pr_title: String::new(),
        pr_body: String::new(),
        linked_docs: Vec::new(),
        changed_paths_override: None,
    };
    let facts = build_facts(&parsed, &changed, &review, None, None);
    let docker_fact = facts
        .facts
        .iter()
        .find(|f| f.key == "unpinned_docker_images")
        .map(|f| f.value.as_str());
    assert_eq!(docker_fact, Some("Dockerfile.dev:node:latest"));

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

#[test]
fn unlimited_defaults_and_priority_preservation_under_cap() -> TestResult {
    // 40 deleted advisory files followed by 2 finding-emitting regressions.
    let mut raw_diff = String::new();
    for idx in 0..40 {
        writeln!(
            raw_diff,
            "diff --git a/old/file_{idx:02}.txt b/old/file_{idx:02}.txt\n\
             deleted file mode 100644\n\
             --- a/old/file_{idx:02}.txt\n\
             +++ /dev/null\n\
             @@ -1,1 +0,0 @@\n\
             -old line {idx}"
        )?;
    }
    raw_diff.push_str(
        "diff --git a/src/api.ts b/src/api.ts\n\
         --- a/src/api.ts\n\
         +++ b/src/api.ts\n\
         @@ -1,2 +1,1 @@\n\
         -export function criticalApi() {}\n\
         -app.post(\"/v1/charge\", handler);\n\
         +// trimmed\n",
    );
    let parsed = parse_unified_diff(&raw_diff);

    // Unlimited default (None) keeps all 40 deleted-file signals plus both finding signals.
    let unlimited = detect_regressions(&parsed, None);
    assert_eq!(unlimited.signals.len(), 42);

    // Under Some(3), finding-emitting signals are prioritized ahead of advisory signals.
    let capped = detect_regressions(&parsed, Some(3));
    assert_eq!(capped.signals.len(), 3);
    let capped_kinds: Vec<&str> = capped.signals.iter().map(|s| s.kind.as_str()).collect();
    assert_eq!(
        capped_kinds,
        vec!["removed-export", "removed-route", "deleted-file"]
    );

    // Facts unlimited defaults retain >10 constraints and >15 missing symbols, and honor Some(cap).
    let mut doc_content = String::new();
    for idx in 0..18 {
        writeln!(
            doc_content,
            "- Must not break constraint number {idx} covering `missingSymbol{idx}`."
        )?;
    }
    let review = PrReviewContext {
        repo_root: PathBuf::from("."),
        base_ref: "base".to_owned(),
        head_ref: "head".to_owned(),
        pr_title: String::new(),
        pr_body: String::new(),
        linked_docs: vec![LinkedDoc {
            id: "ISSUE-200".to_owned(),
            title: "Limits check".to_owned(),
            source: "linear".to_owned(),
            content: doc_content,
        }],
        changed_paths_override: None,
    };
    let changed = extract_changed_files(&parsed);
    let unlimited_facts = build_facts(&parsed, &changed, &review, None, None);
    let unlimited_map: BTreeMap<&str, &str> = unlimited_facts
        .facts
        .iter()
        .map(|f| (f.key.as_str(), f.value.as_str()))
        .collect();
    assert_eq!(unlimited_map.get("explicit_constraints_count"), Some(&"18"));
    let missing_all: Vec<&str> = unlimited_map
        .get("missing_ticket_symbols")
        .ok_or("expected missing_ticket_symbols")?
        .split(", ")
        .collect();
    assert_eq!(missing_all.len(), 18);

    let capped_facts = build_facts(&parsed, &changed, &review, Some(4), Some(5));
    let capped_map: BTreeMap<&str, &str> = capped_facts
        .facts
        .iter()
        .map(|f| (f.key.as_str(), f.value.as_str()))
        .collect();
    assert_eq!(capped_map.get("explicit_constraints_count"), Some(&"4"));
    let missing_capped: Vec<&str> = capped_map
        .get("missing_ticket_symbols")
        .ok_or("expected capped missing_ticket_symbols")?
        .split(", ")
        .collect();
    assert_eq!(missing_capped.len(), 5);

    Ok(())
}

#[test]
fn anchors_stay_within_new_path_and_hunk_range_and_cache_hashes_only_used_inputs() -> TestResult {
    // P1-8: pure-deletion hunk (new_count == 0) and out-of-range line numbers never emit invalid anchors.
    let synthetic = ParsedDiff {
        files: vec![DiffFile {
            old_path: Some("src/old.ts".to_owned()),
            new_path: Some("src/new.ts".to_owned()),
            status: FileStatus::Renamed,
            hunks: vec![DiffHunk {
                old_start: 1,
                old_count: 1,
                new_start: 1,
                new_count: 0,
                lines: vec![DiffLine {
                    kind: DiffLineKind::Deleted,
                    old_line: Some(1),
                    new_line: Some(99),
                    content: "export function gone() {}".to_owned(),
                }],
            }],
            additions: 0,
            deletions: 1,
        }],
    };
    let regressions = detect_regressions(&synthetic, None);
    assert_eq!(regressions.signals.len(), 1);
    assert!(regressions.signals.iter().all(|sig| {
        sig.anchor
            .as_ref()
            .is_none_or(|a| is_line_in_diff_hunks(&synthetic, a))
    }));

    // P1-7 + P0-3: unused fields hit cache; config limit changes miss cache; max_diff_bytes enforces cap.
    let tmp = TempDir::new("plugin-git-cache-config")?;
    let (base_sha, head_sha) = setup_regression_repo(tmp.path())?;

    let cache_store = InMemoryGatherCache::new();
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(GitPluginPack::new())?;
    engine.set_gather_cache(cache_store.clone());

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let trigger1 = make_pr_trigger("run-a", tmp.path(), &base_sha, &head_sha, "same body")?;
    let _ = engine.handle_trigger(trigger1, &policy)?;

    // Mutate only unused fields (pr_title, doc.title, doc.source, changed_paths_override): must still hit cache.
    let trigger2 = PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse("run-b")?,
        repo: "acme/payments".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse(&head_sha)?,
        author: "alice".to_owned(),
        context: PrReviewContext {
            repo_root: tmp.path().to_path_buf(),
            base_ref: base_sha.clone(),
            head_ref: head_sha.clone(),
            pr_title: "Completely different unused title".to_owned(),
            pr_body: "same body".to_owned(),
            linked_docs: vec![LinkedDoc {
                id: "ISSUE-101".to_owned(),
                title: "Different unused doc title".to_owned(),
                source: "jira".to_owned(),
                content: "- Must not drop auth checks.\n- Wire `missingHandler` for fallback.\n"
                    .to_owned(),
            }],
            changed_paths_override: Some(vec!["ignored.rs".to_owned()]),
        },
    }));
    let report2 = engine.handle_trigger(trigger2, &policy)?;
    let review2 = report2.reviews.first().ok_or("expected review 2")?;
    let call2 = review2
        .gather
        .calls
        .first()
        .ok_or("expected gather call 2")?;
    assert!(call2.from_cache);

    // Changing a config limit on GitPluginPack produces a distinct cache key and misses cache.
    let mut engine_capped = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    let capped_cfg = GitGatherConfig::new().with_max_signals(Some(2));
    engine_capped.register_pack(GitPluginPack::new().with_config(capped_cfg))?;
    engine_capped.set_gather_cache(cache_store);

    let trigger3 = make_pr_trigger("run-c", tmp.path(), &base_sha, &head_sha, "same body")?;
    let report3 = engine_capped.handle_trigger(trigger3, &policy)?;
    let review3 = report3.reviews.first().ok_or("expected review 3")?;
    let call3 = review3
        .gather
        .calls
        .first()
        .ok_or("expected gather call 3")?;
    assert!(!call3.from_cache);

    // Tiny max_diff_bytes fails cleanly in Gather instead of silently truncating.
    let mut engine_tiny_diff = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    let tiny_cfg = GitGatherConfig::new().with_max_diff_bytes(Some(16));
    engine_tiny_diff.register_pack(GitPluginPack::new().with_config(tiny_cfg))?;
    let trigger4 = make_pr_trigger("run-d", tmp.path(), &base_sha, &head_sha, "same body")?;
    let err = engine_tiny_diff.handle_trigger(trigger4, &policy);
    assert!(err.is_err(), "expected diff byte limit error");

    Ok(())
}
