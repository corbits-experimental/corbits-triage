use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use plugin_dep_delta::{
    DepChange, DepChangeKind, DepDeltaArtifact, DepDeltaGatherer, DepDeltaPluginPack, PLUGIN_ID,
    RuntimePin, extract_dep_deltas, extract_runtime_pins,
};
use triage_git::CodePrDomain;
use triage_git::diff::parse_unified_diff;
use triage_git::domain::{PrEvent, PrReviewContext, PrTrigger};
use triage_git::git::git_rev_parse;
use triage_proto::artifact::{
    ArtifactReader, ArtifactSpec as _, Audience, ContextScope, ContextSection,
};
use triage_proto::builtin::cache::InMemoryGatherCache;
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, GateMode, Policy, PolicySnapshot};
use triage_proto::hooks::StageError;
use triage_proto::keys::{
    ArtifactKey, KeyError, PluginId, PluginVersion, RevisionKey, RunId, SubjectKey,
};
use triage_proto::registry::PluginRegistry;
use triage_proto::stages::{Analyzer, EventRouter, ReviewPlan, RouteCommand, RouteOutput, RunMeta};
use triage_runtime::Review as _;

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
        match trigger {
            PrTrigger::PrOpened(ev) | PrTrigger::PrSynchronized(ev) => Ok(RouteOutput {
                commands: vec![RouteCommand::RunReview(ReviewPlan {
                    run_id: ev.run_id.clone(),
                    subject: SubjectKey::parse(format!("github:{}#{}", ev.repo, ev.pr_number))?,
                    revision: ev.head_sha.clone(),
                    review: ev.context.clone(),
                })],
            }),
            _ => Ok(RouteOutput {
                commands: vec![RouteCommand::Ignore {
                    reason: "unsupported trigger in test".to_owned(),
                }],
            }),
        }
    }
}

type ObservedDepDelta = Arc<Mutex<Option<(DepDeltaArtifact, Vec<ContextSection>)>>>;

struct LeanDepObserver {
    id: PluginId,
    version: PluginVersion,
    observed: ObservedDepDelta,
}

impl LeanDepObserver {
    fn new(observed: ObservedDepDelta) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("test.lean-dep-observer")?,
            version: PluginVersion::parse("0.1.0")?,
            observed,
        })
    }
}

impl Analyzer<CodePrDomain> for LeanDepObserver {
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
        ContextScope::LeanOnly
    }

    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError> {
        Ok(vec![DepDeltaArtifact::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let record = artifacts.get_required::<DepDeltaArtifact>()?;
        let sections = artifacts.context_sections_for(Audience::Lean);
        *self
            .observed
            .lock()
            .map_err(|_| StageError::execution("analyze", "observed mutex poisoned"))? =
            Some((record.payload, sections));
        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings: Vec::new(),
            ruled_out: Vec::new(),
            notes: Vec::new(),
            skipped: false,
            incomplete: None,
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

fn make_trigger(
    run_id: &str,
    repo_root: &Path,
    base_sha: &str,
    head_sha: &str,
) -> Result<PrTrigger, KeyError> {
    Ok(PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse(run_id)?,
        repo: "acme/deps".to_owned(),
        pr_number: 7,
        head_sha: RevisionKey::parse(head_sha)?,
        author: "alice".to_owned(),
        context: PrReviewContext {
            repo_root: repo_root.to_path_buf(),
            base_ref: base_sha.to_owned(),
            head_ref: head_sha.to_owned(),
            pr_title: "Bump runtime deps".to_owned(),
            pr_body: String::new(),
            linked_docs: Vec::new(),
            changed_paths_override: None,
            review_round: 1,
        },
    })))
}

const SAMPLE_MANIFEST_DIFF: &str = "\
diff --git a/package.json b/package.json
--- a/package.json
+++ b/package.json
@@ -1,7 +1,7 @@
 {
   \"name\": \"web-app\",
-  \"version\": \"1.0.0\",
+  \"version\": \"2.0.0\",
   \"dependencies\": {
-    \"axios\": \"^1.2.0\",
-    \"left-pad\": \"1.3.0\",
+    \"axios\": \"^2.0.0\",
+    \"zod\": \"^3.23.0\"
   }
 }
diff --git a/Cargo.toml b/Cargo.toml
--- a/Cargo.toml
+++ b/Cargo.toml
@@ -1,6 +1,6 @@
 [package]
 name = \"svc\"
-version = \"0.1.0\"
+version = \"0.2.0\"
 [dependencies]
-serde = { version = \"0.9\", features = [\"derive\"] }
+serde = { version = \"1.0\", features = [\"derive\"] }
+tokio = \"1.38.0\"
diff --git a/requirements.txt b/requirements.txt
--- a/requirements.txt
+++ b/requirements.txt
@@ -1,3 +1,3 @@
-requests==2.31.0
-legacy-sdk==0.4.1
+requests==2.32.3
+pydantic>=2.7.0
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1,3 +1,3 @@
 dependencies = [
-  \"httpx>=0.27.0\",
+  \"httpx>=1.0.0\",
 ]
diff --git a/go.mod b/go.mod
--- a/go.mod
+++ b/go.mod
@@ -3,3 +3,3 @@
 require (
-	github.com/gin-gonic/gin v1.9.1
+	github.com/gin-gonic/gin v2.0.0
 )
diff --git a/Gemfile b/Gemfile
--- a/Gemfile
+++ b/Gemfile
@@ -1,2 +1,2 @@
-gem 'rails', '~> 7.1.0'
+gem 'rails', '~> 8.0.0'
diff --git a/pom.xml b/pom.xml
--- a/pom.xml
+++ b/pom.xml
@@ -1,4 +1,4 @@
 <dependency>
   <artifactId>guava</artifactId>
-  <version>32.1.3-jre</version>
+  <version>33.0.0-jre</version>
 </dependency>
diff --git a/src/main.rs b/src/main.rs
--- a/src/main.rs
+++ b/src/main.rs
@@ -1,1 +1,1 @@
-fn main() {}
+fn main() { println!(\"ok\"); }
";

struct ExpectedDep {
    eco: &'static str,
    path: &'static str,
    name: &'static str,
    old_v: Option<&'static str>,
    new_v: Option<&'static str>,
    kind: DepChangeKind,
    major: bool,
}

impl ExpectedDep {
    const fn new(
        eco: &'static str,
        path: &'static str,
        name: &'static str,
        old_v: Option<&'static str>,
        new_v: Option<&'static str>,
        kind: DepChangeKind,
        major: bool,
    ) -> Self {
        Self {
            eco,
            path,
            name,
            old_v,
            new_v,
            kind,
            major,
        }
    }

    fn to_change(&self) -> DepChange {
        DepChange {
            ecosystem: self.eco.to_owned(),
            manifest_path: self.path.to_owned(),
            name: self.name.to_owned(),
            old_version: self.old_v.map(str::to_owned),
            new_version: self.new_v.map(str::to_owned),
            kind: self.kind,
            major_bump: self.major,
        }
    }
}

const EXPECTED_DEPS: &[ExpectedDep] = &[
    ExpectedDep::new(
        "npm",
        "package.json",
        "axios",
        Some("^1.2.0"),
        Some("^2.0.0"),
        DepChangeKind::Updated,
        true,
    ),
    ExpectedDep::new(
        "npm",
        "package.json",
        "left-pad",
        Some("1.3.0"),
        None,
        DepChangeKind::Removed,
        false,
    ),
    ExpectedDep::new(
        "npm",
        "package.json",
        "zod",
        None,
        Some("^3.23.0"),
        DepChangeKind::Added,
        false,
    ),
    ExpectedDep::new(
        "cargo",
        "Cargo.toml",
        "serde",
        Some("0.9"),
        Some("1.0"),
        DepChangeKind::Updated,
        true,
    ),
    ExpectedDep::new(
        "cargo",
        "Cargo.toml",
        "tokio",
        None,
        Some("1.38.0"),
        DepChangeKind::Added,
        false,
    ),
    ExpectedDep::new(
        "pip",
        "requirements.txt",
        "legacy-sdk",
        Some("==0.4.1"),
        None,
        DepChangeKind::Removed,
        false,
    ),
    ExpectedDep::new(
        "pip",
        "requirements.txt",
        "pydantic",
        None,
        Some(">=2.7.0"),
        DepChangeKind::Added,
        false,
    ),
    ExpectedDep::new(
        "pip",
        "requirements.txt",
        "requests",
        Some("==2.31.0"),
        Some("==2.32.3"),
        DepChangeKind::Updated,
        false,
    ),
    ExpectedDep::new(
        "pip",
        "pyproject.toml",
        "httpx",
        Some(">=0.27.0"),
        Some(">=1.0.0"),
        DepChangeKind::Updated,
        true,
    ),
    ExpectedDep::new(
        "go",
        "go.mod",
        "github.com/gin-gonic/gin",
        Some("v1.9.1"),
        Some("v2.0.0"),
        DepChangeKind::Updated,
        true,
    ),
    ExpectedDep::new(
        "bundler",
        "Gemfile",
        "rails",
        Some("~> 7.1.0"),
        Some("~> 8.0.0"),
        DepChangeKind::Updated,
        true,
    ),
    ExpectedDep::new(
        "maven",
        "pom.xml",
        "guava",
        Some("32.1.3-jre"),
        Some("33.0.0-jre"),
        DepChangeKind::Updated,
        true,
    ),
];

#[test]
fn parses_manifest_diff_hunks_and_detects_major_bumps() {
    let changes = extract_dep_deltas(&parse_unified_diff(SAMPLE_MANIFEST_DIFF));
    let expected: Vec<DepChange> = EXPECTED_DEPS.iter().map(ExpectedDep::to_change).collect();
    assert_eq!(changes, expected);
}

#[test]
fn engine_end_to_end_lean_scope_markdown_and_gather_cache_hit() -> TestResult {
    let tmp = TempDir::new("plugin-dep-delta-e2e")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(
        repo.join("package.json"),
        "{\n  \"name\": \"demo\",\n  \"dependencies\": {\n    \"react\": \"^18.2.0\"\n  }\n}\n",
    )?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(
        repo.join("package.json"),
        "{\n  \"name\": \"demo\",\n  \"dependencies\": {\n    \"react\": \"^19.0.0\",\n    \"zod\": \"^3.23.0\"\n  }\n}\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "upgrade react and add zod"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let observed = Arc::new(Mutex::new(None));
    let cache = InMemoryGatherCache::new();
    let mut engine = PluginRegistry::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(DepDeltaPluginPack::new())?;
    engine.add_analyzer(LeanDepObserver::new(Arc::clone(&observed))?);
    engine.set_gather_cache(cache.clone());

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);

    // Run 1: cache miss, Lean artifact produced and consumed by LeanOnly analyzer.
    let dispatch1 =
        engine.handle_trigger(make_trigger("run-1", repo, &base_sha, &head_sha)?, &policy)?;
    let report1 = dispatch1.reviews.first().ok_or("missing review report 1")?;
    assert_eq!(report1.artifacts.len(), 1);
    let meta = report1.artifacts.first().ok_or("missing artifact meta")?;
    assert_eq!(meta.key, DepDeltaArtifact::key()?);
    assert_eq!(meta.key.as_str(), "triage.dep_delta/git.dep_delta");
    assert_eq!(meta.audience, Audience::Lean);
    assert_eq!(meta.producer_plugin.as_str(), PLUGIN_ID);

    let call1 = report1
        .gather
        .calls
        .first()
        .ok_or("missing gather call 1")?;
    assert!(!call1.from_cache);

    let (artifact, sections1) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("LeanOnly analyzer should have observed DepDeltaArtifact")?;
    assert_eq!(artifact.changes.len(), 2);
    assert_eq!(sections1.len(), 1);
    let sec1 = sections1.first().ok_or("missing dep delta section")?;
    assert_eq!(sec1.heading, "Dependency Deltas");
    assert!(!sec1.body.starts_with("## "));
    assert!(sec1.body.contains("| npm | package.json | react |"));

    let md = artifact.render_markdown();
    assert!(md.contains("| Ecosystem | Manifest | Package | Change | Old | New | Major |"));
    assert!(md.contains("| npm | package.json | react | updated | ^18.2.0 | ^19.0.0 | yes |"));
    assert!(md.contains("| npm | package.json | zod | added | - | ^3.23.0 | no |"));

    // Run 2: identical base/head hits Gather cache cleanly and preserves ContextSection.
    let dispatch2 =
        engine.handle_trigger(make_trigger("run-2", repo, &base_sha, &head_sha)?, &policy)?;
    let report2 = dispatch2.reviews.first().ok_or("missing review report 2")?;
    let call2 = report2
        .gather
        .calls
        .first()
        .ok_or("missing gather call 2")?;
    assert!(call2.from_cache);
    let (_, sections2) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing cached observation")?;
    assert_eq!(sections2, sections1);

    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.writes(), 1);
    assert_eq!(cache.hits(), 1);
    Ok(())
}

#[test]
fn dep_delta_artifact_codec_round_trip() -> TestResult {
    let artifact = DepDeltaArtifact {
        changes: vec![
            DepChange {
                ecosystem: "npm".to_owned(),
                manifest_path: "apps/web/package.json".to_owned(),
                name: "@types/node".to_owned(),
                old_version: Some("^20.11.0".to_owned()),
                new_version: Some("^22.0.0".to_owned()),
                kind: DepChangeKind::Updated,
                major_bump: true,
            },
            DepChange {
                ecosystem: "bundler".to_owned(),
                manifest_path: "Gemfile".to_owned(),
                name: "puma".to_owned(),
                old_version: None,
                new_version: None,
                kind: DepChangeKind::Added,
                major_bump: false,
            },
            DepChange {
                ecosystem: "maven".to_owned(),
                manifest_path: "pom.xml".to_owned(),
                name: "guava".to_owned(),
                old_version: Some("32.1.3-jre".to_owned()),
                new_version: None,
                kind: DepChangeKind::Removed,
                major_bump: false,
            },
        ],
        runtimes: vec![RuntimePin {
            ecosystem: "python".to_owned(),
            version: "3.13.1".to_owned(),
            source: ".python-version".to_owned(),
            host_version: Some("3.9.6".to_owned()),
        }],
    };

    let bytes = serde_json::to_vec(&artifact)?;
    let decoded: DepDeltaArtifact = serde_json::from_slice(&bytes)?;
    assert_eq!(decoded, artifact);

    assert!(serde_json::from_str::<DepChangeKind>("\"Unknown\"").is_err());
    Ok(())
}

#[test]
fn handles_inline_comma_versions_pom_hunk_isolation_and_npm_aliases() {
    let raw = "\
diff --git a/Cargo.toml b/Cargo.toml
--- a/Cargo.toml
+++ b/Cargo.toml
@@ -1,2 +1,2 @@
-serde = { version = \">=0.0, <1.0\", features = [\"derive\"] }
+serde = { version = \">=2.0, <3.0\", features = [\"derive\"] }
diff --git a/pom.xml b/pom.xml
--- a/pom.xml
+++ b/pom.xml
@@ -10,4 +10,4 @@
 <dependency>
 <artifactId>alpha</artifactId>
-  <scope>compile</scope>
+  <scope>runtime</scope>
@@ -80,3 +80,3 @@
 <classifier>jdk15</classifier>
-  <version>1.0.0</version>
+  <version>2.0.0</version>
 </dependency>
diff --git a/package.json b/package.json
--- a/package.json
+++ b/package.json
@@ -1,4 +1,4 @@
 {
-  \"alias-a\": \"npm:lodash@^1.2.3\",
-  \"alias-b\": \"npm:@scope/pkg@^1.0.0\",
+  \"alias-a\": \"npm:lodash@^2.0.0\",
+  \"alias-b\": \"npm:@scope/pkg@^3.0.0\",
 }
";
    let changes = extract_dep_deltas(&parse_unified_diff(raw));
    assert_eq!(
        changes,
        vec![
            DepChange {
                ecosystem: "cargo".to_owned(),
                manifest_path: "Cargo.toml".to_owned(),
                name: "serde".to_owned(),
                old_version: Some(">=0.0, <1.0".to_owned()),
                new_version: Some(">=2.0, <3.0".to_owned()),
                kind: DepChangeKind::Updated,
                major_bump: true,
            },
            DepChange {
                ecosystem: "npm".to_owned(),
                manifest_path: "package.json".to_owned(),
                name: "alias-a".to_owned(),
                old_version: Some("npm:lodash@^1.2.3".to_owned()),
                new_version: Some("npm:lodash@^2.0.0".to_owned()),
                kind: DepChangeKind::Updated,
                major_bump: true,
            },
            DepChange {
                ecosystem: "npm".to_owned(),
                manifest_path: "package.json".to_owned(),
                name: "alias-b".to_owned(),
                old_version: Some("npm:@scope/pkg@^1.0.0".to_owned()),
                new_version: Some("npm:@scope/pkg@^3.0.0".to_owned()),
                kind: DepChangeKind::Updated,
                major_bump: true,
            },
        ]
    );
}

#[test]
fn parses_root_runtime_and_toolchain_pins() {
    let pin = |eco: &str, ver: &str, src: &str| RuntimePin {
        ecosystem: eco.to_owned(),
        version: ver.to_owned(),
        source: src.to_owned(),
        host_version: None,
    };

    // `.python-version` takes precedence over `pyproject.toml` when both exist.
    let both_py = extract_runtime_pins(&[
        (
            "pyproject.toml",
            "[project]\nrequires-python = \">=3.13\"\n",
        ),
        (".python-version", "\n# pinned\n3.13.1\n"),
    ]);
    assert_eq!(both_py, vec![pin("python", "3.13.1", ".python-version")]);

    // `pyproject.toml` alone extracts `requires-python` (and falls back to `python_version`).
    let pyproj = extract_runtime_pins(&[(
        "pyproject.toml",
        "[project]\nname = \"app\"\nrequires-python = \">=3.13\"\n",
    )]);
    assert_eq!(pyproj, vec![pin("python", ">=3.13", "pyproject.toml")]);

    // Multi-ecosystem root manifests.
    let multi = extract_runtime_pins(&[
        (
            "package.json",
            r#"{"engines":{"node":">=22.0.0"},"packageManager":"bun@1.1.38+sha256.abc"}"#,
        ),
        ("go.mod", "module example.com/svc\n\ngo 1.23.4 // min\n"),
        (
            "Cargo.toml",
            "[workspace.package]\nrust-version = \"1.91\"\nedition = \"2024\"\n",
        ),
        (
            "Gemfile.lock",
            "GEM\n  specs:\n    rails (8.0.1)\n      activesupport (= 8.0.1)\n    rspec (3.13.0)\n\nRUBY VERSION\n   ruby 3.3.4p94\n",
        ),
    ]);
    assert_eq!(
        multi,
        vec![
            pin("node", ">=22.0.0", "package.json"),
            pin("bun", "1.1.38", "package.json"),
            pin("ruby", "3.3.4p94", "Gemfile.lock"),
            pin("rails", "8.0.1", "Gemfile.lock"),
            pin("rspec", "3.13.0", "Gemfile.lock"),
            pin("go", "1.23.4", "go.mod"),
            pin("rust", "1.91 (edition 2024)", "Cargo.toml"),
        ]
    );
}

#[test]
fn render_markdown_body_warns_only_on_host_sandbox_mismatch() -> TestResult {
    let artifact = DepDeltaArtifact {
        changes: Vec::new(),
        runtimes: vec![
            RuntimePin {
                ecosystem: "python".to_owned(),
                version: "3.13.1".to_owned(),
                source: ".python-version".to_owned(),
                host_version: Some("3.9.6".to_owned()),
            },
            RuntimePin {
                ecosystem: "go".to_owned(),
                version: "1.23.4".to_owned(),
                source: "go.mod".to_owned(),
                host_version: Some("1.23.4".to_owned()),
            },
            RuntimePin {
                ecosystem: "rust".to_owned(),
                version: "1.91 (edition 2024)".to_owned(),
                source: "Cargo.toml".to_owned(),
                host_version: None,
            },
        ],
    };

    let body = artifact.render_markdown_body();
    let py_line = body
        .lines()
        .find(|l| l.starts_with("- python:"))
        .ok_or("missing python line")?;
    let go_line = body
        .lines()
        .find(|l| l.starts_with("- go:"))
        .ok_or("missing go line")?;
    let rust_line = body
        .lines()
        .find(|l| l.starts_with("- rust:"))
        .ok_or("missing rust line")?;
    assert!(
        py_line.contains("3.13.1")
            && py_line.contains(".python-version")
            && py_line.contains("3.9.6")
    );
    assert_eq!(go_line, "- go: 1.23.4 (from go.mod)");
    assert_eq!(rust_line, "- rust: 1.91 (edition 2024) (from Cargo.toml)");
    Ok(())
}

#[test]
fn gather_emits_runtime_section_even_without_dependency_diff_changes() -> TestResult {
    let tmp = TempDir::new("plugin-dep-delta-runtimes")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(repo.join(".python-version"), "3.13.1\n")?;
    fs::write(repo.join("app.py"), "x = 1\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(repo.join("app.py"), "x = 2\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "touch non-manifest file"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = PluginRegistry::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(DepDeltaPluginPack::new())?;
    engine.add_analyzer(LeanDepObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);

    engine.handle_trigger(make_trigger("run-py", repo, &base_sha, &head_sha)?, &policy)?;
    let (artifact, sections) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("LeanOnly analyzer should have observed DepDeltaArtifact")?;

    assert_eq!(artifact.changes, Vec::new());
    assert_eq!(artifact.runtimes.len(), 1);
    let py = artifact.runtimes.first().ok_or("missing python runtime")?;
    assert_eq!(py.ecosystem, "python");
    assert_eq!(py.version, "3.13.1");
    assert_eq!(py.source, ".python-version");

    assert_eq!(sections.len(), 1);
    let sec = sections.first().ok_or("missing context section")?;
    assert_eq!(sec.heading, "Dependency Deltas");
    assert!(sec.body.contains("### Runtime & Toolchain Versions"));
    assert!(sec.body.contains("- python: 3.13.1 (from .python-version"));
    assert!(!sec.body.contains("| Ecosystem |"));
    Ok(())
}

#[test]
fn gather_reads_runtime_files_from_head_ref_git_blob_ignoring_working_tree_and_symlinks()
-> TestResult {
    let tmp = TempDir::new("plugin-dep-delta-git-blob")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(repo.join(".python-version"), "3.12.0\n")?;
    fs::write(repo.join("app.py"), "x = 1\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(repo.join(".python-version"), "3.13.2\n")?;
    fs::write(repo.join("app.py"), "x = 2\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "head"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    // Replace working-tree `.python-version` with a symlink to an external secret file
    // and add an uncommitted `.node-version` file that does not exist at `head_sha`.
    let secret_dir = TempDir::new("plugin-dep-delta-secret")?;
    let secret_file = secret_dir.path().join("outside-secret");
    fs::write(&secret_file, "9.9.9-secret\n")?;
    fs::remove_file(repo.join(".python-version"))?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(&secret_file, repo.join(".python-version"))?;
    #[cfg(not(unix))]
    fs::write(repo.join(".python-version"), "9.9.9-secret\n")?;
    fs::write(repo.join(".node-version"), "99.0.0\n")?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = PluginRegistry::<CodePrDomain>::minimal(TestPrRouter);
    let pack = DepDeltaPluginPack::new().with_probe_host_runtimes(false);
    assert!(!pack.probe_host_runtimes());
    engine.register_pack(pack)?;
    engine.add_analyzer(LeanDepObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);

    engine.handle_trigger(
        make_trigger("run-blob", repo, &base_sha, &head_sha)?,
        &policy,
    )?;
    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing DepDeltaArtifact")?;

    assert_eq!(
        artifact.runtimes,
        vec![RuntimePin {
            ecosystem: "python".to_owned(),
            version: "3.13.2".to_owned(),
            source: ".python-version".to_owned(),
            host_version: None,
        }]
    );
    Ok(())
}

#[test]
fn cache_input_hash_reflects_committed_runtime_files_and_probe_flag() -> TestResult {
    use triage_proto::stages::GatherPlugin as _;

    let tmp = TempDir::new("plugin-dep-delta-cache-hash")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(repo.join(".python-version"), "3.12.0\n")?;
    fs::write(repo.join("app.py"), "x = 1\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(repo.join(".python-version"), "3.13.2\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "bump python"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let make_meta = |head: &str| -> Result<RunMeta<CodePrDomain>, KeyError> {
        Ok(RunMeta {
            run_id: RunId::parse("run-hash")?,
            subject: SubjectKey::parse("github:acme/deps#7")?,
            revision: RevisionKey::parse(head)?,
            policy: Policy::<CodePrDomain>::new(GateMode::Active).snapshot(),
            review: PrReviewContext {
                repo_root: repo.to_path_buf(),
                base_ref: base_sha.clone(),
                head_ref: head.to_owned(),
                pr_title: "Check hash".to_owned(),
                pr_body: String::new(),
                linked_docs: Vec::new(),
                changed_paths_override: None,
                review_round: 1,
            },
        })
    };

    let no_probe = DepDeltaGatherer::new()?.with_probe_host_runtimes(false);
    let with_probe = DepDeltaGatherer::new()?.with_probe_host_runtimes(true);
    let hash_base = no_probe
        .cache_input_hash(&make_meta(&base_sha)?)
        .ok_or("missing base hash")?;
    let hash_head = no_probe
        .cache_input_hash(&make_meta(&head_sha)?)
        .ok_or("missing head hash")?;
    let hash_head_probed = with_probe
        .cache_input_hash(&make_meta(&head_sha)?)
        .ok_or("missing probed head hash")?;

    assert_ne!(hash_base, hash_head);
    assert_ne!(hash_head, hash_head_probed);

    // Dirty working-tree edits must not perturb the committed revision cache hash.
    fs::write(repo.join(".python-version"), "9.9.9-dirty\n")?;
    let hash_head_after_dirty = no_probe
        .cache_input_hash(&make_meta(&head_sha)?)
        .ok_or("missing head hash after dirty edit")?;
    assert_eq!(hash_head, hash_head_after_dirty);
    Ok(())
}
