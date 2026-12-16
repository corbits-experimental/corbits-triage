use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use plugin_code_graph::{
    CalleeDef, CallerEdge, CodeGraphArtifact, CodeGraphPluginPack, FileSymbolSummary, PLUGIN_ID,
    SymbolDef,
};
use triage_git::CodePrDomain;
use triage_git::domain::{PrEvent, PrReviewContext, PrTrigger};
use triage_git::git::git_rev_parse;
use triage_proto::artifact::{
    ArtifactReader, ArtifactSpec, Audience, ContextScope, ContextSection,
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

type ObservedCodeGraph = Arc<Mutex<Option<(CodeGraphArtifact, Vec<ContextSection>)>>>;

struct LeanGraphObserver {
    id: PluginId,
    version: PluginVersion,
    observed: ObservedCodeGraph,
}

impl LeanGraphObserver {
    fn new(observed: ObservedCodeGraph) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("test.lean-code-graph-observer")?,
            version: PluginVersion::parse("0.1.0")?,
            observed,
        })
    }
}

impl Analyzer<CodePrDomain> for LeanGraphObserver {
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
        Ok(vec![CodeGraphArtifact::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let record = artifacts.get_required::<CodeGraphArtifact>()?;
        let sections = artifacts.context_sections_for(Audience::Lean);
        let mut slot = self
            .observed
            .lock()
            .map_err(|_| StageError::execution("analyze", "observed mutex poisoned"))?;
        *slot = Some((record.payload, sections));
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

fn init_repo(repo: &Path) -> TestResult {
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;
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
        repo: "acme/app".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse(head_sha)?,
        author: "alice".to_owned(),
        context: PrReviewContext {
            repo_root: repo_root.to_path_buf(),
            base_ref: base_sha.to_owned(),
            head_ref: head_sha.to_owned(),
            pr_title: "Update tax calculator".to_owned(),
            pr_body: String::new(),
            linked_docs: Vec::new(),
            changed_paths_override: None,
            review_round: 1,
        },
    })))
}

#[cfg(feature = "lang-ts")]
fn setup_ts_pr_repo(repo: &Path) -> Result<(String, String), Box<dyn std::error::Error>> {
    init_repo(repo)?;
    fs::create_dir_all(repo.join("src"))?;
    fs::create_dir_all(repo.join("scripts"))?;
    fs::write(
        repo.join("src/tax.ts"),
        "import { roundCents } from './math';\n\n\
         export function calculateTax(amount: number): number {\n  return roundCents(amount * 0.08);\n}\n\n\
         export class TaxLedger {\n  recordEntry(total: number): void {}\n}\n",
    )?;
    fs::write(
        repo.join("src/checkout.ts"),
        "import { calculateTax, TaxLedger } from './tax';\n\n\
         export function finalizeOrder(subtotal: number): number {\n  const ledger = new TaxLedger();\n  const tax = calculateTax(subtotal);\n  ledger.recordEntry(tax);\n  return subtotal + tax;\n}\n",
    )?;
    // Unchanged Python file in the repo: Python grammar must NEVER be loaded.
    fs::write(
        repo.join("scripts/report.py"),
        "import os\n\ndef build_report():\n    return os.getcwd()\n",
    )?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(
        repo.join("src/tax.ts"),
        "import { roundCents } from './math';\n\n\
         export function calculateTax(amount: number, rate = 0.09): number {\n  return roundCents(amount * rate);\n}\n\n\
         export const formatTaxRate = (rate: number): string => `${rate * 100}%`;\n\n\
         export class TaxLedger {\n  recordEntry(total: number): void {}\n}\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "update tax calculation"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;
    Ok((base_sha, head_sha))
}

#[cfg(feature = "lang-ts")]
fn assert_ts_artifact(artifact: &CodeGraphArtifact) -> TestResult {
    assert_eq!(artifact.languages_loaded, vec!["typescript".to_owned()]);
    assert_eq!(artifact.files.len(), 1);
    let tax_file = artifact.files.first().ok_or("missing src/tax.ts summary")?;
    assert_eq!(tax_file.path, "src/tax.ts");
    assert_eq!(tax_file.language, "typescript");
    assert_eq!(tax_file.imports, vec!["./math".to_owned()]);

    let def_pairs: Vec<(&str, &str)> = tax_file
        .definitions
        .iter()
        .map(|d| (d.kind.as_str(), d.name.as_str()))
        .collect();
    assert!(def_pairs.contains(&("function", "calculateTax")));
    assert!(def_pairs.contains(&("function", "formatTaxRate")));
    assert!(def_pairs.contains(&("class", "TaxLedger")));
    assert!(def_pairs.contains(&("method", "recordEntry")));

    assert!(artifact.callers.iter().any(|c| {
        c.symbol == "calculateTax"
            && c.defined_in == "src/tax.ts"
            && c.caller_path == "src/checkout.ts"
            && c.caller_line == 1
            && c.snippet.contains("import { calculateTax")
    }));
    assert!(artifact.callers.iter().any(|c| {
        c.symbol == "calculateTax"
            && c.defined_in == "src/tax.ts"
            && c.caller_path == "src/checkout.ts"
            && c.caller_line == 5
            && c.snippet.contains("calculateTax(subtotal)")
    }));
    assert!(
        artifact
            .callers
            .iter()
            .all(|c| c.caller_path != "src/tax.ts")
    );

    let md = artifact.render_markdown();
    assert!(md.contains("## Code Graph"));
    assert!(md.contains("Languages loaded: typescript"));
    assert!(md.contains("src/tax.ts"));
    assert!(md.contains("calculateTax"));
    assert!(md.contains("src/checkout.ts"));
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn typescript_pr_lazy_loads_only_ts_finds_callers_renders_md_and_hits_cache() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-ts")?;
    let repo = tmp.path();
    let (base_sha, head_sha) = setup_ts_pr_repo(repo)?;

    let observed = Arc::new(Mutex::new(None));
    let cache = InMemoryGatherCache::new();
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    engine.set_gather_cache(cache.clone());

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let dispatch1 =
        engine.handle_trigger(make_trigger("run-1", repo, &base_sha, &head_sha)?, &policy)?;
    let report1 = dispatch1.reviews.first().ok_or("missing review report 1")?;
    let meta = report1.artifacts.first().ok_or("missing artifact meta")?;
    assert_eq!(meta.key, CodeGraphArtifact::key()?);
    assert_eq!(meta.key.as_str(), "triage.code_graph/git.code_graph");
    assert_eq!(meta.audience, Audience::Lean);
    assert_eq!(meta.producer_plugin.as_str(), PLUGIN_ID);
    assert!(
        !report1
            .gather
            .calls
            .first()
            .ok_or("missing call 1")?
            .from_cache
    );

    let (artifact, sections1) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("LeanOnly analyzer should have observed CodeGraphArtifact")?;
    assert_ts_artifact(&artifact)?;
    assert_eq!(sections1.len(), 1);
    let sec1 = sections1.first().ok_or("missing code graph section")?;
    assert_eq!(sec1.heading, "Code Graph");
    assert!(!sec1.body.starts_with("## "));
    assert!(sec1.body.contains("Languages loaded: typescript"));

    // Repeat run hits Gather cache cleanly and preserves ContextSection.
    let dispatch2 =
        engine.handle_trigger(make_trigger("run-2", repo, &base_sha, &head_sha)?, &policy)?;
    let call2 = dispatch2
        .reviews
        .first()
        .ok_or("missing report 2")?
        .gather
        .calls
        .first()
        .ok_or("missing call 2")?;
    assert!(call2.from_cache);
    let (_, sections2) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing cached observation")?;
    assert_eq!(sections2, sections1);
    assert_eq!((cache.misses(), cache.writes(), cache.hits()), (1, 1, 1));

    // Docs-only commit instantiates zero tree-sitter parsers and attaches no ContextSection.
    fs::write(repo.join("README.md"), "# Tax docs\n")?;
    run_git(repo, &["add", "README.md"])?;
    run_git(repo, &["commit", "-q", "-m", "docs only"])?;
    let docs_sha = git_rev_parse(repo, "HEAD")?;
    engine.handle_trigger(
        make_trigger("run-docs", repo, &head_sha, &docs_sha)?,
        &policy,
    )?;
    let (docs_artifact, docs_sections) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing docs-only CodeGraphArtifact")?;
    assert_eq!(docs_sections, Vec::<ContextSection>::new());
    assert_eq!(docs_artifact.languages_loaded, Vec::<String>::new());
    assert_eq!(docs_artifact.files, Vec::<FileSymbolSummary>::new());
    assert_eq!(docs_artifact.callers, Vec::<CallerEdge>::new());
    assert_eq!(
        docs_artifact.render_markdown(),
        "No supported source files changed."
    );

    assert_capped_code_graph(repo, &base_sha, &head_sha, &policy)
}

#[cfg(feature = "lang-ts")]
fn assert_capped_code_graph(
    repo: &Path,
    base_sha: &str,
    head_sha: &str,
    policy: &Policy<CodePrDomain>,
) -> TestResult {
    let capped_observed = Arc::new(Mutex::new(None));
    let mut capped_engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    let capped_pack = CodeGraphPluginPack::new()
        .with_max_callers(Some(1))
        .with_max_markdown_bytes(Some(180));
    assert_eq!(capped_pack.max_markdown_bytes(), Some(180));
    capped_engine.register_pack(capped_pack)?;
    capped_engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&capped_observed))?);
    capped_engine.handle_trigger(make_trigger("run-cap", repo, base_sha, head_sha)?, policy)?;
    let (capped, capped_sections) = capped_observed
        .lock()
        .map_err(|_| "capped mutex poisoned")?
        .clone()
        .ok_or("missing capped artifact")?;
    assert_eq!(capped.callers.len(), 1);
    let capped_sec = capped_sections
        .first()
        .ok_or("missing capped code graph section")?;
    assert!(capped_sec.body.len() <= 180);
    Ok(())
}

#[cfg(all(
    feature = "lang-ts",
    feature = "lang-py",
    feature = "lang-rust",
    feature = "lang-go",
    feature = "lang-java"
))]
fn write_polyglot_files(repo: &Path) -> TestResult {
    fs::write(
        repo.join("app.ts"),
        "import { z } from 'zod';\nexport interface Order { id: string }\nexport function placeOrder(o: Order) { return o.id; }\n",
    )?;
    fs::write(
        repo.join("worker.py"),
        "import json\nfrom typing import List\n\nclass JobRunner:\n    def execute_job(self, items: List[str]):\n        return json.dumps(items)\n\ndef schedule_batch():\n    pass\n",
    )?;
    fs::write(
        repo.join("engine.rs"),
        "use std::collections::BTreeMap;\n\npub struct Planner;\npub trait Executor { fn step(&self); }\nimpl Planner { pub fn compile_plan(&self) {} }\npub fn boot_engine() {}\n",
    )?;
    fs::write(
        repo.join("server.go"),
        "package server\n\nimport (\n\t\"context\"\n\t\"net/http\"\n)\n\ntype Handler struct{}\nfunc (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {}\nfunc StartServer(ctx context.Context) error { return nil }\n",
    )?;
    fs::write(
        repo.join("BillingService.java"),
        "import java.util.List;\n\npublic class BillingService {\n    public int computeInvoice(List<Integer> items) {\n        return items.size();\n    }\n}\n",
    )?;
    Ok(())
}

#[cfg(all(
    feature = "lang-ts",
    feature = "lang-py",
    feature = "lang-rust",
    feature = "lang-go",
    feature = "lang-java"
))]
fn assert_file_has(
    artifact: &CodeGraphArtifact,
    path: &str,
    expected_defs: &[(&str, &str)],
    expected_imports: &[&str],
) -> TestResult {
    let summary = artifact
        .files
        .iter()
        .find(|f| f.path == path)
        .ok_or_else(|| format!("missing summary for {path}"))?;
    for &(kind, name) in expected_defs {
        assert!(
            summary
                .definitions
                .iter()
                .any(|d| d.kind == kind && d.name == name),
            "expected {kind} {name} in {path}, got {:?}",
            summary.definitions
        );
    }
    for &imp in expected_imports {
        assert!(
            summary.imports.iter().any(|i| i == imp),
            "expected import {imp} in {path}, got {:?}",
            summary.imports
        );
    }
    Ok(())
}

#[cfg(all(
    feature = "lang-ts",
    feature = "lang-py",
    feature = "lang-rust",
    feature = "lang-go",
    feature = "lang-java"
))]
#[test]
fn extracts_definitions_and_imports_across_all_five_languages() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-multilang")?;
    let repo = tmp.path();
    init_repo(repo)?;
    fs::write(repo.join("README.md"), "# Polyglot Repo\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "initial"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    write_polyglot_files(repo)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "add five languages"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);

    engine.handle_trigger(
        make_trigger("run-multi", repo, &base_sha, &head_sha)?,
        &policy,
    )?;
    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;

    assert_eq!(
        artifact.languages_loaded,
        vec!["go", "java", "python", "rust", "typescript"]
    );
    assert_eq!(artifact.files.len(), 5);
    assert_file_has(
        &artifact,
        "app.ts",
        &[("interface", "Order"), ("function", "placeOrder")],
        &["zod"],
    )?;
    assert_file_has(
        &artifact,
        "worker.py",
        &[
            ("class", "JobRunner"),
            ("method", "execute_job"),
            ("function", "schedule_batch"),
        ],
        &["json", "typing"],
    )?;
    assert_file_has(
        &artifact,
        "engine.rs",
        &[
            ("struct", "Planner"),
            ("trait", "Executor"),
            ("method", "compile_plan"),
            ("function", "boot_engine"),
        ],
        &["std::collections::BTreeMap"],
    )?;
    assert_file_has(
        &artifact,
        "server.go",
        &[
            ("struct", "Handler"),
            ("method", "ServeHTTP"),
            ("function", "StartServer"),
        ],
        &["context", "net/http"],
    )?;
    assert_file_has(
        &artifact,
        "BillingService.java",
        &[("class", "BillingService"), ("method", "computeInvoice")],
        &["java.util.List"],
    )?;
    Ok(())
}

#[test]
fn code_graph_artifact_codec_round_trip() -> TestResult {
    let artifact = CodeGraphArtifact {
        languages_loaded: vec!["rust".to_owned(), "typescript".to_owned()],
        files: vec![FileSymbolSummary {
            path: "src/tax.ts".to_owned(),
            language: "typescript".to_owned(),
            definitions: vec![
                SymbolDef {
                    name: "calculateTax".to_owned(),
                    kind: "function".to_owned(),
                    line: 3,
                    signature: Some("function calculateTax(amount: number): number".to_owned()),
                },
                SymbolDef {
                    name: "TaxLedger".to_owned(),
                    kind: "class".to_owned(),
                    line: 8,
                    signature: None,
                },
            ],
            imports: vec!["./math".to_owned()],
            siblings: vec!["checkout.ts".to_owned()],
        }],
        callers: vec![CallerEdge {
            symbol: "calculateTax".to_owned(),
            defined_in: "src/tax.ts".to_owned(),
            caller_path: "src/checkout.ts".to_owned(),
            caller_line: 5,
            snippet: "const tax = calculateTax(subtotal);".to_owned(),
        }],
        callees: vec![CalleeDef {
            symbol: "roundCents".to_owned(),
            path: "src/math.ts".to_owned(),
            line: 1,
            signature: "export function roundCents(n: number): number".to_owned(),
        }],
    };

    let bytes = serde_json::to_vec(&artifact)?;
    let decoded: CodeGraphArtifact = serde_json::from_slice(&bytes)?;
    assert_eq!(decoded, artifact);

    // Older v1 JSON payloads without `callees`, `siblings`, or `signature` still decode cleanly.
    let legacy_json = r#"{"languages_loaded":["rust"],"files":[{"path":"src/lib.rs","language":"rust","definitions":[{"name":"boot","kind":"function","line":1}],"imports":[]}],"callers":[]}"#;
    let legacy: CodeGraphArtifact = serde_json::from_str(legacy_json)?;
    assert_eq!(legacy.callees, Vec::<CalleeDef>::new());
    let legacy_file = legacy.files.first().ok_or("missing legacy file")?;
    assert_eq!(legacy_file.siblings, Vec::<String>::new());
    assert_eq!(
        legacy_file
            .definitions
            .first()
            .and_then(|d| d.signature.as_ref()),
        None
    );
    Ok(())
}

#[cfg(feature = "lang-py")]
fn setup_generic_symbol_filter_repo(
    repo: &Path,
) -> Result<(String, String), Box<dyn std::error::Error>> {
    init_repo(repo)?;
    fs::create_dir_all(repo.join("src"))?;
    let base_webhook = "class WebhookClient:\n\
         \x20   def __init__(self):\n\
         \x20       pass\n\
         \x20   def get(self):\n\
         \x20       pass\n\
         \x20   def run(self):\n\
         \x20       pass\n\
         \x20   def id(self):\n\
         \x20       pass\n\
         \x20   def toString(self):\n\
         \x20       return 'client'\n\
         \x20   def verify_webhook_signature(self, payload):\n\
         \x20       return bool(payload)\n\
         \x20   def emit_audit_receipt(self, event_id):\n\
         \x20       return event_id\n";
    fs::write(repo.join("src/webhook.py"), base_webhook)?;
    for name in ["caller_a.py", "caller_b.py", "caller_c.py", "caller_d.py"] {
        fs::write(
            repo.join("src").join(name),
            "def invoke(client, payload):\n\
             \x20   client.__init__()\n\
             \x20   client.get()\n\
             \x20   client.run()\n\
             \x20   client.id()\n\
             \x20   client.toString()\n\
             \x20   return client.verify_webhook_signature(payload)\n",
        )?;
    }
    fs::write(
        repo.join("src/audit_hook.py"),
        "def record_event(client, event_id):\n\
         \x20   return client.emit_audit_receipt(event_id)\n",
    )?;
    // Lockfile and minified asset references must be excluded from caller grep.
    fs::write(
        repo.join("package-lock.json"),
        "{\"verify_webhook_signature\": true}\n",
    )?;
    fs::write(
        repo.join("bundle.min.js"),
        "function x(){return verify_webhook_signature(1);}\n",
    )?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    let head_webhook = base_webhook.replace("return bool(payload)", "return payload is not None");
    fs::write(repo.join("src/webhook.py"), head_webhook)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "update webhook"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;
    Ok((base_sha, head_sha))
}

#[cfg(feature = "lang-py")]
#[test]
fn skips_generic_and_short_symbols_and_bounds_callers_per_symbol() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-filter")?;
    let repo = tmp.path();
    let (base_sha, head_sha) = setup_generic_symbol_filter_repo(repo)?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(
        CodeGraphPluginPack::new()
            .with_max_callers(Some(10))
            .with_max_callers_per_symbol(Some(2)),
    )?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-filter", repo, &base_sha, &head_sha)?,
        &policy,
    )?;

    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;

    for skipped in ["get", "run", "toString", "id", "__init__"] {
        assert!(
            artifact.callers.iter().all(|c| c.symbol != skipped),
            "generic/short symbol {skipped} should not be searched in callers"
        );
    }

    let webhook_callers: Vec<&CallerEdge> = artifact
        .callers
        .iter()
        .filter(|c| c.symbol == "verify_webhook_signature")
        .collect();
    assert_eq!(webhook_callers.len(), 2);
    assert!(
        artifact
            .callers
            .iter()
            .any(|c| c.symbol == "emit_audit_receipt" && c.caller_path == "src/audit_hook.py")
    );
    assert!(
        artifact
            .callers
            .iter()
            .all(|c| c.caller_path != "package-lock.json" && c.caller_path != "bundle.min.js")
    );
    Ok(())
}

#[test]
fn render_markdown_bounded_respects_budget_and_utf8_line_boundaries() -> TestResult {
    let artifact = CodeGraphArtifact {
        languages_loaded: vec!["rust".to_owned()],
        files: vec![FileSymbolSummary {
            path: "src/billing_é.rs".to_owned(),
            language: "rust".to_owned(),
            definitions: vec![SymbolDef {
                name: "verify_webhook_signature".to_owned(),
                kind: "function".to_owned(),
                line: 12,
                signature: None,
            }],
            imports: vec!["crate::crypto::hmac_sha256".to_owned()],
            siblings: Vec::new(),
        }],
        callers: (1..=25)
            .map(|idx| CallerEdge {
                symbol: "verify_webhook_signature".to_owned(),
                defined_in: "src/billing_é.rs".to_owned(),
                caller_path: format!("src/handler_{idx}.rs"),
                caller_line: idx * 10,
                snippet: format!("verify_webhook_signature(payload_{idx}) // 検証—é"),
            })
            .collect(),
        callees: Vec::new(),
    };

    let full = artifact.render_markdown();
    assert_eq!(artifact.render_markdown_bounded(None), full);
    assert_eq!(
        artifact.render_markdown_bounded(Some(full.len() + 64)),
        full
    );

    let notice = "\n... (code graph truncated to budget)\n";
    let budget = 420;
    let bounded = artifact.render_markdown_bounded(Some(budget));
    assert!(bounded.len() <= budget);
    let prefix = bounded
        .strip_suffix(notice)
        .ok_or("bounded markdown should end with truncation notice")?;
    assert!(full.starts_with(prefix));
    assert_eq!(full.as_bytes().get(prefix.len()), Some(&b'\n'));

    for limit in 0..=160 {
        let out = artifact.render_markdown_bounded(Some(limit));
        assert!(out.len() <= limit);
    }
    Ok(())
}

#[test]
fn large_symbol_list_cannot_starve_one_hop_callers() {
    let artifact = CodeGraphArtifact {
        languages_loaded: vec!["rust".to_owned()],
        files: (1..=40)
            .map(|idx| FileSymbolSummary {
                path: format!("crates/core/src/module_{idx:02}.rs"),
                language: "rust".to_owned(),
                definitions: vec![
                    SymbolDef {
                        name: format!("process_request_{idx:02}"),
                        kind: "function".to_owned(),
                        line: 10,
                        signature: None,
                    },
                    SymbolDef {
                        name: format!("validate_payload_{idx:02}"),
                        kind: "function".to_owned(),
                        line: 45,
                        signature: None,
                    },
                ],
                imports: vec![format!("crate::shared::config_{idx:02}")],
                siblings: Vec::new(),
            })
            .collect(),
        callers: (1..=15)
            .map(|idx| CallerEdge {
                symbol: "process_request_01".to_owned(),
                defined_in: "crates/core/src/module_01.rs".to_owned(),
                caller_path: format!("crates/api/src/handler_{idx:02}.rs"),
                caller_line: idx * 5,
                snippet: format!("process_request_01(req_{idx})"),
            })
            .collect(),
        callees: Vec::new(),
    };

    let full = artifact.render_markdown();
    assert_eq!(
        artifact.render_markdown_bounded(Some(full.len() + 32)),
        full
    );

    let budget = 1_200;
    let bounded = artifact.render_markdown_bounded(Some(budget));
    assert!(bounded.len() <= budget);
    assert!(bounded.contains("### Changed Symbols"));
    assert!(bounded.contains("more changed files omitted"));
    assert!(bounded.contains("### 1-Hop Callers"));
    assert!(bounded.contains("crates/api/src/handler_01.rs"));
}

#[cfg(feature = "lang-rust")]
#[test]
fn giant_pr_caps_parsed_source_files_by_churn_and_bounds_grep_calls() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-scale")?;
    let repo = tmp.path();
    init_repo(repo)?;
    fs::write(repo.join("README.md"), "# Scale\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::create_dir_all(repo.join("src"))?;
    for idx in 0..70_usize {
        fs::write(
            repo.join(format!("src/a_small_{idx:02}.rs")),
            format!("pub fn small_fn_{idx:02}() {{}}\n"),
        )?;
    }
    // Alphabetically last, but highest churn — must be prioritized into the 64-file cap.
    let mut big_body = String::from("pub fn z_hot_entrypoint() {\n");
    for line in 0..40_usize {
        use std::fmt::Write as _;
        let _ = writeln!(big_body, "    let _v{line} = {line};");
    }
    big_body.push_str("}\n");
    fs::write(repo.join("src/z_hot_file.rs"), big_body)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "71 rust files"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-scale", repo, &base_sha, &head_sha)?,
        &policy,
    )?;

    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;
    assert_eq!(artifact.files.len(), 64);
    assert!(
        artifact.files.iter().any(|f| f.path == "src/z_hot_file.rs"),
        "highest-churn file must be kept inside the 64-file cap"
    );
    Ok(())
}

#[cfg(all(feature = "lang-py", feature = "lang-ts"))]
fn setup_callee_fixture_repo(repo: &Path) -> Result<(String, String), Box<dyn std::error::Error>> {
    init_repo(repo)?;
    fs::create_dir_all(repo.join("app"))?;
    fs::create_dir_all(repo.join("tests"))?;
    fs::create_dir_all(repo.join("web"))?;

    fs::write(
        repo.join("app/models.py"),
        "from typing import Optional\n\n\
         class InvoiceRecord:\n\
         \x20   invoice_id: str\n\
         \x20   customer_email: Optional[str] = None\n\
         \x20   total_cents: int = 0\n",
    )?;
    // Test stub with the same symbol name must rank below the real imported model.
    fs::write(
        repo.join("tests/test_models.py"),
        "class InvoiceRecord:\n    fake: bool = True\n",
    )?;
    fs::write(
        repo.join("app/pricing.py"),
        "def compute_discount(\n\
         \x20   amount_cents: int,\n\
         \x20   rate_bps: int,\n\
         ) -> int:\n\
         \x20   return (amount_cents * rate_bps) // 10_000\n",
    )?;
    fs::write(
        repo.join("app/checkout.py"),
        "from typing import Optional\n\
         from app.models import InvoiceRecord\n\
         from app.pricing import compute_discount\n\n\
         def build_receipt(record: InvoiceRecord) -> Optional[int]:\n\
         \x20   return record.total_cents\n",
    )?;
    fs::write(
        repo.join("web/types.ts"),
        "export interface PaymentIntent {\n\
         \x20 intentId: string;\n\
         \x20 customerEmail: string | null;\n\
         }\n",
    )?;
    fs::write(
        repo.join("web/format.ts"),
        "export const formatCurrency = (cents: number, currency = 'USD'): string => `${currency} ${cents}`;\n",
    )?;
    fs::write(
        repo.join("web/view.ts"),
        "import type { PaymentIntent } from './types';\n\
         import { formatCurrency } from './format';\n\n\
         export function renderTotal(intent: PaymentIntent): string {\n\
         \x20 return intent.intentId;\n\
         }\n",
    )?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(
        repo.join("app/checkout.py"),
        "from typing import Optional\n\
         from app.models import InvoiceRecord\n\
         from app.pricing import compute_discount\n\n\
         def build_receipt(record: InvoiceRecord) -> Optional[int]:\n\
         \x20   return compute_discount(record.total_cents, 500)\n",
    )?;
    fs::write(
        repo.join("web/view.ts"),
        "import type { PaymentIntent } from './types';\n\
         import { formatCurrency } from './format';\n\n\
         export function renderTotal(intent: PaymentIntent): string {\n\
         \x20 return formatCurrency(1200, 'EUR');\n\
         }\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "call helpers"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;
    Ok((base_sha, head_sha))
}

#[cfg(all(feature = "lang-py", feature = "lang-ts"))]
#[test]
fn extracts_callee_signatures_and_referenced_type_definitions_across_files() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-callees")?;
    let repo = tmp.path();
    let (base_sha, head_sha) = setup_callee_fixture_repo(repo)?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-callees", repo, &base_sha, &head_sha)?,
        &policy,
    )?;

    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;

    let invoice_def = artifact
        .callees
        .iter()
        .find(|c| c.symbol == "InvoiceRecord")
        .ok_or("expected InvoiceRecord callee definition")?;
    assert_eq!(invoice_def.path, "app/models.py");
    assert_eq!(invoice_def.line, 3);
    assert!(
        invoice_def
            .signature
            .contains("customer_email: Optional[str] = None"),
        "expected nullable field in signature, got: {}",
        invoice_def.signature
    );

    let discount_def = artifact
        .callees
        .iter()
        .find(|c| c.symbol == "compute_discount")
        .ok_or("expected compute_discount callee definition")?;
    assert_eq!(discount_def.path, "app/pricing.py");
    assert!(discount_def.signature.contains("amount_cents: int"));
    assert!(discount_def.signature.contains("rate_bps: int"));

    let intent_def = artifact
        .callees
        .iter()
        .find(|c| c.symbol == "PaymentIntent")
        .ok_or("expected PaymentIntent callee definition")?;
    assert_eq!(intent_def.path, "web/types.ts");
    assert!(
        intent_def
            .signature
            .contains("customerEmail: string | null")
    );

    let format_def = artifact
        .callees
        .iter()
        .find(|c| c.symbol == "formatCurrency")
        .ok_or("expected formatCurrency callee definition")?;
    assert_eq!(format_def.path, "web/format.ts");
    assert!(format_def.signature.contains("currency = 'USD'"));

    assert!(
        artifact
            .callees
            .iter()
            .all(|c| c.symbol != "Optional" && c.symbol != "build_receipt")
    );

    let md = artifact.render_markdown();
    assert!(md.contains("### Referenced Callee & Type Definitions"));
    assert!(md.contains("InvoiceRecord"));
    assert!(md.contains("customer_email: Optional[str] = None"));
    assert!(md.contains("compute_discount"));
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn explicitly_imported_callee_beats_fifty_method_calls_for_grep_budget() -> TestResult {
    use std::fmt::Write as _;

    let tmp = TempDir::new("plugin-code-graph-tier-budget")?;
    let repo = tmp.path();
    init_repo(repo)?;
    fs::create_dir_all(repo.join("src"))?;

    fs::write(
        repo.join("src/billing.ts"),
        "export function zebraCharge(cents: number): number {\n  return cents;\n}\n",
    )?;
    let mut service_src = String::from("export class MethodNoiseService {\n");
    for idx in 0..50_usize {
        let _ = writeln!(service_src, "  public aaaMethod{idx:02}(): void {{}}");
    }
    service_src.push_str("}\n");
    fs::write(repo.join("src/service.ts"), service_src)?;
    fs::write(
        repo.join("src/checkout.ts"),
        "import { zebraCharge } from './billing';\n\
         export function runCheckout(svc: any): number {\n\
         \x20 return zebraCharge(0);\n\
         }\n",
    )?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    let mut checkout_head = String::from(
        "import { zebraCharge } from './billing';\n\
         export function runCheckout(svc: any): number {\n",
    );
    for idx in 0..50_usize {
        let _ = writeln!(checkout_head, "  svc.aaaMethod{idx:02}();");
    }
    checkout_head.push_str("  return zebraCharge(500);\n}\n");
    fs::write(repo.join("src/checkout.ts"), checkout_head)?;
    run_git(repo, &["add", "-A"])?;
    run_git(
        repo,
        &["commit", "-q", "-m", "add 50 method calls and zebraCharge"],
    )?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-tier-budget", repo, &base_sha, &head_sha)?,
        &policy,
    )?;

    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;

    let zebra = artifact
        .callees
        .iter()
        .find(|c| c.symbol == "zebraCharge")
        .ok_or("explicitly imported zebraCharge must win a slot in the 48-grep callee budget")?;
    assert_eq!(zebra.path, "src/billing.ts");
    assert!(zebra.signature.contains("zebraCharge(cents: number)"));
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn bracketed_route_paths_extract_hunks_and_callees_cleanly() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-bracket-path")?;
    let repo = tmp.path();
    init_repo(repo)?;
    fs::create_dir_all(repo.join("app/users/[id]"))?;
    fs::create_dir_all(repo.join("lib"))?;

    fs::write(
        repo.join("lib/users.ts"),
        "export function loadUserProfile(userId: string): string {\n  return `user:${userId}`;\n}\n",
    )?;
    fs::write(
        repo.join("app/users/[id]/route.ts"),
        "import { loadUserProfile } from '../../../lib/users';\n\n\
         export function handleGet(id: string): string {\n  return id;\n}\n",
    )?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(
        repo.join("app/users/[id]/route.ts"),
        "import { loadUserProfile } from '../../../lib/users';\n\n\
         export function handleGet(id: string): string {\n  return loadUserProfile(id);\n}\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(
        repo,
        &["commit", "-q", "-m", "call loadUserProfile in [id] route"],
    )?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-bracket", repo, &base_sha, &head_sha)?,
        &policy,
    )?;

    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;

    assert!(
        artifact
            .files
            .iter()
            .any(|f| f.path == "app/users/[id]/route.ts")
    );
    let callee = artifact
        .callees
        .iter()
        .find(|c| c.symbol == "loadUserProfile")
        .ok_or("expected loadUserProfile callee from bracketed [id] route hunk")?;
    assert_eq!(callee.path, "lib/users.ts");
    assert!(callee.signature.contains("loadUserProfile(userId: string)"));
    Ok(())
}

#[test]
fn budget_cap_preserves_callers_and_callees() {
    let artifact = CodeGraphArtifact {
        languages_loaded: vec!["python".to_owned()],
        files: (1..=30)
            .map(|idx| FileSymbolSummary {
                path: format!("app/module_{idx:02}.py"),
                language: "python".to_owned(),
                definitions: vec![SymbolDef {
                    name: format!("handle_request_{idx:02}"),
                    kind: "function".to_owned(),
                    line: 10,
                    signature: None,
                }],
                imports: vec![format!("app.models_{idx:02}")],
                siblings: Vec::new(),
            })
            .collect(),
        callers: (1..=20)
            .map(|idx| CallerEdge {
                symbol: "handle_request_01".to_owned(),
                defined_in: "app/module_01.py".to_owned(),
                caller_path: format!("app/router_{idx:02}.py"),
                caller_line: idx * 3,
                snippet: format!("handle_request_01(payload_{idx})"),
            })
            .collect(),
        callees: (1..=20)
            .map(|idx| CalleeDef {
                symbol: format!("InvoiceRecord{idx:02}"),
                path: format!("app/models_{idx:02}.py"),
                line: 4,
                signature: format!("class InvoiceRecord{idx:02}: email: Optional[str] = None"),
            })
            .collect(),
    };

    let budget = 2_000;
    let bounded = artifact.render_markdown_bounded(Some(budget));
    assert!(bounded.len() <= budget);
    assert!(bounded.contains("### Changed Symbols"));
    assert!(bounded.contains("more changed files omitted"));
    assert!(bounded.contains("### 1-Hop Callers"));
    assert!(bounded.contains("app/router_01.py"));
    assert!(bounded.contains("### Referenced Callee & Type Definitions"));
    assert!(bounded.contains("InvoiceRecord01"));
}

#[cfg(feature = "lang-ts")]
#[test]
fn extracts_neighboring_method_signatures_in_changed_file_and_renders_them() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-signatures")?;
    let repo = tmp.path();
    init_repo(repo)?;
    fs::create_dir_all(repo.join("src"))?;
    let base_src = "export class CalendarMailer {\n\
        \x20 sendInvite(evt: CalendarEvent): Promise<void> { return Promise.resolve(); }\n\
        \x20 sendAddGuestsEmails(evt: CalendarEvent): Promise<void> { return Promise.resolve(); }\n\
        \x20 clearCache() {}\n\
        \x20 dispatchDetailedNotification(evt: CalendarEvent, recipientEmail: string, locale: string, retryBudget: number): Promise<boolean> { return Promise.resolve(true); }\n\
        }\n";
    fs::write(repo.join("src/mailer.ts"), base_src)?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    let head_src = base_src.replace(
        "sendInvite(evt: CalendarEvent): Promise<void> { return Promise.resolve(); }",
        "sendInvite(evt: CalendarEvent, urgent = false): Promise<void> { return Promise.resolve(); }",
    );
    fs::write(repo.join("src/mailer.ts"), head_src)?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "update sendInvite"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-sigs", repo, &base_sha, &head_sha)?,
        &policy,
    )?;

    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;
    let mailer = artifact
        .files
        .iter()
        .find(|f| f.path == "src/mailer.ts")
        .ok_or("missing src/mailer.ts")?;

    let neighbor = mailer
        .definitions
        .iter()
        .find(|d| d.name == "sendAddGuestsEmails")
        .ok_or("missing neighboring sendAddGuestsEmails definition")?;
    assert_eq!(
        neighbor.signature.as_deref(),
        Some("sendAddGuestsEmails(evt: CalendarEvent): Promise<void>")
    );

    let bare = mailer
        .definitions
        .iter()
        .find(|d| d.name == "clearCache")
        .ok_or("missing clearCache definition")?;
    assert_eq!(bare.signature, None);

    let cls = mailer
        .definitions
        .iter()
        .find(|d| d.name == "CalendarMailer")
        .ok_or("missing CalendarMailer class")?;
    assert_eq!(cls.signature, None);

    let long_def = mailer
        .definitions
        .iter()
        .find(|d| d.name == "dispatchDetailedNotification")
        .ok_or("missing dispatchDetailedNotification definition")?;
    let long_sig = long_def
        .signature
        .as_deref()
        .ok_or("expected truncated signature for long method")?;
    assert!(long_sig.chars().count() <= 96);
    assert!(long_sig.ends_with("..."));

    let md = artifact.render_markdown();
    assert!(md.contains("`sendAddGuestsEmails(evt: CalendarEvent): Promise<void>` (L3)"));
    assert!(md.contains("`method clearCache` (L4)"));
    Ok(())
}

#[cfg(all(feature = "lang-java", feature = "lang-ts"))]
fn setup_siblings_fixture_repo(
    repo: &Path,
) -> Result<(String, String), Box<dyn std::error::Error>> {
    init_repo(repo)?;
    fs::create_dir_all(repo.join("src/auth/sub"))?;
    fs::create_dir_all(repo.join("app/users/[id]"))?;
    fs::create_dir_all(repo.join("app/users/i"))?;

    for cls in [
        "ClientPermissions",
        "GroupPermissions",
        "RolePermissions",
        "UserPermissions",
        "RealmPermissions",
        "TokenPermissions",
        "ZebraPermissions",
    ] {
        fs::write(
            repo.join(format!("src/auth/{cls}.java")),
            format!("public class {cls} {{}}\n"),
        )?;
    }
    for (rel, body) in [
        (
            "src/auth/test_permissions.java",
            "public class TestPermissions {}\n",
        ),
        ("src/auth/helper.ts", "export const x = 1;\n"),
        ("src/auth/README.md", "# Auth\n"),
        ("src/auth/sub/Nested.java", "public class Nested {}\n"),
        (
            "app/users/[id]/schema.ts",
            "export interface UserParams { id: string }\n",
        ),
        (
            "app/users/i/unrelated.ts",
            "export const unrelated = true;\n",
        ),
    ] {
        fs::write(repo.join(rel), body)?;
    }
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::write(
        repo.join("src/auth/ClientPermissionsV2.java"),
        "public class ClientPermissionsV2 {\n    public boolean canManage(String clientId) { return true; }\n}\n",
    )?;
    fs::write(
        repo.join("src/auth/GroupPermissions.java"),
        "public class GroupPermissions {\n    public boolean canView(String groupId) { return true; }\n}\n",
    )?;
    fs::write(
        repo.join("app/users/[id]/route.ts"),
        "export function handleUser(id: string): string { return id; }\n",
    )?;
    run_git(repo, &["add", "-A"])?;
    run_git(
        repo,
        &["commit", "-q", "-m", "add ClientPermissionsV2 and route"],
    )?;
    let head_sha = git_rev_parse(repo, "HEAD")?;
    Ok((base_sha, head_sha))
}

#[cfg(all(feature = "lang-java", feature = "lang-ts"))]
#[test]
fn collects_same_directory_sibling_files_including_bracketed_dirs_and_renders_them() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-siblings")?;
    let repo = tmp.path();
    let (base_sha, head_sha) = setup_siblings_fixture_repo(repo)?;

    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-siblings", repo, &base_sha, &head_sha)?,
        &policy,
    )?;

    let (artifact, _) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;

    let v2 = artifact
        .files
        .iter()
        .find(|f| f.path == "src/auth/ClientPermissionsV2.java")
        .ok_or("missing src/auth/ClientPermissionsV2.java")?;
    assert_eq!(
        v2.siblings,
        vec![
            "ClientPermissions.java",
            "RealmPermissions.java",
            "RolePermissions.java",
            "TokenPermissions.java",
            "UserPermissions.java",
            "ZebraPermissions.java",
        ]
    );
    assert!(!v2.siblings.iter().any(|s| s == "GroupPermissions.java"));
    assert!(!v2.siblings.iter().any(|s| s == "README.md"));
    assert!(!v2.siblings.iter().any(|s| s == "Nested.java"));

    let route = artifact
        .files
        .iter()
        .find(|f| f.path == "app/users/[id]/route.ts")
        .ok_or("missing app/users/[id]/route.ts")?;
    assert_eq!(route.siblings, vec!["schema.ts"]);

    let md = artifact.render_markdown();
    assert!(md.contains("  - Siblings: ClientPermissions.java, RealmPermissions.java"));
    assert!(md.contains("  - Siblings: schema.ts"));
    Ok(())
}
