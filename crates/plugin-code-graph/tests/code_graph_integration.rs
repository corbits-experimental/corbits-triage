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
    ArtifactReader, ArtifactSpec as _, Audience, ContextScope, ContextSection,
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
    // The budget is for the tables that come from a search by name. The production calls are
    // resolved calls: they follow the tables in full.
    let (tables, calls) = capped_sec
        .body
        .split_once("\n### Production Calls of Changed Functions\n")
        .ok_or("missing production calls after the capped tables")?;
    assert!(tables.len() <= 180);
    assert!(calls.contains("  const tax = calculateTax(subtotal);"));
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
        ..CodeGraphArtifact::default()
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

    let webhook_callers = artifact
        .callers
        .iter()
        .filter(|c| c.symbol == "verify_webhook_signature")
        .count();
    assert_eq!(webhook_callers, 2);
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
        ..CodeGraphArtifact::default()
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

#[cfg(feature = "lang-rust")]
#[test]
fn a_large_change_has_every_source_file_parsed() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-scale")?;
    let repo = tmp.path();
    init_repo(repo)?;
    fs::write(repo.join("README.md"), "# Scale\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    fs::create_dir_all(repo.join("src"))?;
    for idx in 0..71_usize {
        fs::write(
            repo.join(format!("src/a_small_{idx:02}.rs")),
            format!("pub fn small_fn_{idx:02}() {{}}\n"),
        )?;
    }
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
    // Every changed source file is parsed: a large change has no file that the graph leaves out.
    assert_eq!(artifact.files.len(), 71);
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
        ..CodeGraphArtifact::default()
    };

    let full = artifact.render_markdown();
    assert_eq!(
        artifact.render_markdown_bounded(Some(full.len() + 32)),
        full
    );

    let budget = 2_000;
    let bounded = artifact.render_markdown_bounded(Some(budget));
    assert!(bounded.len() <= budget);
    assert!(bounded.contains("### Changed Symbols"));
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

fn commit_all(repo: &Path, message: &str) -> Result<String, Box<dyn std::error::Error>> {
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", message])?;
    Ok(git_rev_parse(repo, "HEAD")?)
}

fn write_files(repo: &Path, files: &[(&str, &str)]) -> TestResult {
    for (path, content) in files {
        let full = repo.join(path);
        if let Some(dir) = full.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(full, content)?;
    }
    Ok(())
}

/// Runs the gatherer on `base..head` and returns the artifact with its prompt section.
fn gather_code_graph(
    repo: &Path,
    base_sha: &str,
    head_sha: &str,
) -> Result<(CodeGraphArtifact, String), Box<dyn std::error::Error>> {
    let observed = Arc::new(Mutex::new(None));
    let mut engine = TriageEngine::<CodePrDomain>::minimal(TestPrRouter);
    engine.register_pack(CodeGraphPluginPack::new())?;
    engine.add_analyzer(LeanGraphObserver::new(Arc::clone(&observed))?);
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    engine.handle_trigger(
        make_trigger("run-calls", repo, base_sha, head_sha)?,
        &policy,
    )?;
    let (artifact, sections) = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing CodeGraphArtifact")?;
    let section = sections.first().ok_or("missing code graph section")?;
    Ok((artifact, section.body.clone()))
}

#[cfg(feature = "lang-ts")]
const SANDBOX_BASE: &str = "export function createSandbox(options: SandboxOptions): Sandbox {\n  return { deny: options.denyRead };\n}\n\nexport function describeSandbox(sandbox: Sandbox): string {\n  return String(sandbox.deny);\n}\n";
#[cfg(feature = "lang-ts")]
const SANDBOX_HEAD: &str = "export function createSandbox(options: SandboxOptions): Sandbox {\n  return { deny: [...options.denyRead, '/tmp'] };\n}\n\nexport function describeSandbox(sandbox: Sandbox): string {\n  return String(sandbox.deny);\n}\n";
#[cfg(feature = "lang-ts")]
const SESSION_CALL: &str = "  return createSandbox({\n    paths,\n    denyRead: hiddenPaths(dataDirectory),\n    ports: defaultPorts,\n  });";

/// A changed `createSandbox` with an unchanged `describeSandbox` below it, its one production
/// caller with the given other files, and a test.
#[cfg(feature = "lang-ts")]
fn setup_sandbox_pr_repo(
    repo: &Path,
    other_files: &[(&str, &str)],
) -> Result<(String, String), Box<dyn std::error::Error>> {
    init_repo(repo)?;
    let session = format!(
        "import {{ createSandbox }} from './sandbox';\n\
         import {{ defaultPorts }} from './ports';\n\n\
         function hiddenPaths(dataDirectory: string): string[] {{\n  return [dataDirectory, '/home'];\n}}\n\n\
         export function openSession(dataDirectory: string) {{\n  const paths = {{ home: '/work/home', state: '/work/state' }};\n{SESSION_CALL}\n}}\n"
    );
    write_files(
        repo,
        &[
            ("src/sandbox.ts", SANDBOX_BASE),
            ("src/session.ts", &session),
            (
                "src/ports.ts",
                "export const defaultPorts = [3000, 3001];\n",
            ),
            (
                "src/sandbox.test.ts",
                "import { createSandbox } from './sandbox';\n\ncreateSandbox({ paths: {}, denyRead: ['/made-up'], ports: [] });\n",
            ),
        ],
    )?;
    write_files(repo, other_files)?;
    let base_sha = commit_all(repo, "base")?;
    write_files(repo, &[("src/sandbox.ts", SANDBOX_HEAD)])?;
    let head_sha = commit_all(repo, "deny /tmp in every sandbox")?;
    Ok((base_sha, head_sha))
}

#[cfg(feature = "lang-ts")]
#[test]
fn prints_the_whole_production_call_of_a_changed_function() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call")?;
    let (base_sha, head_sha) = setup_sandbox_pr_repo(tmp.path(), &[])?;
    let (artifact, section) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    let call = artifact
        .production_calls
        .iter()
        .find(|c| c.path == "src/session.ts")
        .ok_or("missing the call in src/session.ts")?;
    assert_eq!(call.symbol, "createSandbox");
    assert_eq!(call.defined_in, "src/sandbox.ts");
    assert_eq!((call.start_line, call.end_line), (10, 14));
    assert_eq!(call.text, SESSION_CALL);
    assert_eq!(call.route, None);
    assert!(section.contains("### Production Calls of Changed Functions"));
    assert!(section.contains(&format!(
        "`createSandbox` (src/sandbox.ts) at src/session.ts:10-14\n```\n{SESSION_CALL}\n```\n"
    )));
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn leaves_out_a_call_from_a_test_file() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call-test-file")?;
    let (base_sha, head_sha) = setup_sandbox_pr_repo(tmp.path(), &[])?;
    let (artifact, section) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    // The one-line caller table still lists the test. The full calls do not.
    assert!(
        artifact
            .callers
            .iter()
            .any(|c| c.caller_path == "src/sandbox.test.ts")
    );
    let paths: Vec<&str> = artifact
        .production_calls
        .iter()
        .map(|c| c.path.as_str())
        .collect();
    assert_eq!(paths, vec!["src/session.ts"]);
    let (_, calls) = section
        .split_once("### Production Calls of Changed Functions")
        .ok_or("missing production calls")?;
    assert!(!calls.contains("/made-up"));
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn prints_the_functions_and_constants_that_the_call_arguments_name() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call-arguments")?;
    let (base_sha, head_sha) = setup_sandbox_pr_repo(tmp.path(), &[])?;
    let (artifact, section) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    let defs: Vec<(&str, &str, u32, u32, &str)> = artifact
        .argument_defs
        .iter()
        .map(|d| {
            (
                d.symbol.as_str(),
                d.path.as_str(),
                d.start_line,
                d.end_line,
                d.text.as_str(),
            )
        })
        .collect();
    assert_eq!(
        defs,
        vec![
            // Imported from a file of the repository.
            (
                "defaultPorts",
                "src/ports.ts",
                1,
                1,
                "export const defaultPorts = [3000, 3001];"
            ),
            // A function of the caller's file.
            (
                "hiddenPaths",
                "src/session.ts",
                4,
                6,
                "function hiddenPaths(dataDirectory: string): string[] {\n  return [dataDirectory, '/home'];\n}"
            ),
            // A constant of the calling function. `dataDirectory` is a parameter: it has no definition.
            (
                "paths",
                "src/session.ts",
                9,
                9,
                "  const paths = { home: '/work/home', state: '/work/state' };"
            ),
        ]
    );
    assert!(section.contains(
        "Definitions that the arguments of these calls name:\n\n`defaultPorts` at src/ports.ts:1-1\n```\nexport const defaultPorts = [3000, 3001];\n```\n"
    ));
    assert!(section.contains("`hiddenPaths` at src/session.ts:4-6\n```\nfunction hiddenPaths("));
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn follows_a_changed_function_to_the_call_of_the_local_name_that_holds_it() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call-holder")?;
    let (base_sha, head_sha) = setup_sandbox_pr_repo(
        tmp.path(),
        &[
            (
                "src/factory.ts",
                "import { createSandbox } from './sandbox';\nimport { createContainer } from './container';\n\n\
                 export function resolveFactory(mode: string) {\n  if (mode === 'container') return createContainer;\n  return createSandbox;\n}\n",
            ),
            (
                "src/agent.ts",
                "import { resolveFactory } from './factory';\n\n\
                 export function openAgent(mode: string) {\n  const create = resolveFactory(mode);\n  return create({ denyRead: ['/secrets'] });\n}\n",
            ),
            (
                "src/preview.ts",
                "import { createSandbox } from './sandbox';\n\n\
                 export function openPreview(options: PreviewOptions) {\n  const make = options.create ?? createSandbox;\n  return make({ denyRead: [options.root] });\n}\n",
            ),
        ],
    )?;
    let (artifact, _) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    let routed: Vec<(&str, &str, Option<&str>)> = artifact
        .production_calls
        .iter()
        .filter(|c| c.path != "src/session.ts")
        .map(|c| (c.path.as_str(), c.text.as_str(), c.route.as_deref()))
        .collect();
    assert_eq!(
        routed,
        vec![
            (
                "src/agent.ts",
                "  return create({ denyRead: ['/secrets'] });",
                Some(
                    "called as `create`, set at line 4: `const create = resolveFactory(mode);`; \
                     `resolveFactory` returns `createSandbox` at src/factory.ts:6"
                )
            ),
            (
                "src/preview.ts",
                "  return make({ denyRead: [options.root] });",
                Some(
                    "called as `make`, set at line 4: `const make = options.create ?? createSandbox;`"
                )
            ),
        ]
    );
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn leaves_out_a_call_of_another_function_that_has_the_same_name() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call-same-name")?;
    let (base_sha, head_sha) = setup_sandbox_pr_repo(
        tmp.path(),
        &[
            (
                "src/story.ts",
                "import { createSandbox } from 'sandbox-toolkit';\n\nexport const story = createSandbox({ story: true });\n",
            ),
            (
                "src/local.ts",
                "function createSandbox(name: string) {\n  return name;\n}\n\nexport const local = createSandbox('local');\n",
            ),
        ],
    )?;
    let (artifact, _) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    let paths: Vec<&str> = artifact
        .production_calls
        .iter()
        .map(|c| c.path.as_str())
        .collect();
    assert_eq!(paths, vec!["src/session.ts"]);
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn leaves_out_the_calls_of_an_unchanged_function_next_to_the_change() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call-neighbor")?;
    let (base_sha, head_sha) = setup_sandbox_pr_repo(
        tmp.path(),
        &[(
            "src/report.ts",
            "import { describeSandbox } from './sandbox';\n\nexport const report = describeSandbox({ deny: [] });\n",
        )],
    )?;
    let (artifact, _) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    let calls: Vec<(&str, &str)> = artifact
        .production_calls
        .iter()
        .map(|c| (c.symbol.as_str(), c.path.as_str()))
        .collect();
    assert_eq!(calls, vec![("createSandbox", "src/session.ts")]);
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn leaves_out_a_constant_that_a_parameter_of_the_same_name_hides() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call-parameter")?;
    let (base_sha, head_sha) = setup_sandbox_pr_repo(
        tmp.path(),
        &[(
            "src/inject.ts",
            "import { createSandbox } from './sandbox';\n\nconst paths = { home: '/top' };\n\nexport function inject(paths: object, ports = [8080]) {\n  return createSandbox({ paths, denyRead: [], ports });\n}\n\nexport const top = paths;\n",
        )],
    )?;
    let (artifact, _) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    assert!(
        artifact
            .production_calls
            .iter()
            .any(|c| c.path == "src/inject.ts")
    );
    let defs: Vec<&str> = artifact
        .argument_defs
        .iter()
        .filter(|d| d.path == "src/inject.ts")
        .map(|d| d.text.as_str())
        .collect();
    assert_eq!(defs, Vec::<&str>::new());
    Ok(())
}

#[cfg(feature = "lang-ts")]
#[test]
fn names_a_call_larger_than_64_kb_and_leaves_its_text_out() -> TestResult {
    let tmp = TempDir::new("plugin-code-graph-call-huge")?;
    let folders = "    '/data/archive',\n".repeat(4_000);
    let huge = format!(
        "import {{ createSandbox }} from './sandbox';\n\nexport const everything = createSandbox({{\n  denyRead: [\n{folders}  ],\n}});\n"
    );
    assert!(huge.len() > 64 * 1024);
    let (base_sha, head_sha) = setup_sandbox_pr_repo(tmp.path(), &[("src/huge.ts", &huge)])?;
    let (artifact, section) = gather_code_graph(tmp.path(), &base_sha, &head_sha)?;

    let call = artifact
        .production_calls
        .iter()
        .find(|c| c.path == "src/huge.ts")
        .ok_or("missing the call in src/huge.ts")?;
    assert_eq!((call.start_line, call.end_line), (3, 4_006));
    let notice = format!(
        "(left out: {} bytes is over the 64 KB limit for one call or definition)",
        huge.trim_end().len() - "import { createSandbox } from './sandbox';\n\n".len()
    );
    assert_eq!(call.text, notice);
    assert!(section.contains(&format!(
        "`createSandbox` (src/sandbox.ts) at src/huge.ts:3-4006\n```\n{notice}\n```\n"
    )));
    assert!(!section.contains("/data/archive"));
    // The call beside it is still whole.
    assert!(section.contains(SESSION_CALL));
    Ok(())
}

/// One changed pricing function in Python, Rust, Go and Java, each with a caller that passes a
/// constant. The Rust file has a unit test module. The Go command has its own `ApplyTax`.
#[cfg(all(
    feature = "lang-py",
    feature = "lang-rust",
    feature = "lang-go",
    feature = "lang-java"
))]
fn setup_polyglot_pricing_repo(
    repo: &Path,
) -> Result<(String, String), Box<dyn std::error::Error>> {
    init_repo(repo)?;
    write_files(
        repo,
        &[
            (
                "app/pricing.py",
                "def apply_discount(total, rate):\n    return total * rate\n",
            ),
            (
                "app/checkout.py",
                "from app.pricing import apply_discount\nfrom app.rates import SEASON_RATE\n\n\ndef close_order(total):\n    return apply_discount(total, SEASON_RATE)\n",
            ),
            ("app/rates.py", "SEASON_RATE = 0.9\n"),
            (
                "src/pricing.rs",
                "pub fn apply_markup(total: u32, rate: u32) -> u32 {\n    total * rate\n}\n\n#[cfg(test)]\nmod tests {\n    use super::apply_markup;\n\n    #[test]\n    fn multiplies() {\n        let total = apply_markup(2, 3);\n        assert_eq!(total, 6);\n    }\n}\n",
            ),
            (
                "src/billing.rs",
                "use crate::pricing::apply_markup;\n\nconst MARKUP_RATE: u32 = 3;\n\npub fn bill(total: u32) -> u32 {\n    apply_markup(total, MARKUP_RATE)\n}\n",
            ),
            (
                "pkg/pricing/pricing.go",
                "package pricing\n\nfunc ApplyTax(total int, rate int) int {\n\treturn total * rate\n}\n",
            ),
            (
                "pkg/pricing/invoice.go",
                "package pricing\n\nconst taxRate = 2\n\nfunc Invoice(total int) int {\n\treturn ApplyTax(total, taxRate)\n}\n",
            ),
            (
                "cmd/shop/main.go",
                "package main\n\nimport \"example.com/shop/pkg/pricing\"\n\nfunc main() {\n\tpricing.ApplyTax(100, 7)\n\tApplyTax(100)\n}\n",
            ),
            (
                "cmd/shop/tax.go",
                "package main\n\nfunc ApplyTax(total int) int {\n\treturn total\n}\n",
            ),
            (
                "java/shop/Pricing.java",
                "package shop;\n\npublic class Pricing {\n    public static int applyFee(int total, int fee) {\n        return total + fee;\n    }\n}\n",
            ),
            (
                "java/shop/Checkout.java",
                "package shop;\n\npublic class Checkout {\n    private static final int HANDLING_FEE = 4;\n\n    public int close(int total) {\n        return Pricing.applyFee(total, HANDLING_FEE);\n    }\n}\n",
            ),
        ],
    )?;
    let base_sha = commit_all(repo, "base")?;
    write_files(
        repo,
        &[
            (
                "app/pricing.py",
                "def apply_discount(total, rate):\n    return round(total * rate, 2)\n",
            ),
            (
                "src/pricing.rs",
                "pub fn apply_markup(total: u32, rate: u32) -> u32 {\n    total.saturating_mul(rate)\n}\n\n#[cfg(test)]\nmod tests {\n    use super::apply_markup;\n\n    #[test]\n    fn multiplies() {\n        let total = apply_markup(2, 3);\n        assert_eq!(total, 6);\n    }\n}\n",
            ),
            (
                "pkg/pricing/pricing.go",
                "package pricing\n\nfunc ApplyTax(total int, rate int) int {\n\treturn total * rate / 100\n}\n",
            ),
            (
                "java/shop/Pricing.java",
                "package shop;\n\npublic class Pricing {\n    public static int applyFee(int total, int fee) {\n        return Math.addExact(total, fee);\n    }\n}\n",
            ),
        ],
    )?;
    let head_sha = commit_all(repo, "round every price")?;
    Ok((base_sha, head_sha))
}

#[cfg(all(
    feature = "lang-py",
    feature = "lang-rust",
    feature = "lang-go",
    feature = "lang-java"
))]
#[test]
fn finds_production_calls_and_their_argument_definitions_in_python_rust_go_and_java() -> TestResult
{
    let tmp = TempDir::new("plugin-code-graph-call-polyglot")?;
    let repo = tmp.path();
    let (base_sha, head_sha) = setup_polyglot_pricing_repo(repo)?;
    let (artifact, _) = gather_code_graph(repo, &base_sha, &head_sha)?;

    let calls: Vec<(&str, &str, &str)> = artifact
        .production_calls
        .iter()
        .map(|c| (c.symbol.as_str(), c.path.as_str(), c.text.as_str()))
        .collect();
    assert_eq!(
        calls,
        vec![
            (
                "apply_discount",
                "app/checkout.py",
                "    return apply_discount(total, SEASON_RATE)"
            ),
            ("ApplyTax", "cmd/shop/main.go", "\tpricing.ApplyTax(100, 7)"),
            (
                "applyFee",
                "java/shop/Checkout.java",
                "        return Pricing.applyFee(total, HANDLING_FEE);"
            ),
            (
                "ApplyTax",
                "pkg/pricing/invoice.go",
                "\treturn ApplyTax(total, taxRate)"
            ),
            (
                "apply_markup",
                "src/billing.rs",
                "    apply_markup(total, MARKUP_RATE)"
            ),
        ]
    );
    let defs: Vec<(&str, &str)> = artifact
        .argument_defs
        .iter()
        .map(|d| (d.path.as_str(), d.text.as_str()))
        .collect();
    assert_eq!(
        defs,
        vec![
            ("app/rates.py", "SEASON_RATE = 0.9"),
            (
                "java/shop/Checkout.java",
                "    private static final int HANDLING_FEE = 4;"
            ),
            ("pkg/pricing/invoice.go", "const taxRate = 2"),
            ("src/billing.rs", "const MARKUP_RATE: u32 = 3;"),
        ]
    );
    Ok(())
}
