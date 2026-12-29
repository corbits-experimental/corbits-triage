use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use plugin_docs::{
    DocsGatherPlugin, DocsPluginPack, PLUGIN_ID, PR_DESCRIPTION_DOC_ID, PR_DESCRIPTION_SOURCE,
    build_docs_bundle, render_docs_markdown,
};
use triage_git::CodePrDomain;
use triage_git::artifacts::DocsBundleArtifact;
use triage_git::domain::{LinkedDoc, PrEvent, PrReviewContext, PrTrigger};
use triage_proto::artifact::{
    ArtifactReader, ArtifactSpec as _, Audience, ContextScope, StoreError,
};
use triage_proto::builtin::cache::InMemoryGatherCache;
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, GateMode, Policy, PolicySnapshot};
use triage_proto::hooks::StageError;
use triage_proto::keys::{
    ArtifactKey, KeyError, PluginId, PluginVersion, RevisionKey, RunId, SubjectKey,
};
use triage_proto::registry::PluginRegistry;
use triage_proto::stages::{
    Analyzer, EventRouter, GatherPlugin as _, ReviewPlan, RouteCommand, RouteOutput, RunMeta,
};
use triage_runtime::Review as _;

type TestResult = Result<(), Box<dyn std::error::Error>>;

struct PrOpenedRouter;

impl EventRouter<CodePrDomain> for PrOpenedRouter {
    fn route(
        &self,
        trigger: &PrTrigger,
        _policy: &PolicySnapshot<CodePrDomain>,
    ) -> Result<RouteOutput<CodePrDomain>, StageError> {
        match trigger {
            PrTrigger::PrOpened(event) | PrTrigger::PrSynchronized(event) => {
                let subject =
                    SubjectKey::parse(format!("github:{}#{}", event.repo, event.pr_number))?;
                Ok(RouteOutput {
                    commands: vec![RouteCommand::RunReview(ReviewPlan {
                        run_id: event.run_id.clone(),
                        subject,
                        revision: event.head_sha.clone(),
                        review: event.context.clone(),
                    })],
                })
            }
            _ => Ok(RouteOutput {
                commands: vec![RouteCommand::Ignore {
                    reason: "unsupported trigger in test".to_owned(),
                }],
            }),
        }
    }
}

struct LeanSneakyAnalyzer {
    id: PluginId,
    version: PluginVersion,
    declare_requirement: bool,
}

impl LeanSneakyAnalyzer {
    fn new(declare_requirement: bool) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("test.lean-analyzer")?,
            version: PluginVersion::parse("0.1.0")?,
            declare_requirement,
        })
    }
}

impl Analyzer<CodePrDomain> for LeanSneakyAnalyzer {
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
        if self.declare_requirement {
            Ok(vec![DocsBundleArtifact::key()?])
        } else {
            Ok(Vec::new())
        }
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let _denied = artifacts.get::<DocsBundleArtifact>()?;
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

struct FullDocsConsumerAnalyzer {
    id: PluginId,
    version: PluginVersion,
    observed: Arc<Mutex<Option<DocsBundleArtifact>>>,
}

impl FullDocsConsumerAnalyzer {
    fn new(observed: Arc<Mutex<Option<DocsBundleArtifact>>>) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("test.full-analyzer")?,
            version: PluginVersion::parse("0.1.0")?,
            observed,
        })
    }
}

impl Analyzer<CodePrDomain> for FullDocsConsumerAnalyzer {
    fn id(&self) -> PluginId {
        self.id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Agentic
    }

    fn context_scope(&self) -> ContextScope {
        ContextScope::Full
    }

    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError> {
        Ok(vec![DocsBundleArtifact::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let record = artifacts.get_required::<DocsBundleArtifact>()?;
        *self
            .observed
            .lock()
            .map_err(|_| StageError::execution("analyze", "observed mutex poisoned"))? =
            Some(record.payload);
        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::Agentic,
            findings: Vec::new(),
            ruled_out: Vec::new(),
            notes: vec![format!("read {}", record.meta.key)],
            skipped: false,
            incomplete: None,
        })
    }
}

fn sample_review_context(ticket_content: &str) -> PrReviewContext {
    PrReviewContext {
        repo_root: PathBuf::from("/tmp/example-repo"),
        base_ref: "main".to_owned(),
        head_ref: "feat/docs-pack".to_owned(),
        pr_title: "  Harden   webhook\tsignature checks  ".to_owned(),
        pr_body: "\r\nSummary line.  \r\n\r\n\r\n  indented_code()\r\n\r\n".to_owned(),
        linked_docs: vec![
            LinkedDoc {
                id: "  ISSUE-412 ".to_owned(),
                title: "Verify  HMAC\nheaders".to_owned(),
                source: " linear ".to_owned(),
                content:
                    "Require constant-time digest checks.  \r\n\r\n\r\nReject missing signatures."
                        .to_owned(),
            },
            LinkedDoc {
                id: "RFC-007".to_owned(),
                title: "Webhook Security".to_owned(),
                source: "https://example.invalid/rfcs/007".to_owned(),
                content: ticket_content.to_owned(),
            },
        ],
        changed_paths_override: None,
        review_round: 1,
    }
}

fn sample_trigger(run_id: &str, review: PrReviewContext) -> Result<PrTrigger, KeyError> {
    Ok(PrTrigger::PrOpened(Box::new(PrEvent {
        run_id: RunId::parse(run_id)?,
        repo: "acme/service".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse("abc1234")?,
        author: "alice".to_owned(),
        context: review,
    })))
}

#[test]
fn pack_wires_into_engine_and_stores_full_audience_normalized_docs() -> TestResult {
    let observed = Arc::new(Mutex::new(None));
    let mut engine = PluginRegistry::minimal(PrOpenedRouter);
    engine.register_pack(DocsPluginPack::new())?;
    engine.add_analyzer(FullDocsConsumerAnalyzer::new(Arc::clone(&observed))?);

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let trigger = sample_trigger(
        "run-1",
        sample_review_context("Must rotate secrets quarterly."),
    )?;
    let dispatch = engine.handle_trigger(trigger, &policy)?;

    let report = dispatch
        .reviews
        .first()
        .ok_or("expected one review run report")?;
    assert_eq!(report.artifacts.len(), 1);

    let meta = report
        .artifacts
        .first()
        .ok_or("expected DocsBundleArtifact metadata")?;
    assert_eq!(meta.key, DocsBundleArtifact::key()?);
    assert_eq!(meta.schema_id, DocsBundleArtifact::schema_id()?);
    assert_eq!(meta.audience, Audience::Full);
    assert_eq!(meta.producer_plugin.as_str(), PLUGIN_ID);

    let bundle = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("full-scope analyzer should have observed DocsBundleArtifact")?;
    assert_eq!(bundle.docs.len(), 3);

    let pr_doc = bundle.docs.first().ok_or("missing PR description doc")?;
    assert_eq!(pr_doc.id, PR_DESCRIPTION_DOC_ID);
    assert_eq!(pr_doc.title, "Harden webhook signature checks");
    assert_eq!(pr_doc.source, PR_DESCRIPTION_SOURCE);
    assert_eq!(
        pr_doc.content,
        "# Harden webhook signature checks\n\nSummary line.\n\n  indented_code()"
    );

    let ticket = bundle.docs.get(1).ok_or("missing first linked doc")?;
    assert_eq!(ticket.id, "ISSUE-412");
    assert_eq!(ticket.title, "Verify HMAC headers");
    assert_eq!(ticket.source, "linear");
    assert_eq!(
        ticket.content,
        "## [ISSUE-412] Verify HMAC headers\n\n_Source: linear_\n\nRequire constant-time digest checks.\n\nReject missing signatures."
    );

    let rendered = render_docs_markdown(&bundle);
    assert!(rendered.contains("# Harden webhook signature checks"));
    assert!(rendered.contains("\n\n---\n\n## [ISSUE-412] Verify HMAC headers"));
    assert!(rendered.contains("## [RFC-007] Webhook Security"));
    Ok(())
}

#[test]
fn lean_only_analyzer_receives_audience_denied_and_scope_violation() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let trigger = sample_trigger("run-lean", sample_review_context("Steering doc body"))?;

    // Runtime read denial when a LeanOnly analyzer tries to read DocsBundleArtifact.
    let mut runtime_engine = PluginRegistry::minimal(PrOpenedRouter);
    runtime_engine.register_pack(DocsPluginPack::new())?;
    runtime_engine.add_analyzer(LeanSneakyAnalyzer::new(false)?);

    let runtime_err = runtime_engine
        .handle_trigger(trigger, &policy)
        .err()
        .ok_or("expected StoreError::AudienceDenied for LeanOnly analyzer")?;
    assert!(matches!(
        runtime_err,
        StageError::Store(StoreError::AudienceDenied {
            audience: Audience::Full,
            scope: ContextScope::LeanOnly,
            ..
        })
    ));

    // Pre-flight configuration rejection when a LeanOnly analyzer declares DocsBundleArtifact.
    let mut preflight_engine = PluginRegistry::minimal(PrOpenedRouter);
    preflight_engine.register_pack(DocsPluginPack::new())?;
    preflight_engine.add_analyzer(LeanSneakyAnalyzer::new(true)?);

    let preflight_err = preflight_engine
        .validate_configuration()
        .err()
        .ok_or("expected RequiredArtifactScopeViolation for LeanOnly analyzer")?;
    assert!(matches!(
        preflight_err,
        StageError::RequiredArtifactScopeViolation {
            audience: Audience::Full,
            scope: ContextScope::LeanOnly,
            ..
        }
    ));
    Ok(())
}

#[test]
fn cache_input_hash_hits_for_unchanged_docs_and_invalidates_on_ticket_change() -> TestResult {
    let cache = InMemoryGatherCache::new();
    let mut engine = PluginRegistry::minimal(PrOpenedRouter);
    engine.register_pack(DocsPluginPack::new())?;
    engine.set_gather_cache(cache.clone());

    let policy = Policy::<CodePrDomain>::new(GateMode::Active);

    // Run 1: cache miss and write.
    let run1 = engine.handle_trigger(
        sample_trigger("run-c1", sample_review_context("Ticket revision 1"))?,
        &policy,
    )?;
    let call1 = run1
        .reviews
        .first()
        .and_then(|r| r.gather.calls.first())
        .ok_or("missing gather call 1")?;
    assert!(!call1.from_cache);

    // Run 2: identical PR metadata and linked docs -> cache hit.
    let run2 = engine.handle_trigger(
        sample_trigger("run-c2", sample_review_context("Ticket revision 1"))?,
        &policy,
    )?;
    let call2 = run2
        .reviews
        .first()
        .and_then(|r| r.gather.calls.first())
        .ok_or("missing gather call 2")?;
    assert!(call2.from_cache);

    // Run 3: linked ticket body changed -> cache invalidated.
    let run3 = engine.handle_trigger(
        sample_trigger("run-c3", sample_review_context("Ticket revision 2"))?,
        &policy,
    )?;
    let call3 = run3
        .reviews
        .first()
        .and_then(|r| r.gather.calls.first())
        .ok_or("missing gather call 3")?;
    assert!(!call3.from_cache);

    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 2);
    assert_eq!(cache.writes(), 2);

    // Direct hash checks for pr_title, pr_body, and max_doc_bytes sensitivity.
    let unlimited = DocsGatherPlugin::new()?;
    let bounded = DocsGatherPlugin::new()?.with_max_doc_bytes(Some(128));
    let snapshot = policy.snapshot();
    let review_a = sample_review_context("Ticket revision 1");
    let mut review_title_changed = review_a.clone();
    review_title_changed.pr_title = "Different title".to_owned();
    let mut review_body_changed = review_a.clone();
    review_body_changed.pr_body = "Different body".to_owned();

    let ctx_a = RunMeta::from_plan(
        ReviewPlan {
            run_id: RunId::parse("hash-a")?,
            subject: SubjectKey::parse("github:acme/service#42")?,
            revision: RevisionKey::parse("abc1234")?,
            review: review_a,
        },
        snapshot.clone(),
    );
    let ctx_title = RunMeta::from_plan(
        ReviewPlan {
            run_id: RunId::parse("hash-b")?,
            subject: SubjectKey::parse("github:acme/service#42")?,
            revision: RevisionKey::parse("abc1234")?,
            review: review_title_changed,
        },
        snapshot.clone(),
    );
    let ctx_body = RunMeta::from_plan(
        ReviewPlan {
            run_id: RunId::parse("hash-c")?,
            subject: SubjectKey::parse("github:acme/service#42")?,
            revision: RevisionKey::parse("abc1234")?,
            review: review_body_changed,
        },
        snapshot,
    );

    let hash_a = unlimited
        .cache_input_hash(&ctx_a)
        .ok_or("expected Some(ContentHash)")?;
    let hash_bounded = bounded
        .cache_input_hash(&ctx_a)
        .ok_or("expected Some(ContentHash)")?;
    let hash_title = unlimited
        .cache_input_hash(&ctx_title)
        .ok_or("expected Some(ContentHash)")?;
    let hash_body = unlimited
        .cache_input_hash(&ctx_body)
        .ok_or("expected Some(ContentHash)")?;

    assert_ne!(hash_a, hash_bounded);
    assert_ne!(hash_a, hash_title);
    assert_ne!(hash_a, hash_body);
    Ok(())
}

#[test]
fn configurable_max_doc_bytes_is_unlimited_by_default_and_utf8_safe() -> TestResult {
    let plugin = DocsGatherPlugin::new()?;
    assert_eq!(plugin.max_doc_bytes(), None);

    let large_body = "a".repeat(120_000);
    let mut review = sample_review_context(&large_body);
    review.pr_body = large_body;
    let unlimited = build_docs_bundle(&review, None);
    let pr_doc = unlimited.docs.first().ok_or("missing PR doc")?;
    assert!(pr_doc.content.len() > 120_000);

    // UTF-8 multi-byte boundary safety across tight and standard limits.
    let emoji_review = PrReviewContext {
        repo_root: PathBuf::from("/tmp/example-repo"),
        base_ref: "main".to_owned(),
        head_ref: "head".to_owned(),
        pr_title: "🦀🦀🦀🦀🦀".to_owned(),
        pr_body: "日本語テキスト🦀🦀🦀".to_owned(),
        linked_docs: vec![LinkedDoc {
            id: "SPEC-1".to_owned(),
            title: "Unicode".to_owned(),
            source: "docs".to_owned(),
            content: "🦀".repeat(40),
        }],
        changed_paths_override: None,
        review_round: 1,
    };

    for limit in [0_usize, 1, 4, 11, 12, 24, 48] {
        let bounded = build_docs_bundle(&emoji_review, Some(limit));
        for doc in &bounded.docs {
            assert!(
                doc.content.len() <= limit,
                "limit={limit}, actual_len={}",
                doc.content.len()
            );
        }
    }

    let bounded_with_marker = build_docs_bundle(&emoji_review, Some(40));
    let spec_doc = bounded_with_marker.docs.get(1).ok_or("missing spec doc")?;
    assert!(spec_doc.content.ends_with("[truncated]"));
    assert!(spec_doc.content.len() <= 40);

    // Pack configuration propagates max_doc_bytes through engine registration.
    let observed = Arc::new(Mutex::new(None));
    let mut engine = PluginRegistry::minimal(PrOpenedRouter);
    let pack = DocsPluginPack::new().with_max_doc_bytes(Some(32));
    assert_eq!(pack.max_doc_bytes(), Some(32));
    engine.register_pack(pack)?;
    engine.add_analyzer(FullDocsConsumerAnalyzer::new(Arc::clone(&observed))?);
    engine.handle_trigger(
        sample_trigger("run-bounded", emoji_review)?,
        &Policy::<CodePrDomain>::new(GateMode::Active),
    )?;
    let observed_bundle = observed
        .lock()
        .map_err(|_| "observed mutex poisoned")?
        .clone()
        .ok_or("missing observed bundle")?;
    for doc in &observed_bundle.docs {
        assert!(doc.content.len() <= 32);
    }
    Ok(())
}

#[test]
fn empty_pr_metadata_omits_synthetic_pr_description_doc() -> TestResult {
    let review = PrReviewContext {
        repo_root: PathBuf::from("/tmp/example-repo"),
        base_ref: "main".to_owned(),
        head_ref: "head".to_owned(),
        pr_title: "   \t ".to_owned(),
        pr_body: "\r\n  \n".to_owned(),
        linked_docs: vec![LinkedDoc {
            id: String::new(),
            title: String::new(),
            source: String::new(),
            content: "Steering guidance.".to_owned(),
        }],
        changed_paths_override: None,
        review_round: 1,
    };

    let bundle = build_docs_bundle(&review, None);
    assert_eq!(bundle.docs.len(), 1);
    let only_doc = bundle.docs.first().ok_or("missing linked doc")?;
    assert_eq!(only_doc.content, "## Linked Document\n\nSteering guidance.");
    Ok(())
}
