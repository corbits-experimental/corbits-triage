//! End-to-end integration tests for `plugin-review-pack` wired with `PluginRegistry`,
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
#[path = "../../../tests/shell_fixture.rs"]
mod shell_fixture;
use plugin_review_pack::{
    AnalyzerSpec, PLUGIN_ID_INTENT, PLUGIN_ID_LOGIC, PLUGIN_ID_SECURITY, ReviewPluginPack,
    default_analyzer_specs,
};
use serde::{Deserialize, Serialize};
use shell_fixture::{FixtureShell, reply};
use triage_git::CodePrDomain;
use triage_git::domain::{LinkedDoc, PrEvent, PrReviewContext, PrTrigger};
use triage_llm::shell::MockIsolation;
use triage_llm::{ChatRequest, MockLlmClient, TokenUsage};
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience, ContextSection,
};
use triage_proto::domain::{GateMode, Policy};
use triage_proto::hooks::StageError;
use triage_proto::isolation::{IsolationPolicy, NetworkPolicy};
use triage_proto::keys::{KeyError, PluginId, PluginVersion, RevisionKey, RunId};
use triage_proto::registry::PluginRegistry;
use triage_proto::stages::{GatherPlugin, RunMeta};
use triage_runtime::Review as _;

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

struct VerifierFixture {
    repo: TempGitRepo,
    base_sha: String,
    head_sha: String,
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

    Ok(VerifierFixture {
        repo,
        base_sha,
        head_sha,
    })
}

fn find_spec(plugin_id: &str) -> Result<AnalyzerSpec, Box<dyn std::error::Error>> {
    default_analyzer_specs()?
        .into_iter()
        .find(|s| s.plugin_id == plugin_id)
        .ok_or_else(|| format!("missing spec {plugin_id}").into())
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
    let client = Arc::new(MockLlmClient::new(vec![
        reply("triage done", TokenUsage::default()),
        reply("triage done", TokenUsage::default()),
        reply(
            "triage summary 'Clean review.' && triage done",
            TokenUsage::default(),
        ),
    ]));
    let isolation = Arc::new(FixtureShell(fixture.repo.path().into()));
    let mut lean_spec = find_spec(PLUGIN_ID_SECURITY)?;
    lean_spec.scope = triage_proto::artifact::ContextScope::LeanOnly;
    let mut engine = PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router())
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
    assert!(lean.contains("Changed Files, Dependency Deltas, Code Graph\n"));
    assert!(!lean.contains("Git & Stack Lineage"));
    assert!(!lean.contains("Empty Section"));
    assert!(lean.contains("## Dependency Deltas\n| cargo | serde | 1.0 |"));
    assert!(lean.contains("## Code Graph\nLanguages loaded: rust"));
    assert!(!lean.contains("## Empty Section"));
    assert!(!lean.contains("## Architecture Notes"));
    assert!(!lean.contains("Service owns port validation."));

    // Full lens shares byte-identical lean prefix, then Linked Context Documents, then Full sections.
    assert!(full.starts_with(lean));
    assert!(full.contains("## Git & Stack Lineage"));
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

    let rejected = PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router()).with_pack(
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
        PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router()).with_pack(
            ReviewPluginPack::new(Arc::clone(&client), allowlist_isolation, "qwen4-35b-a3b"),
        ),
        Err(StageError::InvalidPipelineConfiguration { .. })
    ));

    // Explicitly opting into network egress accepts PublicNoPrivateIps.
    let _allowed_engine = PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router())
        .with_pack(
            ReviewPluginPack::new(Arc::clone(&client), public_isolation, "qwen4-35b-a3b")
                .with_allow_network(true),
        )?;

    // Default read-only offline isolation (NetworkPolicy::Denied) succeeds without opt-in.
    let offline_isolation: Arc<dyn triage_proto::Isolation> =
        Arc::new(MockIsolation::new(Vec::new()));
    let _offline_engine =
        PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router()).with_pack(
            ReviewPluginPack::new(client, offline_isolation, "qwen4-35b-a3b"),
        )?;
    Ok(())
}

#[test]
fn followup_review_round_appends_user_prompt_focus_without_mutating_system_prefix() -> TestResult {
    let fixture = build_verifier_fixture_repo("followup-round")?;
    let client = Arc::new(MockLlmClient::new(vec![
        reply("triage done", TokenUsage::default()),
        reply(
            "triage summary 'Round 1 clean.' && triage done",
            TokenUsage::default(),
        ),
        reply("triage done", TokenUsage::default()),
        reply(
            "triage summary 'Round 2 clean.' && triage done",
            TokenUsage::default(),
        ),
    ]));
    let isolation = Arc::new(FixtureShell(fixture.repo.path().into()));
    let engine = PluginRegistry::<CodePrDomain>::minimal(GitHubPluginPack::router())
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
        .filter(|req| {
            req.messages
                .get(1)
                .is_some_and(|m| m.content.contains("Line-by-Line Logic"))
        })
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
    assert!(!r1_user.contains("Follow-up review"));
    assert!(r2_user.contains("Follow-up review round 2"));
    Ok(())
}
