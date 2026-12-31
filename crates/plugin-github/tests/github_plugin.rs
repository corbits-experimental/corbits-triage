use std::path::PathBuf;

use plugin_github::{
    AnchorAndVerdictRatchetHook, GitHubActionPlanner, GitHubEventRouter, GitHubPluginPack,
    format_pr_subject, parse_pr_subject,
};
use serde::{Deserialize, Serialize};
use triage_git::CodePrDomain;
use triage_git::artifacts::{DiffArtifact, FlowchartArtifact};
use triage_git::diff::parse_unified_diff;
use triage_git::domain::{
    ChatMentionEvent, CiConclusion, CodeAnchor, CodeFix, CronTickEvent, PrBlockingPolicy,
    PrDeliveryMode, PrEvent, PrFindingExt, PrOutboundAction, PrOutcome, PrPolicyExt,
    PrReviewContext, PrSeverity, PrSignalKind, PrTrigger, PrWorkflowRequest, ReviewCommentEvent,
};
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience, ContextScope,
    StoreError,
};
use triage_proto::domain::{
    AnalyzerOutput, ExecutionMode, Finding, GateMode, Policy, RuleMode, RulePolicy,
};
use triage_proto::hooks::StageError;
use triage_proto::keys::{
    ArtifactKey, Fingerprint, KeyError, PluginId, PluginVersion, RevisionKey, RuleId, RunId,
    SubjectKey,
};
use triage_proto::registry::PluginRegistry;
use triage_proto::stages::{
    ActionVisibility, Analyzer, AnchorPlacement, Brief, BriefFinding, BriefStageInput,
    BriefSynthesizer, GatherPlugin, ReadOnlyContext, RouteCommand, RunMeta, SuppressionReason,
};
use triage_runtime::Review as _;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SAMPLE_DIFF: &str = "\
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,3 +1,30 @@
 fn existing() {}
+fn added_1() {}
+fn added_2() {}
+fn added_3() {}
+fn added_4() {}
+fn added_5() {}
+fn added_6() {}
+fn added_7() {}
+fn added_8() {}
+fn added_9() {}
+fn added_10() {}
+fn added_11() {}
+fn added_12() {}
+fn added_13() {}
+fn added_14() {}
+fn added_15() {}
+fn added_16() {}
+fn added_17() {}
+fn added_18() {}
+fn added_19() {}
+fn added_20() {}
+fn added_21() {}
+fn added_22() {}
+fn added_23() {}
+fn added_24() {}
+fn added_25() {}
+fn added_26() {}
+fn added_27() {}
 fn tail() {}
";

struct FixtureGather {
    plugin_id: PluginId,
    version: PluginVersion,
    diff: Option<DiffArtifact>,
    flowchart: Option<FlowchartArtifact>,
}

impl GatherPlugin<CodePrDomain> for FixtureGather {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        let mut out = Vec::new();
        if self.diff.is_some() {
            out.push(DiffArtifact::descriptor()?);
        }
        if self.flowchart.is_some() {
            out.push(FlowchartArtifact::descriptor()?);
        }
        Ok(out)
    }

    fn gather(&self, _meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        if let Some(diff) = &self.diff {
            builder.put(diff)?;
        }
        if let Some(chart) = &self.flowchart {
            builder.put(chart)?;
        }
        Ok(builder.finish())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WrongSchemaDiffArtifact {
    raw: String,
}

impl ArtifactSpec for WrongSchemaDiffArtifact {
    const PLUGIN: &'static str = "triage.git";
    const NAME: &'static str = "diff";
    const SCHEMA: &'static str = "triage.git.diff.v99";
    const AUDIENCE: Audience = Audience::Lean;
}

struct WrongSchemaDiffGather {
    plugin_id: PluginId,
    version: PluginVersion,
}

impl GatherPlugin<CodePrDomain> for WrongSchemaDiffGather {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![WrongSchemaDiffArtifact::descriptor()?])
    }

    fn gather(&self, _meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        builder.put(&WrongSchemaDiffArtifact {
            raw: "corrupted-schema".to_owned(),
        })?;
        Ok(builder.finish())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WrongSchemaFlowchartArtifact {
    raw: String,
}

impl ArtifactSpec for WrongSchemaFlowchartArtifact {
    const PLUGIN: &'static str = "triage.git";
    const NAME: &'static str = "flowchart";
    const SCHEMA: &'static str = "triage.git.flowchart.v99";
    const AUDIENCE: Audience = Audience::Renderable;
}

struct WrongSchemaFlowchartGather {
    plugin_id: PluginId,
    version: PluginVersion,
}

impl GatherPlugin<CodePrDomain> for WrongSchemaFlowchartGather {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![WrongSchemaFlowchartArtifact::descriptor()?])
    }

    fn gather(&self, _meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        builder.put(&WrongSchemaFlowchartArtifact {
            raw: "corrupted-flowchart-schema".to_owned(),
        })?;
        Ok(builder.finish())
    }
}

struct StaticAnalyzer {
    plugin_id: PluginId,
    version: PluginVersion,
    findings: Vec<Finding<CodePrDomain>>,
}

impl Analyzer<CodePrDomain> for StaticAnalyzer {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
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
        Ok(Vec::new())
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        _artifacts: triage_proto::artifact::ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        Ok(AnalyzerOutput {
            plugin_id: self.plugin_id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings: self.findings.clone(),
            ruled_out: Vec::new(),
            notes: Vec::new(),
            skipped: false,
            incomplete: None,
        })
    }
}

struct StubSynthesizer {
    incomplete: Option<String>,
    initial_blocking: bool,
    initial_outcome: PrOutcome,
    summary: String,
}

impl StubSynthesizer {
    fn pass() -> Self {
        Self {
            incomplete: None,
            initial_blocking: false,
            initial_outcome: PrOutcome::Pass,
            summary: "Automated review completed.".to_owned(),
        }
    }
}

impl BriefSynthesizer<CodePrDomain> for StubSynthesizer {
    fn synthesize(
        &self,
        input: &BriefStageInput<CodePrDomain>,
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<Brief<CodePrDomain>, StageError> {
        let findings = input
            .findings
            .iter()
            .map(|f| BriefFinding {
                finding: f.clone(),
                effective_mode: RuleMode::Comment,
                weight_bps: RulePolicy::DEFAULT_WEIGHT_BPS,
                placement: f
                    .anchor
                    .clone()
                    .map_or(AnchorPlacement::Unanchored, AnchorPlacement::Anchored),
            })
            .collect();
        Ok(Brief {
            incomplete: self.incomplete.clone(),
            blocking: self.initial_blocking,
            outcome: self.initial_outcome.clone(),
            summary: self.summary.clone(),
            findings,
            open_questions: Vec::new(),
            renderable_keys: ctx.view(ContextScope::Full).list_renderable_keys(),
            failed_analyzers: input.failed_analyzers.clone(),
        })
    }
}

fn sample_diff_artifact() -> DiffArtifact {
    DiffArtifact {
        base_ref: "main".to_owned(),
        head_ref: "abc1234".to_owned(),
        diff: parse_unified_diff(SAMPLE_DIFF),
    }
}

fn sample_flowchart() -> FlowchartArtifact {
    FlowchartArtifact {
        title: "Change Flow".to_owned(),
        mermaid: "flowchart LR\n  A[src/lib.rs] --> B[tests]".to_owned(),
    }
}

fn sample_pr_event(run: &str) -> Result<PrEvent, Box<dyn std::error::Error>> {
    Ok(PrEvent {
        run_id: RunId::parse(run)?,
        repo: "acme/app".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse("deadbeef42")?,
        author: "alice".to_owned(),
        context: PrReviewContext {
            repo_root: PathBuf::from("."),
            base_ref: "main".to_owned(),
            head_ref: "deadbeef42".to_owned(),
            pr_title: "Add handler".to_owned(),
            pr_body: "Implements handler".to_owned(),
            linked_docs: Vec::new(),
            changed_paths_override: None,
            review_round: 1,
        },
    })
}

fn make_finding(
    rule: &str,
    title: &str,
    severity: PrSeverity,
    anchor: Option<CodeAnchor>,
) -> Result<Finding<CodePrDomain>, Box<dyn std::error::Error>> {
    let rule_id = RuleId::parse(rule)?;
    let location = anchor.as_ref().map_or_else(
        || format!("unanchored:{title}"),
        |a| format!("{}:{}-{}", a.path, a.start_line, a.end_line),
    );
    Ok(Finding {
        fingerprint: Fingerprint::derive(&rule_id, "acme/app#42", &location),
        rule_id,
        title: title.to_owned(),
        summary: format!("Details for {title}"),
        anchor,
        confidence_bps: 9_000,
        ext: PrFindingExt {
            kind: PrSignalKind::Defect,
            severity,
            evidence: format!("evidence:{title}"),
            fixes: vec![CodeFix {
                description: "Replace line".to_owned(),
                replacement: "fn fixed() {}".to_owned(),
            }],
        },
    })
}

fn build_engine(
    findings: Vec<Finding<CodePrDomain>>,
    include_flowchart_artifact: bool,
    synth: StubSynthesizer,
    pack: GitHubPluginPack,
) -> Result<PluginRegistry<CodePrDomain>, Box<dyn std::error::Error>> {
    let engine = PluginRegistry::minimal(GitHubEventRouter::new())
        .with_gather_plugin(FixtureGather {
            plugin_id: PluginId::parse("triage.git")?,
            version: PluginVersion::parse("1.0.0")?,
            diff: Some(sample_diff_artifact()),
            flowchart: include_flowchart_artifact.then(sample_flowchart),
        })
        .with_analyzer(StaticAnalyzer {
            plugin_id: PluginId::parse("triage.lint")?,
            version: PluginVersion::parse("1.0.0")?,
            findings,
        })
        .with_brief_synthesizer(synth)
        .with_pack(pack)?;
    Ok(engine)
}

fn sample_four_findings() -> Result<Vec<Finding<CodePrDomain>>, Box<dyn std::error::Error>> {
    Ok(vec![
        make_finding(
            "triage.lint/f1",
            "Finding 1",
            PrSeverity::Medium,
            Some(CodeAnchor::single_line("src/lib.rs", 3)),
        )?,
        make_finding(
            "triage.lint/f2",
            "Finding 2",
            PrSeverity::Medium,
            Some(CodeAnchor::single_line("src/lib.rs", 4)),
        )?,
        make_finding(
            "triage.lint/f3",
            "Finding 3",
            PrSeverity::Medium,
            Some(CodeAnchor::single_line("src/lib.rs", 5)),
        )?,
        make_finding("triage.lint/f4", "Unanchored 4", PrSeverity::Low, None)?,
    ])
}

#[test]
fn subject_format_and_parse_round_trip() -> TestResult {
    let subject = format_pr_subject("acme/app", 77)?;
    assert_eq!(subject.as_str(), "github:acme/app#77");
    let (repo, pr_number) = parse_pr_subject(&subject)?;
    assert_eq!(repo, "acme/app");
    assert_eq!(pr_number, 77);

    assert!(format_pr_subject("missing-slash", 1).is_err());
    assert!(format_pr_subject("acme/app", 0).is_err());
    assert!(format_pr_subject("acme/bad repo", 1).is_err());
    Ok(())
}

#[test]
fn routes_pr_opened_synchronized_and_review_comments() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let engine = PluginRegistry::minimal(GitHubPluginPack::router());

    let opened = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-open")?)),
        &policy,
    )?;
    assert_eq!(opened.reviews.len(), 1);
    let open_review = opened.reviews.first().ok_or("missing open review")?;
    assert_eq!(open_review.subject.as_str(), "github:acme/app#42");
    assert_eq!(open_review.revision.as_str(), "deadbeef42");
    assert_eq!(open_review.run_id.as_str(), "run-open");

    let synced = engine.handle_trigger(
        PrTrigger::PrSynchronized(Box::new(sample_pr_event("run-sync")?)),
        &policy,
    )?;
    assert_eq!(synced.reviews.len(), 1);

    let ignored = engine.handle_trigger(
        PrTrigger::ReviewComment(ReviewCommentEvent {
            repo: "acme/app".to_owned(),
            pr_number: 42,
            comment_id: 101,
            author: "bob".to_owned(),
            body: "Looks good to me!".to_owned(),
            anchor: None,
        }),
        &policy,
    )?;
    assert_eq!(ignored.reviews.len(), 0);
    assert_eq!(ignored.ignored_reasons.len(), 1);

    let near_miss = engine.handle_trigger(
        PrTrigger::ReviewComment(ReviewCommentEvent {
            repo: "acme/app".to_owned(),
            pr_number: 42,
            comment_id: 102,
            author: "bob".to_owned(),
            body: "@triage rerunning later".to_owned(),
            anchor: None,
        }),
        &policy,
    )?;
    assert_eq!(near_miss.reviews.len(), 0);
    assert_eq!(near_miss.ignored_reasons.len(), 1);

    let rerun = engine.handle_trigger(
        PrTrigger::ReviewComment(ReviewCommentEvent {
            repo: "acme/app".to_owned(),
            pr_number: 42,
            comment_id: 205,
            author: "bob".to_owned(),
            body: "  @triage rerun please".to_owned(),
            anchor: None,
        }),
        &policy,
    )?;
    assert_eq!(rerun.reviews.len(), 1);
    let rerun_report = rerun.reviews.first().ok_or("missing rerun review")?;
    assert_eq!(rerun_report.subject.as_str(), "github:acme/app#42");
    assert_eq!(rerun_report.run_id.as_str(), "rerun-comment-205");
    assert_eq!(rerun_report.revision.as_str(), "comment-205");

    let mut bad_event = sample_pr_event("run-bad")?;
    bad_event.pr_number = 0;
    assert!(
        engine
            .handle_trigger(PrTrigger::PrOpened(Box::new(bad_event)), &policy)
            .is_err()
    );
    Ok(())
}

#[test]
fn routes_slack_mention_and_cron_tick_bypassing_pr_review() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let engine = PluginRegistry::minimal(GitHubEventRouter::new());

    let slack = engine.handle_trigger(
        PrTrigger::ChatMention(ChatMentionEvent {
            channel_id: "C123".to_owned(),
            thread_ts: "1700000000.0001".to_owned(),
            user_id: "U999".to_owned(),
            text: "please check latest PR".to_owned(),
        }),
        &policy,
    )?;
    assert_eq!(slack.reviews.len(), 0);
    assert_eq!(slack.direct_outbound.len(), 1);
    assert!(matches!(
        slack.direct_outbound.first(),
        Some(PrOutboundAction::DirectReply {
            channel_id,
            thread_ts,
            ..
        }) if channel_id == "C123" && thread_ts == "1700000000.0001"
    ));
    assert_eq!(
        slack.started_workflows,
        vec![PrWorkflowRequest::PickChangeRequest {
            channel_id: "C123".to_owned(),
            thread_ts: "1700000000.0001".to_owned(),
            requester: "U999".to_owned(),
            prompt: "please check latest PR".to_owned(),
        }]
    );

    let cron = engine.handle_trigger(
        PrTrigger::CronTick(CronTickEvent {
            schedule_id: "nightly-improve".to_owned(),
            tick_unix_secs: 1_750_000_000,
        }),
        &policy,
    )?;
    assert_eq!(cron.reviews.len(), 0);
    assert_eq!(
        cron.started_workflows,
        vec![PrWorkflowRequest::RunImprove {
            trigger_id: "nightly-improve".to_owned(),
            tick_unix_secs: 1_750_000_000,
        }]
    );
    Ok(())
}

#[test]
fn ratchet_validates_anchors_propagates_store_error_and_protects_hidden_findings() -> TestResult {
    let findings = vec![
        make_finding(
            "triage.lint/in-hunk",
            "In Hunk",
            PrSeverity::Medium,
            Some(CodeAnchor::single_line("src/lib.rs", 5)),
        )?,
        make_finding(
            "triage.lint/out-of-hunk",
            "Out of Hunk",
            PrSeverity::High,
            Some(CodeAnchor::single_line("src/lib.rs", 500)),
        )?,
        make_finding("triage.lint/no-anchor", "Unanchored", PrSeverity::Low, None)?,
        make_finding(
            "triage.lint/shadow-rule",
            "Hidden Shadow",
            PrSeverity::Critical,
            Some(CodeAnchor::single_line("src/lib.rs", 999)),
        )?,
        make_finding(
            "triage.lint/disabled-rule",
            "Hidden Disabled",
            PrSeverity::Critical,
            Some(CodeAnchor::single_line("src/lib.rs", 998)),
        )?,
    ];

    let policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(
            RuleId::parse("triage.lint/shadow-rule")?,
            RulePolicy::new(RuleMode::Shadow, 10_000),
        )
        .with_exact_rule(
            RuleId::parse("triage.lint/disabled-rule")?,
            RulePolicy::new(RuleMode::Disabled, 10_000),
        );

    let engine = build_engine(
        findings,
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let report = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-anchors")?)),
        &policy,
    )?;
    let review = report.reviews.first().ok_or("missing review")?;
    let brief = review.brief.as_ref().ok_or("missing brief")?;

    assert!(matches!(
        brief.findings.first().map(|f| &f.placement),
        Some(AnchorPlacement::Anchored(a)) if a.path == "src/lib.rs" && a.start_line == 5
    ));
    assert!(matches!(
        brief.findings.get(1).map(|f| &f.placement),
        Some(AnchorPlacement::SummaryOnly { reason }) if reason.contains("outside diff hunks")
    ));
    assert!(matches!(
        brief.findings.get(2).map(|f| &f.placement),
        Some(AnchorPlacement::Unanchored)
    ));
    assert!(
        brief.open_questions.is_empty(),
        "internal anchor-demotion diagnostics must not pollute brief.open_questions: {:?}",
        brief.open_questions
    );

    let mut bad_engine = PluginRegistry::minimal(GitHubEventRouter::new())
        .with_gather_plugin(WrongSchemaDiffGather {
            plugin_id: PluginId::parse("triage.git")?,
            version: PluginVersion::parse("1.0.0")?,
        })
        .with_brief_synthesizer(StubSynthesizer::pass());
    bad_engine
        .brief_hooks
        .add_post(AnchorAndVerdictRatchetHook::new());

    let err = bad_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-store-err")?)),
        &policy,
    );
    assert!(matches!(err, Err(StageError::Hook(ref h)) if h.message.contains("schema mismatch")));
    Ok(())
}

#[test]
fn advisory_only_never_sets_blocking_true() -> TestResult {
    let block_rule = RuleId::parse("triage.lint/block-rule")?;
    let findings = vec![make_finding(
        block_rule.as_str(),
        "Blocking Issue",
        PrSeverity::Critical,
        Some(CodeAnchor::single_line("src/lib.rs", 3)),
    )?];
    let advisory_policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(block_rule, RulePolicy::new(RuleMode::Block, 10_000))
        .with_ext(PrPolicyExt {
            blocking_policy: PrBlockingPolicy::AdvisoryOnly,
            ..PrPolicyExt::default()
        });
    let synth_blocking = StubSynthesizer {
        incomplete: None,
        initial_blocking: true,
        initial_outcome: PrOutcome::AuthorFix,
        summary: "Test".to_owned(),
    };
    let engine = build_engine(findings, false, synth_blocking, GitHubPluginPack::new())?;
    let rep = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-advisory")?)),
        &advisory_policy,
    )?;
    let review = rep.reviews.first().ok_or("missing review")?;
    let brief = review.brief.as_ref().ok_or("missing brief")?;
    assert!(!brief.blocking);
    assert_eq!(brief.outcome, PrOutcome::AuthorFix);
    let gate = review.action_gate.as_ref().ok_or("missing gate")?;
    assert!(gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::Neutral,
            ..
        }
    )));
    Ok(())
}

#[test]
fn block_rules_only_and_escalate_critical_policies() -> TestResult {
    let block_rule = RuleId::parse("triage.lint/block-rule")?;
    let block_only_policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(block_rule.clone(), RulePolicy::new(RuleMode::Block, 10_000))
        .with_ext(PrPolicyExt {
            blocking_policy: PrBlockingPolicy::BlockRulesOnly,
            ..PrPolicyExt::default()
        });

    let block_engine = build_engine(
        vec![make_finding(
            block_rule.as_str(),
            "Block Rule Hit",
            PrSeverity::Low,
            Some(CodeAnchor::single_line("src/lib.rs", 3)),
        )?],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let block_rep = block_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-block-yes")?)),
        &block_only_policy,
    )?;
    let block_brief = block_rep
        .reviews
        .first()
        .and_then(|r| r.brief.as_ref())
        .ok_or("missing brief")?;
    assert!(block_brief.blocking);
    assert_eq!(block_brief.outcome, PrOutcome::AuthorFix);

    let crit_engine = build_engine(
        vec![make_finding(
            "triage.lint/crit-comment",
            "Critical Comment",
            PrSeverity::Critical,
            Some(CodeAnchor::single_line("src/lib.rs", 4)),
        )?],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let crit_block_only = crit_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-block-no")?)),
        &block_only_policy,
    )?;
    let crit_no_block = crit_block_only
        .reviews
        .first()
        .and_then(|r| r.brief.as_ref())
        .ok_or("missing brief")?;
    assert!(!crit_no_block.blocking);

    let escalate_policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        blocking_policy: PrBlockingPolicy::EscalateCritical,
        ..PrPolicyExt::default()
    });
    let crit_escalated = crit_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-escalate-yes")?)),
        &escalate_policy,
    )?;
    let brief_escalated = crit_escalated
        .reviews
        .first()
        .and_then(|r| r.brief.as_ref())
        .ok_or("missing brief")?;
    assert!(brief_escalated.blocking);

    let high_engine = build_engine(
        vec![make_finding(
            "triage.lint/high-comment",
            "High Comment",
            PrSeverity::High,
            Some(CodeAnchor::single_line("src/lib.rs", 5)),
        )?],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let high_rep = high_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-escalate-no")?)),
        &escalate_policy,
    )?;
    let brief_high = high_rep
        .reviews
        .first()
        .and_then(|r| r.brief.as_ref())
        .ok_or("missing brief")?;
    assert!(!brief_high.blocking);
    Ok(())
}

#[test]
fn delivery_mode_inline_only_and_none_record_explicit_drops_and_ci_check() -> TestResult {
    let engine = build_engine(
        sample_four_findings()?,
        true,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;

    let inline_policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::InlineOnly,
        max_inline_comments: Some(2),
        emit_ci_check: true,
        ..PrPolicyExt::default()
    });
    let rep_inline = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-inline-only")?)),
        &inline_policy,
    )?;
    let gate_inline = rep_inline
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;
    assert_eq!(
        gate_inline
            .emitted
            .iter()
            .filter(|a| matches!(a, PrOutboundAction::InlineComment { .. }))
            .count(),
        2
    );
    assert_eq!(
        gate_inline
            .emitted
            .iter()
            .filter(|a| matches!(a, PrOutboundAction::SummaryComment { .. }))
            .count(),
        0
    );
    assert_eq!(
        gate_inline
            .emitted
            .iter()
            .filter(|a| matches!(a, PrOutboundAction::CheckRun { .. }))
            .count(),
        1
    );
    assert_eq!(gate_inline.dropped.len(), 2);
    assert!(
        gate_inline
            .dropped
            .iter()
            .all(|d| matches!(d.reason, SuppressionReason::PlannerDropped { .. }))
    );

    let none_policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::None,
        emit_ci_check: true,
        ..PrPolicyExt::default()
    });
    let rep_none = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-none-check")?)),
        &none_policy,
    )?;
    let gate_none = rep_none
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;
    assert_eq!(gate_none.emitted.len(), 1);
    assert!(matches!(
        gate_none.emitted.first(),
        Some(PrOutboundAction::CheckRun {
            conclusion: CiConclusion::Neutral,
            ..
        })
    ));
    assert_eq!(gate_none.dropped.len(), 4);
    Ok(())
}

#[test]
fn delivery_mode_summary_only_and_both_preserve_every_finding() -> TestResult {
    let engine = build_engine(
        sample_four_findings()?,
        true,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;

    let summary_policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::SummaryOnly,
        emit_ci_check: false,
        ..PrPolicyExt::default()
    });
    let rep_summary = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-summary-only")?)),
        &summary_policy,
    )?;
    let gate_summary = rep_summary
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;
    assert_eq!(gate_summary.emitted.len(), 1);
    assert_eq!(gate_summary.dropped.len(), 0);
    let Some(PrOutboundAction::SummaryComment {
        body,
        include_flowchart,
        ..
    }) = gate_summary.emitted.first()
    else {
        return Err("expected SummaryComment".into());
    };
    assert!(*include_flowchart);
    assert!(body.contains("Finding 1"));
    assert!(body.contains("Finding 2"));
    assert!(body.contains("Finding 3"));
    assert!(body.contains("Unanchored 4"));

    let both_policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::Both,
        max_inline_comments: Some(1),
        emit_ci_check: true,
        ..PrPolicyExt::default()
    });
    let rep_both = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-both")?)),
        &both_policy,
    )?;
    let gate_both = rep_both
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;
    assert_eq!(gate_both.dropped.len(), 0);
    assert_eq!(
        gate_both
            .emitted
            .iter()
            .filter(|a| matches!(a, PrOutboundAction::InlineComment { .. }))
            .count(),
        1
    );
    let summary_body = gate_both
        .emitted
        .iter()
        .find_map(|a| match a {
            PrOutboundAction::SummaryComment { body, .. } => Some(body.as_str()),
            _ => None,
        })
        .ok_or("missing summary in Both mode")?;
    assert!(summary_body.contains("Finding 2"));
    assert!(summary_body.contains("Finding 3"));
    assert!(summary_body.contains("Unanchored 4"));
    assert!(summary_body.contains("overflowed inline comment cap (1)"));
    Ok(())
}

#[test]
fn unlimited_inline_comments_emits_every_anchored_finding() -> TestResult {
    let mut findings = Vec::new();
    for line in 2..=26 {
        findings.push(make_finding(
            &format!("triage.lint/rule-{line}"),
            &format!("Issue on line {line}"),
            PrSeverity::Low,
            Some(CodeAnchor::single_line("src/lib.rs", line)),
        )?);
    }
    let engine = build_engine(
        findings,
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::InlineOnly,
        max_inline_comments: None,
        emit_ci_check: false,
        ..PrPolicyExt::default()
    });
    let report = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-unlimited")?)),
        &policy,
    )?;
    let gate = report
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;
    assert_eq!(gate.emitted.len(), 25);
    assert_eq!(gate.dropped.len(), 0);
    Ok(())
}

#[test]
fn auto_merge_emits_on_zero_visible_findings_pass() -> TestResult {
    let auto_merge_policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(
            RuleId::parse("triage.lint/shadow-only")?,
            RulePolicy::new(RuleMode::Shadow, 10_000),
        )
        .with_ext(PrPolicyExt {
            delivery_mode: PrDeliveryMode::None,
            emit_ci_check: true,
            auto_merge_on_clean: true,
            ..PrPolicyExt::default()
        });

    let shadow_finding = vec![make_finding(
        "triage.lint/shadow-only",
        "Shadow Note",
        PrSeverity::Info,
        Some(CodeAnchor::single_line("src/lib.rs", 3)),
    )?];
    let clean_engine = build_engine(
        shadow_finding,
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let clean_rep = clean_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-automerge-clean")?)),
        &auto_merge_policy,
    )?;
    let clean_gate = clean_rep
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;
    assert!(clean_gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::AutoMerge {
            repo,
            pr_number: 42,
            ..
        } if repo == "acme/app"
    )));
    assert!(clean_gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::Success,
            ..
        }
    )));

    let stopped = build_engine(
        Vec::new(),
        false,
        StubSynthesizer {
            incomplete: Some("interrupted".into()),
            ..StubSynthesizer::pass()
        },
        GitHubPluginPack::new(),
    )?
    .handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("incomplete-brief")?)),
        &auto_merge_policy,
    )?;
    let review = stopped.reviews.first().ok_or("missing review")?;
    let actions = &review.action_gate.as_ref().ok_or("missing gate")?.emitted;
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. })),
        "{actions:?}"
    );
    assert!(actions.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::ActionRequired,
            ..
        }
    )));
    assert!(matches!(
        review.brief.as_ref().ok_or("missing brief")?.outcome,
        PrOutcome::RouteToPerson { .. }
    ));
    Ok(())
}

#[test]
fn churn_and_info_advisory_findings_allow_auto_merge_while_low_defect_requires_author_fix()
-> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::Both,
        emit_ci_check: true,
        auto_merge_on_clean: true,
        ..PrPolicyExt::default()
    });

    let mut churn_finding = make_finding(
        "triage.lint/advisory-churn",
        "Advisory Churn",
        PrSeverity::Low,
        Some(CodeAnchor::single_line("src/lib.rs", 3)),
    )?;
    churn_finding.ext.kind = PrSignalKind::ChurnBloat;

    let advisory_engine = build_engine(
        vec![
            churn_finding,
            make_finding(
                "triage.lint/advisory-info",
                "Advisory Info",
                PrSeverity::Info,
                Some(CodeAnchor::single_line("src/lib.rs", 4)),
            )?,
        ],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let rep = advisory_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-low-advisory")?)),
        &policy,
    )?;
    let review = rep.reviews.first().ok_or("missing review")?;
    let brief = review.brief.as_ref().ok_or("missing brief")?;
    assert_eq!(brief.outcome, PrOutcome::Pass);
    assert!(!brief.blocking);

    let gate = review.action_gate.as_ref().ok_or("missing gate")?;
    assert_eq!(
        gate.emitted
            .iter()
            .filter(|a| matches!(a, PrOutboundAction::InlineComment { .. }))
            .count(),
        2
    );
    assert!(gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::Success,
            ..
        }
    )));
    assert!(gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::AutoMerge {
            repo,
            pr_number: 42,
            ..
        } if repo == "acme/app"
    )));

    // Verified Low Defect MUST trigger AuthorFix and prevent AutoMerge.
    let low_defect_engine = build_engine(
        vec![make_finding(
            "triage.lint/low-defect",
            "Low Severity Defect",
            PrSeverity::Low,
            Some(CodeAnchor::single_line("src/lib.rs", 5)),
        )?],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let defect_rep = low_defect_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-low-defect")?)),
        &policy,
    )?;
    let defect_review = defect_rep.reviews.first().ok_or("missing defect review")?;
    let defect_brief = defect_review.brief.as_ref().ok_or("missing defect brief")?;
    assert_eq!(defect_brief.outcome, PrOutcome::AuthorFix);
    assert!(!defect_brief.blocking);
    let defect_gate = defect_review
        .action_gate
        .as_ref()
        .ok_or("missing defect gate")?;
    assert!(
        !defect_gate
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );
    assert!(defect_gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::Neutral,
            ..
        }
    )));
    Ok(())
}

#[test]
fn medium_churn_bloat_requires_author_fix_and_blocks_auto_merge() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::Both,
        emit_ci_check: true,
        auto_merge_on_clean: true,
        ..PrPolicyExt::default()
    });
    let mut medium_churn = make_finding(
        "triage.lint/medium-churn",
        "Severe Bloat",
        PrSeverity::Medium,
        Some(CodeAnchor::single_line("src/lib.rs", 6)),
    )?;
    medium_churn.ext.kind = PrSignalKind::ChurnBloat;
    let engine = build_engine(
        vec![medium_churn],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let rep = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-medium-churn")?)),
        &policy,
    )?;
    let review = rep.reviews.first().ok_or("missing churn review")?;
    let brief = review.brief.as_ref().ok_or("missing churn brief")?;
    assert_eq!(brief.outcome, PrOutcome::AuthorFix);
    assert!(!brief.blocking);
    let gate = review.action_gate.as_ref().ok_or("missing churn gate")?;
    assert!(
        !gate
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );
    Ok(())
}

#[test]
fn auto_merge_blocked_by_actionable_findings_or_route_to_person() -> TestResult {
    let block_rule = RuleId::parse("triage.lint/low-block")?;
    let auto_merge_policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(block_rule.clone(), RulePolicy::new(RuleMode::Block, 10_000))
        .with_ext(PrPolicyExt {
            delivery_mode: PrDeliveryMode::None,
            emit_ci_check: true,
            auto_merge_on_clean: true,
            ..PrPolicyExt::default()
        });

    let medium_comment_engine = build_engine(
        vec![make_finding(
            "triage.lint/visible",
            "Medium Comment Issue",
            PrSeverity::Medium,
            Some(CodeAnchor::single_line("src/lib.rs", 3)),
        )?],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let medium_rep = medium_comment_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-automerge-medium")?)),
        &auto_merge_policy,
    )?;
    let medium_review = medium_rep.reviews.first().ok_or("missing review")?;
    let medium_brief = medium_review.brief.as_ref().ok_or("missing brief")?;
    assert_eq!(medium_brief.outcome, PrOutcome::AuthorFix);
    let medium_gate = medium_review.action_gate.as_ref().ok_or("missing gate")?;
    assert!(
        !medium_gate
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );

    let low_block_engine = build_engine(
        vec![make_finding(
            block_rule.as_str(),
            "Low Block Issue",
            PrSeverity::Low,
            Some(CodeAnchor::single_line("src/lib.rs", 4)),
        )?],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let low_block_rep = low_block_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-automerge-low-block")?)),
        &auto_merge_policy,
    )?;
    let low_block_review = low_block_rep.reviews.first().ok_or("missing review")?;
    let low_block_brief = low_block_review.brief.as_ref().ok_or("missing brief")?;
    assert_eq!(low_block_brief.outcome, PrOutcome::AuthorFix);
    assert!(low_block_brief.blocking);
    let low_block_gate = low_block_review
        .action_gate
        .as_ref()
        .ok_or("missing gate")?;
    assert!(
        !low_block_gate
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );

    let routed_engine = build_engine(
        Vec::new(),
        false,
        StubSynthesizer {
            incomplete: None,
            initial_blocking: false,
            initial_outcome: PrOutcome::RouteToPerson {
                owner: "@sec-team".to_owned(),
                reason: "touches auth".to_owned(),
            },
            summary: "Needs security review".to_owned(),
        },
        GitHubPluginPack::new(),
    )?;
    let routed_rep = routed_engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-automerge-routed")?)),
        &auto_merge_policy,
    )?;
    let routed_gate = routed_rep
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;
    assert!(
        !routed_gate
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );
    assert!(routed_gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::ActionRequired,
            ..
        }
    )));
    Ok(())
}

#[test]
fn action_visibility_all_findings_passes_through_shadow_and_disabled() -> TestResult {
    let findings = vec![
        make_finding(
            "triage.lint/comment-rule",
            "Visible Finding",
            PrSeverity::Low,
            Some(CodeAnchor::single_line("src/lib.rs", 3)),
        )?,
        make_finding(
            "triage.lint/shadow-rule",
            "Shadow Finding",
            PrSeverity::Medium,
            Some(CodeAnchor::single_line("src/lib.rs", 4)),
        )?,
        make_finding(
            "triage.lint/disabled-rule",
            "Disabled Finding",
            PrSeverity::High,
            Some(CodeAnchor::single_line("src/lib.rs", 5)),
        )?,
    ];
    let policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(
            RuleId::parse("triage.lint/shadow-rule")?,
            RulePolicy::new(RuleMode::Shadow, 10_000),
        )
        .with_exact_rule(
            RuleId::parse("triage.lint/disabled-rule")?,
            RulePolicy::new(RuleMode::Disabled, 10_000),
        )
        .with_ext(PrPolicyExt {
            delivery_mode: PrDeliveryMode::InlineOnly,
            emit_ci_check: false,
            ..PrPolicyExt::default()
        });

    let planner = GitHubActionPlanner::new().with_all_findings();
    assert_eq!(planner.visibility(), ActionVisibility::AllFindings);

    let engine = build_engine(
        findings,
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new().with_all_findings(),
    )?;
    let rep = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-all-findings")?)),
        &policy,
    )?;
    let gate = rep
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;

    assert_eq!(gate.emitted.len(), 3);
    assert_eq!(gate.shadow_findings.len(), 1);
    assert_eq!(gate.disabled_findings.len(), 1);
    Ok(())
}

#[test]
fn mermaid_flowchart_embedding_honors_policy_and_artifact_presence() -> TestResult {
    let engine_with_chart = build_engine(
        Vec::new(),
        true,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let policy_on = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::SummaryOnly,
        emit_ci_check: false,
        include_flowchart: true,
        ..PrPolicyExt::default()
    });
    let rep_on = engine_with_chart.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-chart-on")?)),
        &policy_on,
    )?;
    let Some(PrOutboundAction::SummaryComment {
        body,
        include_flowchart,
        ..
    }) = rep_on
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .and_then(|g| g.emitted.first())
    else {
        return Err("expected SummaryComment".into());
    };
    assert!(*include_flowchart);
    assert!(body.contains("### Change Flow"));
    assert!(body.contains("```mermaid\nflowchart LR\n  A[src/lib.rs] --> B[tests]\n```"));

    let policy_off = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::SummaryOnly,
        emit_ci_check: false,
        include_flowchart: false,
        ..PrPolicyExt::default()
    });
    let rep_off = engine_with_chart.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-chart-off")?)),
        &policy_off,
    )?;
    let Some(PrOutboundAction::SummaryComment {
        body: body_off,
        include_flowchart: inc_off,
        ..
    }) = rep_off
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .and_then(|g| g.emitted.first())
    else {
        return Err("expected SummaryComment".into());
    };
    assert!(!*inc_off);
    assert!(!body_off.contains("```mermaid"));

    let engine_no_chart = build_engine(
        Vec::new(),
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    let rep_absent = engine_no_chart.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-chart-absent")?)),
        &policy_on,
    )?;
    let Some(PrOutboundAction::SummaryComment {
        body: body_absent,
        include_flowchart: inc_absent,
        ..
    }) = rep_absent
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .and_then(|g| g.emitted.first())
    else {
        return Err("expected SummaryComment".into());
    };
    assert!(!*inc_absent);
    assert!(!body_absent.contains("```mermaid"));
    Ok(())
}

#[test]
fn slack_direct_outbound_respects_shadow_only_gate_mode() -> TestResult {
    let engine = PluginRegistry::minimal(GitHubEventRouter::new());
    let shadow_policy = Policy::<CodePrDomain>::new(GateMode::ShadowOnly);
    let slack = engine.handle_trigger(
        PrTrigger::ChatMention(ChatMentionEvent {
            channel_id: "C99".to_owned(),
            thread_ts: "1700000001.0002".to_owned(),
            user_id: "U42".to_owned(),
            text: "review PR".to_owned(),
        }),
        &shadow_policy,
    )?;
    assert_eq!(slack.route.commands.len(), 2);
    assert!(matches!(
        slack.route.commands.first(),
        Some(RouteCommand::EmitOutbound(
            PrOutboundAction::DirectReply { .. }
        ))
    ));
    assert!(matches!(
        slack.route.commands.get(1),
        Some(RouteCommand::StartWorkflow(
            PrWorkflowRequest::PickChangeRequest { .. }
        ))
    ));
    assert_eq!(slack.direct_outbound.len(), 0);
    assert_eq!(slack.direct_shadowed.len(), 1);
    Ok(())
}

#[test]
fn all_findings_shadow_blocks_auto_merge_and_reports_accurate_ci_count() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active)
        .with_exact_rule(
            RuleId::parse("triage.lint/shadow-only")?,
            RulePolicy::new(RuleMode::Shadow, 10_000),
        )
        .with_ext(PrPolicyExt {
            delivery_mode: PrDeliveryMode::None,
            emit_ci_check: true,
            auto_merge_on_clean: true,
            ..PrPolicyExt::default()
        });

    let shadow_finding = vec![make_finding(
        "triage.lint/shadow-only",
        "Shadow Finding",
        PrSeverity::Medium,
        Some(CodeAnchor::single_line("src/lib.rs", 3)),
    )?];
    let engine = build_engine(
        shadow_finding,
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new().with_all_findings(),
    )?;
    let rep = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-all-findings-shadow")?)),
        &policy,
    )?;
    let gate = rep
        .reviews
        .first()
        .and_then(|r| r.action_gate.as_ref())
        .ok_or("missing gate")?;

    assert!(
        !gate
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );
    let check_summary = gate
        .emitted
        .iter()
        .find_map(|a| match a {
            PrOutboundAction::CheckRun { summary, .. } => Some(summary.as_str()),
            _ => None,
        })
        .ok_or("missing CheckRun")?;
    assert!(check_summary.contains("(visible findings: 1)"));
    assert!(!check_summary.contains("(visible findings: 0)"));
    Ok(())
}

#[test]
fn blocking_true_with_pass_outcome_blocks_auto_merge() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::None,
        emit_ci_check: true,
        auto_merge_on_clean: true,
        ..PrPolicyExt::default()
    });
    let engine = PluginRegistry::minimal(GitHubEventRouter::new())
        .with_brief_synthesizer(StubSynthesizer {
            incomplete: None,
            initial_blocking: true,
            initial_outcome: PrOutcome::Pass,
            summary: "Externally marked blocking.".to_owned(),
        })
        .with_action_planner(GitHubActionPlanner::new());

    let rep = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-blocking-pass")?)),
        &policy,
    )?;
    let review = rep.reviews.first().ok_or("missing review")?;
    let brief = review.brief.as_ref().ok_or("missing brief")?;
    assert!(brief.blocking);
    assert_eq!(brief.outcome, PrOutcome::Pass);

    let gate = review.action_gate.as_ref().ok_or("missing gate")?;
    assert!(
        !gate
            .emitted
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. }))
    );
    assert!(gate.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::Failure,
            ..
        }
    )));
    Ok(())
}

#[test]
fn flowchart_artifact_store_error_propagates_from_action_planner() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::SummaryOnly,
        include_flowchart: true,
        ..PrPolicyExt::default()
    });
    let engine = PluginRegistry::minimal(GitHubEventRouter::new())
        .with_gather_plugin(WrongSchemaFlowchartGather {
            plugin_id: PluginId::parse("triage.git")?,
            version: PluginVersion::parse("1.0.0")?,
        })
        .with_brief_synthesizer(StubSynthesizer::pass())
        .with_pack(GitHubPluginPack::new())?;

    let err = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("run-flowchart-store-err")?)),
        &policy,
    );
    assert!(matches!(
        err,
        Err(StageError::Store(StoreError::SchemaMismatch { .. }))
    ));
    Ok(())
}

#[test]
fn subject_validation_rejects_malformed_slugs_and_signed_pr_numbers() -> TestResult {
    for bad_repo in [
        "acme/app#99",
        "../evil",
        "acme/app?x=1",
        "acme/.",
        "acme/..",
        "./evil",
        "acme/app:1",
        "acme/app&y=2",
        "acme/app%20",
    ] {
        assert!(
            format_pr_subject(bad_repo, 1).is_err(),
            "expected format_pr_subject to reject '{bad_repo}'"
        );
    }

    for bad_subject in [
        "github:acme/app#99#1",
        "github:../evil#42",
        "github:acme/app?x=1#42",
        "github:acme/app#+42",
        "github:acme/app#-42",
        "github:acme/app#",
    ] {
        let key = SubjectKey::parse(bad_subject)?;
        assert!(
            parse_pr_subject(&key).is_err(),
            "expected parse_pr_subject to reject '{bad_subject}'"
        );
    }

    let valid = format_pr_subject("acme-org/app_1.0", 7)?;
    assert_eq!(valid.as_str(), "github:acme-org/app_1.0#7");
    let (repo, pr_number) = parse_pr_subject(&valid)?;
    assert_eq!(repo, "acme-org/app_1.0");
    assert_eq!(pr_number, 7);
    Ok(())
}

#[test]
fn router_caps_reviews_above_max_review_rounds_with_human_handoff() -> TestResult {
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        max_review_rounds: Some(2),
        ..PrPolicyExt::default()
    });
    let engine = PluginRegistry::minimal(GitHubPluginPack::router());

    let mut round2_event = sample_pr_event("run-round-2")?;
    round2_event.context.review_round = 2;
    let round2 =
        engine.handle_trigger(PrTrigger::PrSynchronized(Box::new(round2_event)), &policy)?;
    assert_eq!(round2.reviews.len(), 1);
    assert_eq!(round2.direct_outbound.len(), 0);

    let mut round3_event = sample_pr_event("run-round-3")?;
    round3_event.context.review_round = 3;
    let round3 =
        engine.handle_trigger(PrTrigger::PrSynchronized(Box::new(round3_event)), &policy)?;
    assert_eq!(round3.reviews.len(), 0);
    assert_eq!(round3.direct_outbound.len(), 1);
    assert!(matches!(
        round3.direct_outbound.first(),
        Some(PrOutboundAction::SummaryComment {
            repo,
            pr_number: 42,
            outcome: PrOutcome::RouteToPerson { owner, reason },
            body,
            include_flowchart: false,
        }) if repo == "acme/app"
            && owner == "pr-reviewer"
            && reason.contains("limit (2) reached on round 3")
            && body.contains("after 2 rounds")
    ));
    Ok(())
}

#[test]
fn partial_review_with_author_fix_keeps_action_required_check_run() -> TestResult {
    use triage_proto::artifact::TypedBlobStore;
    use triage_proto::stages::{ActionPlanner as _, AnalyzerFailure, ReviewPlan};

    let finding = make_finding(
        "triage.review.logic/bug",
        "Concrete bug",
        PrSeverity::Medium,
        Some(CodeAnchor::single_line("src/lib.rs", 5)),
    )?;
    let brief = Brief {
        incomplete: None,
        blocking: false,
        outcome: PrOutcome::AuthorFix,
        summary: "Partial review with one defect.".to_owned(),
        findings: vec![BriefFinding {
            finding,
            effective_mode: RuleMode::Comment,
            weight_bps: 10_000,
            placement: AnchorPlacement::Unanchored,
        }],
        open_questions: Vec::new(),
        renderable_keys: Vec::new(),
        failed_analyzers: vec![AnalyzerFailure {
            plugin_id: PluginId::parse("triage.review.security")?,
            error: "timed out".to_owned(),
        }],
    };
    let ev = sample_pr_event("run-partial-author-fix")?;
    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        emit_ci_check: true,
        auto_merge_on_clean: true,
        ..PrPolicyExt::default()
    });
    let ctx = ReadOnlyContext::new(
        RunMeta::from_plan(
            ReviewPlan {
                run_id: ev.run_id,
                subject: format_pr_subject(&ev.repo, ev.pr_number)?,
                revision: ev.head_sha,
                review: ev.context,
            },
            policy.snapshot(),
        ),
        TypedBlobStore::new(),
    );
    let plan = GitHubActionPlanner::new().plan_actions(&brief, &ctx)?;
    assert!(plan.candidates.iter().any(|c| matches!(
        c.action,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::ActionRequired,
            ..
        }
    )));
    Ok(())
}

#[test]
fn missing_verdict_requires_review_instead_of_auto_merge() -> TestResult {
    use triage_proto::builtin::verifier::{
        FindingVerdict, SkepticVerifierPostHook, VerifierBackend, VerifierError,
    };
    struct Missing;
    impl VerifierBackend<CodePrDomain> for Missing {
        fn verify(
            &self,
            _: &[Finding<CodePrDomain>],
            _: &ReadOnlyContext<CodePrDomain>,
        ) -> Result<Vec<FindingVerdict>, VerifierError> {
            Ok(Vec::new())
        }
    }

    let policy = Policy::<CodePrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        emit_ci_check: true,
        auto_merge_on_clean: true,
        ..PrPolicyExt::default()
    });
    let mut engine = build_engine(
        vec![make_finding(
            "triage.lint/advisory",
            "Advisory",
            PrSeverity::Info,
            Some(CodeAnchor::single_line("src/lib.rs", 4)),
        )?],
        false,
        StubSynthesizer::pass(),
        GitHubPluginPack::new(),
    )?;
    engine
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(Missing));
    let rep = engine.handle_trigger(
        PrTrigger::PrOpened(Box::new(sample_pr_event("missing-verdict")?)),
        &policy,
    )?;
    let review = rep.reviews.first().ok_or("missing review")?;
    let brief = review.brief.as_ref().ok_or("missing brief")?;
    assert_eq!(brief.findings.len(), 1);
    assert!(matches!(
        review.analyze.verification,
        triage_proto::stages::VerificationStatus::FallbackPreservedRaw { .. }
    ));
    let actions = &review.action_gate.as_ref().ok_or("missing gate")?.emitted;
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, PrOutboundAction::AutoMerge { .. })),
        "{actions:?}"
    );
    assert!(matches!(brief.outcome, PrOutcome::RouteToPerson { .. }));
    assert!(actions.iter().any(|a| matches!(
        a,
        PrOutboundAction::CheckRun {
            conclusion: CiConclusion::ActionRequired,
            ..
        }
    )));
    Ok(())
}
