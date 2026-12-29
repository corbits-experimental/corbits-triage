use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactReader, ArtifactSpec,
    Audience, ContextScope,
};
use triage_proto::domain::{
    AnalyzerOutput, ExecutionMode, Finding, PolicyError, PolicySnapshot, RuleMode, TriageDomain,
};
use triage_proto::hooks::{HookError, HookMeta, PostHook, StageError};
use triage_proto::keys::{
    ArtifactKey, ContentHash, Fingerprint, KeyError, PluginId, PluginVersion, RevisionKey, RuleId,
    RunId, SubjectKey,
};
use triage_proto::stages::{
    ActionPlan, ActionPlanner, Analyzer, AnchorPlacement, Brief, BriefFinding, BriefStageInput,
    BriefSynthesizer, CandidateAction, EventRouter, GatherPlugin, ReadOnlyContext, ReviewPlan,
    RouteCommand, RouteOutput, RunMeta, SuppressedAction, SuppressionReason,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrDomain;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DiffLine {
    pub line_number: u32,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DiffFileInput {
    pub path: String,
    pub added_lines: Vec<DiffLine>,
    pub full_source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TicketInfo {
    pub id: String,
    pub title: String,
    pub owner: String,
    pub security_sensitive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PrTrigger {
    PullRequestSynchronized {
        run_id: RunId,
        repo: String,
        pr_number: u64,
        head_sha: RevisionKey,
        files: Vec<DiffFileInput>,
        tickets: Vec<TicketInfo>,
    },
    SlackMention {
        channel_id: String,
        thread_ts: String,
        user_id: String,
        prompt: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrReviewContext {
    pub repo: String,
    pub pr_number: u64,
    pub files: Vec<DiffFileInput>,
    pub tickets: Vec<TicketInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PrWorkflowRequest {
    SlackInvestigation {
        channel_id: String,
        thread_ts: String,
        requester: String,
        prompt: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) struct CodeAnchor {
    pub path: String,
    pub line: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) enum PrSeverity {
    Info,
    Low,
    Medium,
    High,
    Critical,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CodeFix {
    pub description: String,
    pub replacement: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrFindingExt {
    pub severity: PrSeverity,
    pub fixes: Vec<CodeFix>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum PrOutcome {
    Pass,
    AuthorFix,
    RouteToPerson { owner: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum PrDeliveryMode {
    None,
    InlineOnly,
    SummaryOnly,
    Both,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum PrBlockingPolicy {
    AdvisoryOnly,
    BlockRulesOnly,
    EscalateCritical,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrPolicyExt {
    pub delivery_mode: PrDeliveryMode,
    pub max_inline_comments: Option<u32>,
    pub include_flowchart: bool,
    pub emit_ci_check: bool,
    pub blocking_policy: PrBlockingPolicy,
    pub auto_merge_on_clean: bool,
}

impl Default for PrPolicyExt {
    fn default() -> Self {
        Self {
            delivery_mode: PrDeliveryMode::Both,
            max_inline_comments: None,
            include_flowchart: true,
            emit_ci_check: true,
            blocking_policy: PrBlockingPolicy::BlockRulesOnly,
            auto_merge_on_clean: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum PrPolicyPatch {
    MaxInlineComments(Option<u32>),
}

pub(crate) fn apply_pr_policy_patch(
    ext: &mut PrPolicyExt,
    patch: &PrPolicyPatch,
) -> Result<(), PolicyError> {
    match patch {
        PrPolicyPatch::MaxInlineComments(Some(0)) => Err(PolicyError::ExtPatchRejected {
            reason: "max_inline_comments cannot be Some(0); use None or >= 1".to_owned(),
        }),
        PrPolicyPatch::MaxInlineComments(max) => {
            ext.max_inline_comments = *max;
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum CiConclusion {
    Success,
    Neutral,
    ActionRequired,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum PrOutboundAction {
    GitHubInline {
        path: String,
        line: u32,
        rule_id: RuleId,
        body: String,
    },
    GitHubSummary {
        outcome: PrOutcome,
        body: String,
        include_flowchart: bool,
    },
    SlackReply {
        channel_id: String,
        thread_ts: String,
        text: String,
    },
    CiCheck {
        name: String,
        conclusion: CiConclusion,
        summary: String,
    },
    AutoMerge {
        repo: String,
        pr_number: u64,
        reason: String,
    },
}

impl TriageDomain for PrDomain {
    type Trigger = PrTrigger;
    type ReviewContext = PrReviewContext;
    type WorkflowRequest = PrWorkflowRequest;
    type Anchor = CodeAnchor;
    type FindingExt = PrFindingExt;
    type BriefOutcome = PrOutcome;
    type OutboundAction = PrOutboundAction;
    type PolicyExt = PrPolicyExt;
    type PolicyPatch = PrPolicyPatch;
}

// ---------------- Typed Gather Artifacts ----------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DiffHunkFile {
    pub path: String,
    pub added_lines: Vec<DiffLine>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DiffHunksPayload {
    pub files: Vec<DiffHunkFile>,
}

impl ArtifactSpec for DiffHunksPayload {
    const PLUGIN: &'static str = "triage.git-diff";
    const NAME: &'static str = "hunks";
    const SCHEMA: &'static str = "triage.git-diff.hunks.v1";
    const AUDIENCE: Audience = Audience::Lean;
}

const _: [(); 1] = [(); DiffHunksPayload::IS_VALID as usize];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FullFileSnapshot {
    pub path: String,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FullDiffSourcesPayload {
    pub files: Vec<FullFileSnapshot>,
}

impl ArtifactSpec for FullDiffSourcesPayload {
    const PLUGIN: &'static str = "triage.git-diff";
    const NAME: &'static str = "full-files";
    const SCHEMA: &'static str = "triage.git-diff.full-files.v1";
    const AUDIENCE: Audience = Audience::Full;
}

const _: [(); 1] = [(); FullDiffSourcesPayload::IS_VALID as usize];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DiffRenderCardPayload {
    pub headline: String,
    pub changed_file_count: u32,
    pub added_line_count: u32,
}

impl ArtifactSpec for DiffRenderCardPayload {
    const PLUGIN: &'static str = "triage.git-diff";
    const NAME: &'static str = "summary-card";
    const SCHEMA: &'static str = "triage.git-diff.summary-card.v1";
    const AUDIENCE: Audience = Audience::Renderable;
}

const _: [(); 1] = [(); DiffRenderCardPayload::IS_VALID as usize];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrTicketsPayload {
    pub tickets: Vec<TicketInfo>,
}

impl ArtifactSpec for PrTicketsPayload {
    const PLUGIN: &'static str = "triage.tickets";
    const NAME: &'static str = "linked";
    const SCHEMA: &'static str = "triage.tickets.linked.v1";
    const AUDIENCE: Audience = Audience::Full;
}

const _: [(); 1] = [(); PrTicketsPayload::IS_VALID as usize];

// ---------------- Router ----------------

pub(crate) struct PrEventRouter;

impl EventRouter<PrDomain> for PrEventRouter {
    fn route(
        &self,
        trigger: &PrTrigger,
        _policy: &PolicySnapshot<PrDomain>,
    ) -> Result<RouteOutput<PrDomain>, StageError> {
        match trigger {
            PrTrigger::PullRequestSynchronized {
                run_id,
                repo,
                pr_number,
                head_sha,
                files,
                tickets,
            } => {
                if files.is_empty() {
                    return Ok(RouteOutput {
                        commands: vec![RouteCommand::Ignore {
                            reason: "empty diff".to_owned(),
                        }],
                    });
                }
                let subject = SubjectKey::parse(format!("github:{repo}#{pr_number}"))?;
                Ok(RouteOutput {
                    commands: vec![RouteCommand::RunReview(ReviewPlan {
                        run_id: run_id.clone(),
                        subject,
                        revision: head_sha.clone(),
                        review: PrReviewContext {
                            repo: repo.clone(),
                            pr_number: *pr_number,
                            files: files.clone(),
                            tickets: tickets.clone(),
                        },
                    })],
                })
            }
            PrTrigger::SlackMention {
                channel_id,
                thread_ts,
                user_id,
                prompt,
            } => Ok(RouteOutput {
                commands: vec![
                    RouteCommand::EmitOutbound(PrOutboundAction::SlackReply {
                        channel_id: channel_id.clone(),
                        thread_ts: thread_ts.clone(),
                        text: format!(
                            "Acknowledged @triage request from {user_id}; investigating."
                        ),
                    }),
                    RouteCommand::StartWorkflow(PrWorkflowRequest::SlackInvestigation {
                        channel_id: channel_id.clone(),
                        thread_ts: thread_ts.clone(),
                        requester: user_id.clone(),
                        prompt: prompt.clone(),
                    }),
                ],
            }),
        }
    }
}

// ---------------- Gather Plugins ----------------

pub(crate) struct GitDiffGatherPlugin {
    id: PluginId,
    version: PluginVersion,
    executions: Arc<AtomicUsize>,
}

impl GitDiffGatherPlugin {
    pub(crate) fn new(
        version: PluginVersion,
        executions: Arc<AtomicUsize>,
    ) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("triage.git-diff")?,
            version,
            executions,
        })
    }
}

impl GatherPlugin<PrDomain> for GitDiffGatherPlugin {
    fn id(&self) -> PluginId {
        self.id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![
            DiffHunksPayload::descriptor()?,
            FullDiffSourcesPayload::descriptor()?,
            DiffRenderCardPayload::descriptor()?,
        ])
    }

    fn cache_input_hash(&self, meta: &RunMeta<PrDomain>) -> Option<ContentHash> {
        let bytes = serde_json::to_vec(&(
            "git-diff-input:v1",
            &meta.review.repo,
            meta.review.pr_number,
            &meta.review.files,
        ))
        .ok()?;
        Some(ContentHash::from_bytes(&bytes))
    }

    fn gather(&self, meta: &RunMeta<PrDomain>) -> Result<ArtifactBatch, StageError> {
        self.executions.fetch_add(1, Ordering::SeqCst);

        let hunks = DiffHunksPayload {
            files: meta
                .review
                .files
                .iter()
                .map(|f| DiffHunkFile {
                    path: f.path.clone(),
                    added_lines: f.added_lines.clone(),
                })
                .collect(),
        };
        let full = FullDiffSourcesPayload {
            files: meta
                .review
                .files
                .iter()
                .map(|f| FullFileSnapshot {
                    path: f.path.clone(),
                    source: f.full_source.clone(),
                })
                .collect(),
        };
        let added_count: u32 = meta
            .review
            .files
            .iter()
            .map(|f| u32::try_from(f.added_lines.len()).unwrap_or(u32::MAX))
            .fold(0u32, u32::saturating_add);
        let card = DiffRenderCardPayload {
            headline: format!(
                "{}#{} ({} files, +{} lines)",
                meta.review.repo,
                meta.review.pr_number,
                meta.review.files.len(),
                added_count
            ),
            changed_file_count: u32::try_from(meta.review.files.len()).unwrap_or(u32::MAX),
            added_line_count: added_count,
        };

        let mut builder = ArtifactBatchBuilder::new(self.id.clone(), self.version.clone());
        builder.put(&hunks)?;
        builder.put(&full)?;
        builder.put(&card)?;
        Ok(builder.finish())
    }
}

pub(crate) struct TicketsGatherPlugin {
    id: PluginId,
    version: PluginVersion,
    executions: Arc<AtomicUsize>,
}

impl TicketsGatherPlugin {
    pub(crate) fn new(
        version: PluginVersion,
        executions: Arc<AtomicUsize>,
    ) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("triage.tickets")?,
            version,
            executions,
        })
    }
}

impl GatherPlugin<PrDomain> for TicketsGatherPlugin {
    fn id(&self) -> PluginId {
        self.id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![PrTicketsPayload::descriptor()?])
    }

    fn cache_input_hash(&self, meta: &RunMeta<PrDomain>) -> Option<ContentHash> {
        let bytes = serde_json::to_vec(&("tickets-input:v1", &meta.review.tickets)).ok()?;
        Some(ContentHash::from_bytes(&bytes))
    }

    fn gather(&self, meta: &RunMeta<PrDomain>) -> Result<ArtifactBatch, StageError> {
        self.executions.fetch_add(1, Ordering::SeqCst);
        let payload = PrTicketsPayload {
            tickets: meta.review.tickets.clone(),
        };
        let mut builder = ArtifactBatchBuilder::new(self.id.clone(), self.version.clone());
        builder.put(&payload)?;
        Ok(builder.finish())
    }
}

// ---------------- Analyzers (Lean Pure Compute + Full Agentic) ----------------

pub(crate) struct PureStaticAnalyzer {
    id: PluginId,
    version: PluginVersion,
    executions: Arc<AtomicUsize>,
}

impl PureStaticAnalyzer {
    pub(crate) fn new(
        version: PluginVersion,
        executions: Arc<AtomicUsize>,
    ) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("triage.static-lint")?,
            version,
            executions,
        })
    }
}

impl Analyzer<PrDomain> for PureStaticAnalyzer {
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
        Ok(vec![DiffHunksPayload::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<PrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<PrDomain>, StageError> {
        self.executions.fetch_add(1, Ordering::SeqCst);
        let hunks = artifacts.get_required::<DiffHunksPayload>()?;

        let rule_unwrap = RuleId::from_parts(&self.id, "no-unwrap")?;
        let rule_secret = RuleId::from_parts(&self.id, "no-hardcoded-secret")?;
        let mut findings = Vec::new();

        for file in &hunks.payload.files {
            for line in &file.added_lines {
                if line.content.contains(".unwrap()") {
                    let fp = Fingerprint::derive(
                        &rule_unwrap,
                        &file.path,
                        &line.line_number.to_string(),
                    );
                    findings.push(Finding {
                        rule_id: rule_unwrap.clone(),
                        fingerprint: fp,
                        title: "Avoid .unwrap() in production code".to_owned(),
                        summary: format!(
                            "Line {} calls .unwrap(), which panics on None/Err.",
                            line.line_number
                        ),
                        anchor: Some(CodeAnchor {
                            path: file.path.clone(),
                            line: line.line_number,
                        }),
                        confidence_bps: Some(9_500),
                        ext: PrFindingExt {
                            severity: PrSeverity::Medium,
                            fixes: vec![CodeFix {
                                description: "Propagate error with '?'".to_owned(),
                                replacement: line.content.replace(".unwrap()", "?"),
                            }],
                        },
                    });
                }
                if line.content.contains("AWS_SECRET_KEY=") {
                    let fp = Fingerprint::derive(
                        &rule_secret,
                        &file.path,
                        &line.line_number.to_string(),
                    );
                    findings.push(Finding {
                        rule_id: rule_secret.clone(),
                        fingerprint: fp,
                        title: "Hardcoded secret credential detected".to_owned(),
                        summary: "Added line embeds a literal AWS_SECRET_KEY assignment."
                            .to_owned(),
                        anchor: Some(CodeAnchor {
                            path: file.path.clone(),
                            line: line.line_number,
                        }),
                        confidence_bps: Some(9_900),
                        ext: PrFindingExt {
                            severity: PrSeverity::Critical,
                            fixes: vec![CodeFix {
                                description: "Read credential from secret manager".to_owned(),
                                replacement: "let secret = secrets.get(\"aws_key\")?;".to_owned(),
                            }],
                        },
                    });
                }
            }
        }

        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings,
            ruled_out: Vec::new(),
            notes: vec!["deterministic scan over Lean DiffHunksPayload".to_owned()],
            skipped: false,
            incomplete: None,
        })
    }
}

pub(crate) struct SimulatedAgenticAnalyzer {
    id: PluginId,
    version: PluginVersion,
    executions: Arc<AtomicUsize>,
    pub emit_out_of_hunk_finding: bool,
}

impl SimulatedAgenticAnalyzer {
    pub(crate) fn new(
        version: PluginVersion,
        executions: Arc<AtomicUsize>,
    ) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("triage.agent-review")?,
            version,
            executions,
            emit_out_of_hunk_finding: false,
        })
    }

    pub(crate) const fn with_out_of_hunk_finding(mut self, enabled: bool) -> Self {
        self.emit_out_of_hunk_finding = enabled;
        self
    }
}

impl Analyzer<PrDomain> for SimulatedAgenticAnalyzer {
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
        Ok(vec![
            DiffHunksPayload::key()?,
            FullDiffSourcesPayload::key()?,
            PrTicketsPayload::key()?,
        ])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<PrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<PrDomain>, StageError> {
        self.executions.fetch_add(1, Ordering::SeqCst);
        let hunks = artifacts.get_required::<DiffHunksPayload>()?;
        let full = artifacts.get_required::<FullDiffSourcesPayload>()?;
        let tickets = artifacts.get_required::<PrTicketsPayload>()?;

        let rule_sqli = RuleId::from_parts(&self.id, "sql-interpolation")?;
        let rule_auth = RuleId::from_parts(&self.id, "missing-auth-guard")?;
        let mut findings = Vec::new();

        for file in &hunks.payload.files {
            for line in &file.added_lines {
                if line.content.contains("format!(\"SELECT") {
                    let fp =
                        Fingerprint::derive(&rule_sqli, &file.path, &line.line_number.to_string());
                    findings.push(Finding {
                        rule_id: rule_sqli.clone(),
                        fingerprint: fp,
                        title: "String interpolation in SQL query".to_owned(),
                        summary:
                            "Agent traced user-controlled SQL formatting without bind parameters."
                                .to_owned(),
                        anchor: Some(CodeAnchor {
                            path: file.path.clone(),
                            line: line.line_number,
                        }),
                        confidence_bps: Some(8_800),
                        ext: PrFindingExt {
                            severity: PrSeverity::High,
                            fixes: vec![CodeFix {
                                description: "Use parameterized query bindings".to_owned(),
                                replacement: "sqlx::query(\"SELECT * FROM users WHERE id = $1\").bind(user_id)".to_owned(),
                            }],
                        },
                    });
                }
            }
        }

        if self.emit_out_of_hunk_finding
            && let Some(first_file) = full.payload.files.first()
        {
            let fp = Fingerprint::derive(&rule_auth, &first_file.path, "9999");
            findings.push(Finding {
                rule_id: rule_auth,
                fingerprint: fp,
                title: "Missing auth guard outside changed hunk".to_owned(),
                summary: "Agent spotted an unguarded handler at line 9999 outside the diff."
                    .to_owned(),
                anchor: Some(CodeAnchor {
                    path: first_file.path.clone(),
                    line: 9999,
                }),
                confidence_bps: Some(7_500),
                ext: PrFindingExt {
                    severity: PrSeverity::Medium,
                    fixes: Vec::new(),
                },
            });
        }

        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::Agentic,
            findings,
            ruled_out: Vec::new(),
            notes: vec![format!(
                "inspected {} lean hunks, {} full files, {} linked tickets",
                hunks.payload.files.len(),
                full.payload.files.len(),
                tickets.payload.tickets.len(),
            )],
            skipped: false,
            incomplete: None,
        })
    }
}

// ---------------- Brief Synthesizer & Anchor/Verdict Ratchet PostHook ----------------

fn compute_pr_blocking(findings: &[BriefFinding<PrDomain>], ext: &PrPolicyExt) -> bool {
    match ext.blocking_policy {
        PrBlockingPolicy::AdvisoryOnly => false,
        PrBlockingPolicy::BlockRulesOnly => findings
            .iter()
            .any(|bf| matches!(bf.effective_mode, RuleMode::Block)),
        PrBlockingPolicy::EscalateCritical => findings.iter().any(|bf| {
            matches!(bf.effective_mode, RuleMode::Block)
                || (matches!(bf.effective_mode, RuleMode::Comment)
                    && bf.finding.ext.severity >= PrSeverity::Critical)
        }),
    }
}

pub(crate) struct PrBriefSynthesizer;

impl BriefSynthesizer<PrDomain> for PrBriefSynthesizer {
    fn synthesize(
        &self,
        input: &BriefStageInput<PrDomain>,
        ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Brief<PrDomain>, StageError> {
        let mut brief_findings = Vec::with_capacity(input.findings.len());
        for f in &input.findings {
            let rp = ctx.policy().policy.effective_rule(&f.rule_id);
            let placement = match &f.anchor {
                Some(anchor) => AnchorPlacement::Anchored(anchor.clone()),
                None => AnchorPlacement::Unanchored,
            };
            brief_findings.push(BriefFinding {
                finding: f.clone(),
                effective_mode: rp.mode,
                weight_bps: rp.weight_bps,
                placement,
            });
        }

        let renderable_keys = ctx.view(ContextScope::Full).list_renderable_keys();

        let visible_count = brief_findings
            .iter()
            .filter(|bf| matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block))
            .count();

        let blocking = compute_pr_blocking(&brief_findings, &ctx.policy().policy.ext);

        let summary = format!(
            "Review for {}@{} ({:?}): {} finding(s), {} ruled out.",
            ctx.subject(),
            ctx.revision(),
            input.verification,
            visible_count,
            input.ruled_out.len(),
        );

        let outcome = if visible_count == 0 {
            PrOutcome::Pass
        } else {
            PrOutcome::AuthorFix
        };

        Ok(Brief {
            incomplete: None,
            blocking,
            outcome,
            summary,
            findings: brief_findings,
            open_questions: Vec::new(),
            renderable_keys,
            failed_analyzers: input.failed_analyzers.clone(),
        })
    }
}

pub(crate) struct AnchorAndVerdictRatchetHook;

impl HookMeta for AnchorAndVerdictRatchetHook {
    fn name(&self) -> &'static str {
        "triage.builtin/anchor-and-verdict-ratchet"
    }
}

impl PostHook<BriefStageInput<PrDomain>, Brief<PrDomain>, ReadOnlyContext<PrDomain>>
    for AnchorAndVerdictRatchetHook
{
    fn after(
        &self,
        _input: &BriefStageInput<PrDomain>,
        output: Brief<PrDomain>,
        ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Brief<PrDomain>, HookError> {
        let mut brief = output;
        let reader = ctx.view(ContextScope::Full);
        let hunks = reader
            .get_required::<DiffHunksPayload>()
            .map_err(|err| HookError::new(self.name(), err.to_string()))?;

        let mut valid_lines: BTreeSet<(&str, u32)> = BTreeSet::new();
        for file in &hunks.payload.files {
            for line in &file.added_lines {
                valid_lines.insert((file.path.as_str(), line.line_number));
            }
        }

        // 1. Demote anchors outside gathered diff hunks.
        // Only record open_questions for visible findings (never leak Shadow or Disabled).
        for bf in &mut brief.findings {
            if let AnchorPlacement::Anchored(anchor) = &bf.placement
                && !valid_lines.contains(&(anchor.path.as_str(), anchor.line))
            {
                let reason = format!(
                    "anchor {}:{} is outside diff hunks; moved to summary",
                    anchor.path, anchor.line
                );
                bf.placement = AnchorPlacement::SummaryOnly {
                    reason: reason.clone(),
                };
                if matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block) {
                    brief.open_questions.push(reason);
                }
            }
        }

        // 2. Ratchet blocking and outcome deterministically from visible findings + policy + tickets.
        let ext = &ctx.policy().policy.ext;
        let has_blocking = compute_pr_blocking(&brief.findings, ext);
        let has_visible = brief
            .findings
            .iter()
            .any(|bf| matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block));

        let security_owner = reader
            .get::<PrTicketsPayload>()
            .map_err(|err| HookError::new(self.name(), err.to_string()))?
            .and_then(|rec| {
                rec.payload
                    .tickets
                    .into_iter()
                    .find(|t| t.security_sensitive)
                    .map(|t| t.owner)
            });

        if matches!(ext.blocking_policy, PrBlockingPolicy::AdvisoryOnly) {
            brief.blocking = false;
            if !has_visible {
                brief.outcome = PrOutcome::Pass;
            } else if matches!(brief.outcome, PrOutcome::Pass) {
                brief.outcome = PrOutcome::AuthorFix;
            }
        } else if has_blocking {
            brief.blocking = true;
            if let Some(owner) = security_owner {
                brief.outcome = PrOutcome::RouteToPerson { owner };
            } else {
                brief.outcome = PrOutcome::AuthorFix;
            }
        } else if !has_visible {
            brief.blocking = false;
            brief.outcome = PrOutcome::Pass;
        } else {
            brief.blocking = false;
            if matches!(brief.outcome, PrOutcome::Pass) {
                brief.outcome = PrOutcome::AuthorFix;
            }
        }

        Ok(brief)
    }
}

// ---------------- Action Planner ----------------

pub(crate) struct PrActionPlanner;

impl PrActionPlanner {
    fn plan_finding_action(
        bf: &BriefFinding<PrDomain>,
        brief_outcome: &PrOutcome,
        ext: &PrPolicyExt,
        emitted_inline: &mut u32,
        candidates: &mut Vec<CandidateAction<PrDomain>>,
        dropped: &mut Vec<SuppressedAction<PrDomain>>,
        summary_lines: &mut Vec<String>,
    ) {
        let allow_inline = matches!(
            ext.delivery_mode,
            PrDeliveryMode::InlineOnly | PrDeliveryMode::Both
        );
        let allow_summary = matches!(
            ext.delivery_mode,
            PrDeliveryMode::SummaryOnly | PrDeliveryMode::Both
        );
        let within_inline_limit = match ext.max_inline_comments {
            None => true,
            Some(limit) => *emitted_inline < limit,
        };

        match &bf.placement {
            AnchorPlacement::Anchored(anchor) if allow_inline && within_inline_limit => {
                *emitted_inline = emitted_inline.saturating_add(1);
                candidates.push(CandidateAction {
                    action: PrOutboundAction::GitHubInline {
                        path: anchor.path.clone(),
                        line: anchor.line,
                        rule_id: bf.finding.rule_id.clone(),
                        body: format!(
                            "[{:?}] {}: {}",
                            bf.finding.ext.severity, bf.finding.title, bf.finding.summary
                        ),
                    },
                    contributing_rules: vec![bf.finding.rule_id.clone()],
                    requires_approval: false,
                });
            }
            AnchorPlacement::Anchored(anchor) => {
                if allow_summary {
                    summary_lines.push(format!(
                        "- [{}] {}:{} {}",
                        bf.finding.rule_id, anchor.path, anchor.line, bf.finding.title
                    ));
                } else {
                    let reason = match (ext.delivery_mode, ext.max_inline_comments) {
                        (PrDeliveryMode::InlineOnly, Some(limit)) => {
                            format!("inline comment limit ({limit}) exceeded in InlineOnly mode")
                        }
                        _ => "delivery_mode is None".to_owned(),
                    };
                    dropped.push(SuppressedAction {
                        action: PrOutboundAction::GitHubInline {
                            path: anchor.path.clone(),
                            line: anchor.line,
                            rule_id: bf.finding.rule_id.clone(),
                            body: format!(
                                "[{:?}] {}: {}",
                                bf.finding.ext.severity, bf.finding.title, bf.finding.summary
                            ),
                        },
                        reason: SuppressionReason::PlannerDropped { reason },
                    });
                }
            }
            AnchorPlacement::SummaryOnly { reason } => {
                let line = format!("- [{}] {} ({reason})", bf.finding.rule_id, bf.finding.title);
                if allow_summary {
                    summary_lines.push(line);
                } else {
                    dropped.push(SuppressedAction {
                        action: PrOutboundAction::GitHubSummary {
                            outcome: brief_outcome.clone(),
                            body: line,
                            include_flowchart: false,
                        },
                        reason: SuppressionReason::PlannerDropped {
                            reason: format!(
                                "summary-only finding '{}' cannot be delivered in {:?} mode",
                                bf.finding.rule_id, ext.delivery_mode
                            ),
                        },
                    });
                }
            }
            AnchorPlacement::Unanchored => {
                let line = format!("- [{}] {}", bf.finding.rule_id, bf.finding.title);
                if allow_summary {
                    summary_lines.push(line);
                } else {
                    dropped.push(SuppressedAction {
                        action: PrOutboundAction::GitHubSummary {
                            outcome: brief_outcome.clone(),
                            body: line,
                            include_flowchart: false,
                        },
                        reason: SuppressionReason::PlannerDropped {
                            reason: format!(
                                "unanchored finding '{}' cannot be delivered in {:?} mode",
                                bf.finding.rule_id, ext.delivery_mode
                            ),
                        },
                    });
                }
            }
        }
    }
}

impl ActionPlanner<PrDomain> for PrActionPlanner {
    fn plan_actions(
        &self,
        brief: &Brief<PrDomain>,
        ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<ActionPlan<PrDomain>, StageError> {
        let ext = &ctx.policy().policy.ext;
        let allow_summary = matches!(
            ext.delivery_mode,
            PrDeliveryMode::SummaryOnly | PrDeliveryMode::Both
        );

        let mut candidates = Vec::new();
        let mut dropped = Vec::new();
        let mut summary_lines = vec![brief.summary.clone()];
        let mut summary_rules: Vec<RuleId> = Vec::new();
        let mut emitted_inline: u32 = 0;

        for bf in &brief.findings {
            if !summary_rules.contains(&bf.finding.rule_id) {
                summary_rules.push(bf.finding.rule_id.clone());
            }
            Self::plan_finding_action(
                bf,
                &brief.outcome,
                ext,
                &mut emitted_inline,
                &mut candidates,
                &mut dropped,
                &mut summary_lines,
            );
        }

        if allow_summary {
            candidates.push(CandidateAction {
                action: PrOutboundAction::GitHubSummary {
                    outcome: brief.outcome.clone(),
                    body: summary_lines.join("\n"),
                    include_flowchart: ext.include_flowchart,
                },
                contributing_rules: summary_rules.clone(),
                requires_approval: false,
            });
        }

        let visible_count = brief
            .findings
            .iter()
            .filter(|bf| matches!(bf.effective_mode, RuleMode::Comment | RuleMode::Block))
            .count();

        if ext.emit_ci_check {
            let conclusion = if brief.blocking {
                CiConclusion::ActionRequired
            } else if visible_count == 0 {
                CiConclusion::Success
            } else {
                CiConclusion::Neutral
            };
            candidates.push(CandidateAction {
                action: PrOutboundAction::CiCheck {
                    name: "triage/review".to_owned(),
                    conclusion,
                    summary: brief.summary.clone(),
                },
                contributing_rules: summary_rules,
                requires_approval: false,
            });
        }

        if ext.auto_merge_on_clean
            && brief.outcome == PrOutcome::Pass
            && !brief.blocking
            && visible_count == 0
        {
            candidates.push(CandidateAction {
                action: PrOutboundAction::AutoMerge {
                    repo: ctx.review().repo.clone(),
                    pr_number: ctx.review().pr_number,
                    reason: format!(
                        "clean review for {}@{}: zero visible findings",
                        ctx.subject(),
                        ctx.revision()
                    ),
                },
                contributing_rules: Vec::new(),
                requires_approval: false,
            });
        }

        Ok(ActionPlan {
            candidates,
            dropped,
        })
    }
}
