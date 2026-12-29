use serde::{Deserialize, Serialize};
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactReader, ArtifactSpec,
    Audience, ContextScope,
};
use triage_proto::builtin::improve::NoiseDemotionImprover;
use triage_proto::domain::{
    AnalyzerOutput, ExecutionMode, Finding, OutcomeEvent, PolicyError, PolicySnapshot, RuleMode,
    TriageDomain,
};
use triage_proto::hooks::StageError;
use triage_proto::keys::{
    ArtifactKey, ContentHash, Fingerprint, KeyError, PluginId, PluginVersion, RevisionKey, RuleId,
    RunId, SubjectKey,
};
use triage_proto::stages::{
    ActionPlan, ActionPlanner, Analyzer, AnchorPlacement, Brief, BriefFinding, BriefStageInput,
    BriefSynthesizer, CandidateAction, EventRouter, GatherPlugin, ImproveOutput, Improver,
    ReadOnlyContext, ReviewPlan, RouteCommand, RouteOutput, RunMeta,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AcmeDomain;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ServiceEdge {
    pub from_service: String,
    pub to_service: String,
    pub fanout_weight: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AcmeDeployTrigger {
    pub run_id: RunId,
    pub release_id: String,
    pub revision: RevisionKey,
    pub changed_service: String,
    pub edges: Vec<ServiceEdge>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AcmeReviewContext {
    pub release_id: String,
    pub changed_service: String,
    pub edges: Vec<ServiceEdge>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AcmeWorkflowRequest {
    NotifyCab { release_id: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct GraphPath {
    pub nodes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AcmeFindingExt {
    pub blast_radius_score: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum AcmeOutcome {
    Clear,
    ServiceOwnerReview,
    ArchitectureBlock,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct AcmePolicyExt {
    pub block_blast_radius: u16,
}

impl Default for AcmePolicyExt {
    fn default() -> Self {
        Self {
            block_blast_radius: 80,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum AcmePolicyPatch {
    SetBlockBlastRadius(u16),
}

pub(crate) fn apply_acme_policy_patch(
    ext: &mut AcmePolicyExt,
    patch: &AcmePolicyPatch,
) -> Result<(), PolicyError> {
    match patch {
        AcmePolicyPatch::SetBlockBlastRadius(threshold) => {
            if *threshold == 0 || *threshold > 100 {
                return Err(PolicyError::ExtPatchRejected {
                    reason: format!("block_blast_radius must be 1..=100, got {threshold}"),
                });
            }
            ext.block_blast_radius = *threshold;
            Ok(())
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum AcmeOutboundAction {
    ServiceGraphComment {
        path: GraphPath,
        score: u16,
        body: String,
    },
    ArchitectureGateCheck {
        release_id: String,
        outcome: AcmeOutcome,
        blocking: bool,
    },
    PagerDutyAlert {
        service: String,
        summary: String,
    },
}

impl TriageDomain for AcmeDomain {
    type Trigger = AcmeDeployTrigger;
    type ReviewContext = AcmeReviewContext;
    type WorkflowRequest = AcmeWorkflowRequest;
    type Anchor = GraphPath;
    type FindingExt = AcmeFindingExt;
    type BriefOutcome = AcmeOutcome;
    type OutboundAction = AcmeOutboundAction;
    type PolicyExt = AcmePolicyExt;
    type PolicyPatch = AcmePolicyPatch;
}

// ---------------- Custom Enterprise Artifact ----------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LadybugGraph {
    pub root_service: String,
    pub edges: Vec<ServiceEdge>,
}

impl ArtifactSpec for LadybugGraph {
    const PLUGIN: &'static str = "acme.ladybug";
    const NAME: &'static str = "service-graph";
    const SCHEMA: &'static str = "acme.ladybug.service-graph.v1";
    const AUDIENCE: Audience = Audience::Lean;
}

const _: [(); 1] = [(); LadybugGraph::IS_VALID as usize];

// ---------------- Stage Implementations ----------------

pub(crate) struct AcmeEventRouter;

impl EventRouter<AcmeDomain> for AcmeEventRouter {
    fn route(
        &self,
        trigger: &AcmeDeployTrigger,
        _policy: &PolicySnapshot<AcmeDomain>,
    ) -> Result<RouteOutput<AcmeDomain>, StageError> {
        if trigger.edges.is_empty() {
            return Ok(RouteOutput {
                commands: vec![RouteCommand::StartWorkflow(
                    AcmeWorkflowRequest::NotifyCab {
                        release_id: trigger.release_id.clone(),
                    },
                )],
            });
        }
        let subject = SubjectKey::parse(format!("acme:release/{}", trigger.release_id))?;
        Ok(RouteOutput {
            commands: vec![RouteCommand::RunReview(ReviewPlan {
                run_id: trigger.run_id.clone(),
                subject,
                revision: trigger.revision.clone(),
                review: AcmeReviewContext {
                    release_id: trigger.release_id.clone(),
                    changed_service: trigger.changed_service.clone(),
                    edges: trigger.edges.clone(),
                },
            })],
        })
    }
}

pub(crate) struct LadybugGatherPlugin {
    id: PluginId,
    version: PluginVersion,
}

impl LadybugGatherPlugin {
    pub(crate) fn new(version: PluginVersion) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("acme.ladybug")?,
            version,
        })
    }
}

impl GatherPlugin<AcmeDomain> for LadybugGatherPlugin {
    fn id(&self) -> PluginId {
        self.id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![LadybugGraph::descriptor()?])
    }

    fn cache_input_hash(&self, meta: &RunMeta<AcmeDomain>) -> Option<ContentHash> {
        let bytes = serde_json::to_vec(&(
            "ladybug-input:v1",
            &meta.review.changed_service,
            &meta.review.edges,
        ))
        .ok()?;
        Some(ContentHash::from_bytes(&bytes))
    }

    fn gather(&self, meta: &RunMeta<AcmeDomain>) -> Result<ArtifactBatch, StageError> {
        let graph = LadybugGraph {
            root_service: meta.review.changed_service.clone(),
            edges: meta.review.edges.clone(),
        };
        let mut builder = ArtifactBatchBuilder::new(self.id.clone(), self.version.clone());
        builder.put(&graph)?;
        Ok(builder.finish())
    }
}

pub(crate) struct BlastRadiusAnalyzer {
    id: PluginId,
    version: PluginVersion,
}

impl BlastRadiusAnalyzer {
    pub(crate) fn new(version: PluginVersion) -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse("acme.blast")?,
            version,
        })
    }
}

impl Analyzer<AcmeDomain> for BlastRadiusAnalyzer {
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
        Ok(vec![LadybugGraph::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<AcmeDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<AcmeDomain>, StageError> {
        let graph = artifacts.get_required::<LadybugGraph>()?;
        let rule_fanout = RuleId::from_parts(&self.id, "fanout-risk")?;
        let mut findings = Vec::new();

        for edge in &graph.payload.edges {
            if edge.from_service == graph.payload.root_service && edge.fanout_weight >= 50 {
                let path = GraphPath {
                    nodes: vec![edge.from_service.clone(), edge.to_service.clone()],
                };
                let fp = Fingerprint::derive(&rule_fanout, &edge.from_service, &edge.to_service);
                findings.push(Finding {
                    rule_id: rule_fanout.clone(),
                    fingerprint: fp,
                    title: format!(
                        "High blast radius from {} to {}",
                        edge.from_service, edge.to_service
                    ),
                    summary: format!(
                        "Downstream fanout weight {} affects critical path.",
                        edge.fanout_weight
                    ),
                    anchor: Some(path),
                    confidence_bps: Some(9_200),
                    ext: AcmeFindingExt {
                        blast_radius_score: edge.fanout_weight,
                    },
                });
            }
        }

        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings,
            ruled_out: Vec::new(),
            notes: vec!["evaluated LadybugGraph fanout weights".to_owned()],
            skipped: false,
            incomplete: None,
        })
    }
}

pub(crate) struct AcmeBriefSynthesizer;

impl BriefSynthesizer<AcmeDomain> for AcmeBriefSynthesizer {
    fn synthesize(
        &self,
        input: &BriefStageInput<AcmeDomain>,
        ctx: &ReadOnlyContext<AcmeDomain>,
    ) -> Result<Brief<AcmeDomain>, StageError> {
        let block_threshold = ctx.policy().policy.ext.block_blast_radius;
        let mut brief_findings = Vec::with_capacity(input.findings.len());
        let mut max_score: u16 = 0;

        for f in &input.findings {
            let rp = ctx.policy().policy.effective_rule(&f.rule_id);
            if matches!(rp.mode, RuleMode::Comment | RuleMode::Block) {
                max_score = max_score.max(f.ext.blast_radius_score);
            }
            let placement = match &f.anchor {
                Some(path) => AnchorPlacement::Anchored(path.clone()),
                None => AnchorPlacement::Unanchored,
            };
            brief_findings.push(BriefFinding {
                finding: f.clone(),
                effective_mode: rp.mode,
                weight_bps: rp.weight_bps,
                placement,
            });
        }

        let (blocking, outcome) = if max_score >= block_threshold {
            (true, AcmeOutcome::ArchitectureBlock)
        } else if max_score > 0 {
            (false, AcmeOutcome::ServiceOwnerReview)
        } else {
            (false, AcmeOutcome::Clear)
        };

        Ok(Brief {
            incomplete: None,
            blocking,
            outcome,
            summary: format!(
                "Acme release {} max_blast_radius={} (threshold={})",
                ctx.review().release_id,
                max_score,
                block_threshold
            ),
            findings: brief_findings,
            open_questions: Vec::new(),
            renderable_keys: ctx.view(ContextScope::Full).list_renderable_keys(),
            failed_analyzers: input.failed_analyzers.clone(),
        })
    }
}

pub(crate) struct AcmeActionPlanner;

impl ActionPlanner<AcmeDomain> for AcmeActionPlanner {
    fn plan_actions(
        &self,
        brief: &Brief<AcmeDomain>,
        ctx: &ReadOnlyContext<AcmeDomain>,
    ) -> Result<ActionPlan<AcmeDomain>, StageError> {
        let mut actions = Vec::new();
        let mut rules = Vec::new();

        for bf in &brief.findings {
            if !rules.contains(&bf.finding.rule_id) {
                rules.push(bf.finding.rule_id.clone());
            }
            if let AnchorPlacement::Anchored(path) = &bf.placement {
                actions.push(CandidateAction {
                    action: AcmeOutboundAction::ServiceGraphComment {
                        path: path.clone(),
                        score: bf.finding.ext.blast_radius_score,
                        body: bf.finding.title.clone(),
                    },
                    contributing_rules: vec![bf.finding.rule_id.clone()],
                    requires_approval: false,
                });
            }
        }

        actions.push(CandidateAction {
            action: AcmeOutboundAction::ArchitectureGateCheck {
                release_id: ctx.review().release_id.clone(),
                outcome: brief.outcome,
                blocking: brief.blocking,
            },
            contributing_rules: rules.clone(),
            requires_approval: false,
        });

        if brief.blocking {
            actions.push(CandidateAction {
                action: AcmeOutboundAction::PagerDutyAlert {
                    service: ctx.review().changed_service.clone(),
                    summary: brief.summary.clone(),
                },
                contributing_rules: rules,
                requires_approval: false,
            });
        }

        Ok(ActionPlan::from_candidates(actions))
    }
}

/// Domain-specific improver combining core noise demotion with an Acme `PolicyExt` patch.
pub(crate) struct AcmeImprover {
    base: NoiseDemotionImprover,
    tighten_blast_radius_to: Option<u16>,
}

impl AcmeImprover {
    pub(crate) const fn new(
        min_samples: usize,
        fp_threshold_bps: u16,
        tighten_blast_radius_to: Option<u16>,
    ) -> Self {
        Self {
            base: NoiseDemotionImprover::new(min_samples, fp_threshold_bps),
            tighten_blast_radius_to,
        }
    }
}

impl Improver<AcmeDomain> for AcmeImprover {
    fn propose(
        &self,
        outcomes: &[OutcomeEvent],
        policy: &PolicySnapshot<AcmeDomain>,
    ) -> Result<ImproveOutput<AcmeDomain>, StageError> {
        let mut out = self.base.propose(outcomes, policy)?;
        if let Some(target_threshold) = self.tighten_blast_radius_to
            && let Some(first) = out.proposals.first_mut()
        {
            first
                .ext_patches
                .push(AcmePolicyPatch::SetBlockBlastRadius(target_threshold));
        }
        Ok(out)
    }
}
