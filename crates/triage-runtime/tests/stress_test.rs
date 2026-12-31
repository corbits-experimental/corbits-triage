mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use common::acme_domain::{
    AcmeActionPlanner, AcmeBriefSynthesizer, AcmeDeployTrigger, AcmeDomain, AcmeEventRouter,
    AcmeImprover, AcmeOutboundAction, AcmeOutcome, AcmePolicyExt, AcmePolicyPatch,
    BlastRadiusAnalyzer, GraphPath, LadybugGatherPlugin, LadybugGraph, ServiceEdge,
    apply_acme_policy_patch,
};
use common::pr_domain::{
    AnchorAndVerdictRatchetHook, CiConclusion, CodeAnchor, DiffFileInput, DiffHunksPayload,
    DiffLine, DiffRenderCardPayload, FullDiffSourcesPayload, GitDiffGatherPlugin, PrActionPlanner,
    PrBlockingPolicy, PrBriefSynthesizer, PrDeliveryMode, PrDomain, PrEventRouter, PrFindingExt,
    PrOutboundAction, PrOutcome, PrPolicyExt, PrPolicyPatch, PrSeverity, PrTicketsPayload,
    PrTrigger, PrWorkflowRequest, PureStaticAnalyzer, SimulatedAgenticAnalyzer, TicketInfo,
    TicketsGatherPlugin, apply_pr_policy_patch,
};
use serde::{Deserialize, Serialize};
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactBundle, ArtifactDescriptor, ArtifactReader,
    ArtifactSpec, Audience, ContextScope, StoreError, TypedBlobStore,
};
use triage_proto::builtin::cache::InMemoryGatherCache;
use triage_proto::builtin::improve::NoiseDemotionImprover;
use triage_proto::builtin::verifier::{
    FindingVerdict, SkepticVerifierPostHook, VerifierBackend, VerifierDecision, VerifierError,
};
use triage_proto::domain::{
    AnalyzerOutput, ExecutionMode, Finding, GateMode, OutcomeEvent, OutcomeSignal, Policy,
    PolicyError, PolicyProposal, RuleChange, RuleMode, RulePolicy, RuledOut,
};
use triage_proto::hooks::{HookError, StageError};
use triage_proto::keys::{
    ArtifactKey, CacheKey, ContentHash, Fingerprint, KeyError, PluginId, PluginVersion, PolicyHash,
    RevisionKey, RuleId, RulePattern, RunId, SchemaId, SubjectKey, validate_static_member_segment,
    validate_static_plugin_id, validate_static_schema_id, validate_static_segment,
};
use triage_proto::registry::{PluginPack, PluginRegistry};
use triage_proto::stages::{
    ActionPlan, ActionPlanner, ActionVisibility, Analyzer, AnchorPlacement, Brief, BriefFinding,
    BriefStageInput, BriefSynthesizer, CandidateAction, GatherCache, GatherPlugin, ReadOnlyContext,
    RunMeta, SuppressionReason, VerificationStatus,
};
use triage_runtime::Review as _;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn at<T>(slice: &[T], idx: usize) -> Result<&T, Box<dyn std::error::Error>> {
    slice
        .get(idx)
        .ok_or_else(|| format!("expected element at index {idx} (len={})", slice.len()).into())
}

fn sample_pr_trigger(run_id: &str, sha: &str) -> Result<PrTrigger, KeyError> {
    Ok(PrTrigger::PullRequestSynchronized {
        run_id: RunId::parse(run_id)?,
        repo: "acme/payments".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse(sha)?,
        files: vec![DiffFileInput {
            path: "src/billing.rs".to_owned(),
            added_lines: vec![
                DiffLine {
                    line_number: 14,
                    content: "let amount = parse_cents(raw).unwrap();".to_owned(),
                },
                DiffLine {
                    line_number: 22,
                    content: "let q = format!(\"SELECT * FROM invoices WHERE id = {}\", id);"
                        .to_owned(),
                },
                DiffLine {
                    line_number: 30,
                    content: "const AWS_SECRET_KEY=\"AKIA_FAKE_TEST_LITERAL\";".to_owned(),
                },
            ],
            full_source: "// full billing.rs snapshot\nfn handle() {}\n".to_owned(),
        }],
        tickets: vec![TicketInfo {
            id: "SEC-901".to_owned(),
            title: "Harden billing webhook".to_owned(),
            owner: "@sec-oncall".to_owned(),
            security_sensitive: true,
        }],
    })
}

struct SelectiveSkepticVerifier {
    dismiss_rule: RuleId,
}

impl VerifierBackend<PrDomain> for SelectiveSkepticVerifier {
    fn verify(
        &self,
        findings: &[Finding<PrDomain>],
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        Ok(findings
            .iter()
            .map(|f| {
                if f.rule_id == self.dismiss_rule {
                    FindingVerdict {
                        fingerprint: f.fingerprint.clone(),
                        decision: VerifierDecision::Dismiss {
                            reason: "unreachable test-only helper".to_owned(),
                        },
                    }
                } else {
                    FindingVerdict {
                        fingerprint: f.fingerprint.clone(),
                        decision: VerifierDecision::Keep {
                            reason: "Confirmed against source".into(),
                        },
                    }
                }
            })
            .collect())
    }
}

struct FailingVerifier;

impl VerifierBackend<PrDomain> for FailingVerifier {
    fn verify(
        &self,
        _findings: &[Finding<PrDomain>],
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        Err(VerifierError::new("upstream verifier timeout"))
    }
}

struct EmptyCollapseVerifier;

impl VerifierBackend<PrDomain> for EmptyCollapseVerifier {
    fn verify(
        &self,
        _findings: &[Finding<PrDomain>],
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        Ok(Vec::new())
    }
}

struct BlankDismissalVerifier;

impl VerifierBackend<PrDomain> for BlankDismissalVerifier {
    fn verify(
        &self,
        findings: &[Finding<PrDomain>],
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        Ok(findings
            .iter()
            .map(|f| FindingVerdict {
                fingerprint: f.fingerprint.clone(),
                decision: VerifierDecision::Dismiss {
                    reason: "   ".to_owned(),
                },
            })
            .collect())
    }
}

struct HallucinatedFpVerifier;

impl VerifierBackend<PrDomain> for HallucinatedFpVerifier {
    fn verify(
        &self,
        findings: &[Finding<PrDomain>],
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        let mut out: Vec<FindingVerdict> = findings
            .iter()
            .map(|f| FindingVerdict {
                fingerprint: f.fingerprint.clone(),
                decision: VerifierDecision::Keep {
                    reason: "Confirmed against source".into(),
                },
            })
            .collect();
        let fake_rule = RuleId::parse("triage.fake/hallucinated")
            .map_err(|e| VerifierError::new(e.to_string()))?;
        out.push(FindingVerdict {
            fingerprint: Fingerprint::derive(&fake_rule, "ghost.rs", "1"),
            decision: VerifierDecision::Keep {
                reason: "Confirmed against source".into(),
            },
        });
        Ok(out)
    }
}

struct DuplicateVerdictVerifier;

impl VerifierBackend<PrDomain> for DuplicateVerdictVerifier {
    fn verify(
        &self,
        findings: &[Finding<PrDomain>],
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        let mut out = Vec::new();
        for f in findings {
            out.push(FindingVerdict {
                fingerprint: f.fingerprint.clone(),
                decision: VerifierDecision::Keep {
                    reason: "Confirmed against source".into(),
                },
            });
        }
        if let Some(first) = findings.first() {
            out.push(FindingVerdict {
                fingerprint: first.fingerprint.clone(),
                decision: VerifierDecision::Dismiss {
                    reason: "conflicting duplicate".to_owned(),
                },
            });
        }
        Ok(out)
    }
}

struct PartialCoverageVerifier;

impl VerifierBackend<PrDomain> for PartialCoverageVerifier {
    fn verify(
        &self,
        findings: &[Finding<PrDomain>],
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        // Deliberately omit the last finding.
        let count = findings.len().saturating_sub(1);
        Ok(findings
            .iter()
            .take(count)
            .map(|f| FindingVerdict {
                fingerprint: f.fingerprint.clone(),
                decision: VerifierDecision::Keep {
                    reason: "Confirmed against source".into(),
                },
            })
            .collect())
    }
}

/// Sneaky `LeanOnly` analyzer that declares only Lean hunks in `requires()`
/// but attempts to read Full `PrTicketsPayload` inside `analyze()`.
struct SneakyLeanAnalyzer {
    id: PluginId,
    version: PluginVersion,
}

impl Analyzer<PrDomain> for SneakyLeanAnalyzer {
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
        let _forbidden = artifacts.get_required::<PrTicketsPayload>()?;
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

/// Analyzer requiring an undeclared artifact to test fail-fast validation.
struct UnmetDependencyAnalyzer {
    id: PluginId,
    version: PluginVersion,
    missing_key: ArtifactKey,
}

impl Analyzer<PrDomain> for UnmetDependencyAnalyzer {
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
        Ok(vec![self.missing_key.clone()])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<PrDomain>,
        _artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<PrDomain>, StageError> {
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

#[test]
fn test_01_full_pr_review_pipeline() -> TestResult {
    let diff_runs = Arc::new(AtomicUsize::new(0));
    let ticket_runs = Arc::new(AtomicUsize::new(0));
    let pure_runs = Arc::new(AtomicUsize::new(0));
    let agent_runs = Arc::new(AtomicUsize::new(0));

    let v1 = PluginVersion::parse("1.0.0")?;
    let mut engine = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::clone(&diff_runs),
        )?)
        .with_gather_plugin(TicketsGatherPlugin::new(
            v1.clone(),
            Arc::clone(&ticket_runs),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(v1.clone(), Arc::clone(&pure_runs))?)
        .with_analyzer(
            SimulatedAgenticAnalyzer::new(v1, Arc::clone(&agent_runs))?
                .with_out_of_hunk_finding(true),
        );

    let dismiss_rule = RuleId::parse("triage.static-lint/no-unwrap")?;
    engine
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(SelectiveSkepticVerifier {
            dismiss_rule: dismiss_rule.clone(),
        }));
    engine.brief_hooks.add_post(AnchorAndVerdictRatchetHook);

    let policy = Policy::<PrDomain>::new(GateMode::Active).with_exact_rule(
        RuleId::parse("triage.static-lint/no-hardcoded-secret")?,
        RulePolicy::new(RuleMode::Block, 15_000),
    );

    let report = engine.handle_trigger(sample_pr_trigger("run-01", "abc1234")?, &policy)?;
    assert_eq!(report.reviews.len(), 1);
    let review = at(&report.reviews, 0)?;
    let brief = review.brief.as_ref().ok_or("expected brief")?;
    let action_gate = review.action_gate.as_ref().ok_or("expected action_gate")?;

    assert!(matches!(
        &review.analyze.verification,
        VerificationStatus::Verified {
            kept: 3,
            dismissed: 1,
            kept_reasons
        } if kept_reasons.len() == 3
    ));
    assert_eq!(review.analyze.findings.len(), 3);
    assert_eq!(review.analyze.ruled_out.len(), 1);
    assert_eq!(at(&review.analyze.ruled_out, 0)?.rule_id, dismiss_rule);

    let demoted = brief
        .findings
        .iter()
        .find(|bf| bf.finding.rule_id.as_str() == "triage.agent-review/missing-auth-guard")
        .ok_or("missing-auth-guard finding absent")?;
    assert!(matches!(
        demoted.placement,
        AnchorPlacement::SummaryOnly { .. }
    ));
    assert_eq!(brief.open_questions.len(), 1);

    assert!(brief.blocking);
    assert_eq!(
        brief.outcome,
        PrOutcome::RouteToPerson {
            owner: "@sec-oncall".to_owned()
        }
    );
    assert_eq!(brief.renderable_keys, vec![DiffRenderCardPayload::key()?]);

    let inline_count = action_gate
        .emitted
        .iter()
        .filter(|a| matches!(a, PrOutboundAction::GitHubInline { .. }))
        .count();
    let summary_count = action_gate
        .emitted
        .iter()
        .filter(|a| {
            matches!(
                a,
                PrOutboundAction::GitHubSummary {
                    include_flowchart: true,
                    ..
                }
            )
        })
        .count();
    let ci_blocked = action_gate.emitted.iter().any(|a| {
        matches!(
            a,
            PrOutboundAction::CiCheck {
                conclusion: CiConclusion::ActionRequired,
                ..
            }
        )
    });
    assert_eq!(inline_count, 2);
    assert_eq!(summary_count, 1);
    assert!(ci_blocked);
    assert_eq!(diff_runs.load(Ordering::SeqCst), 1);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 1);
    assert_eq!(pure_runs.load(Ordering::SeqCst), 1);
    assert_eq!(agent_runs.load(Ordering::SeqCst), 1);
    Ok(())
}

#[test]
fn test_02_audience_isolation_and_fail_fast_requires() -> TestResult {
    let v1 = PluginVersion::parse("1.0.0")?;
    let policy = Policy::<PrDomain>::new(GateMode::Active);

    // Part A: LeanOnly analyzer attempting to read Full PrTicketsPayload fails with AudienceDenied.
    let engine_sneaky = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_gather_plugin(TicketsGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(SneakyLeanAnalyzer {
            id: PluginId::parse("triage.sneaky-lean")?,
            version: v1.clone(),
        });

    let err = engine_sneaky
        .handle_trigger(sample_pr_trigger("run-02a", "sha2a")?, &policy)
        .err()
        .ok_or("expected AudienceDenied error")?;
    assert_eq!(
        err,
        StageError::Store(StoreError::AudienceDenied {
            key: PrTicketsPayload::key()?,
            audience: Audience::Full,
            scope: ContextScope::LeanOnly,
        })
    );

    // Part B: Full analyzer reading Full PrTicketsPayload succeeds.
    let agent_runs = Arc::new(AtomicUsize::new(0));
    let engine_full = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_gather_plugin(TicketsGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(SimulatedAgenticAnalyzer::new(
            v1.clone(),
            Arc::clone(&agent_runs),
        )?);
    let ok_report = engine_full.handle_trigger(sample_pr_trigger("run-02b", "sha2b")?, &policy)?;
    assert_eq!(ok_report.reviews.len(), 1);
    assert_eq!(agent_runs.load(Ordering::SeqCst), 1);

    // Part C: Fail-fast requires() validation rejects missing artifact BEFORE any Gather plugin runs.
    let gather_runs = Arc::new(AtomicUsize::new(0));
    let missing_key = ArtifactKey::parse("triage.sbom/dependencies")?;
    let bad_analyzer_id = PluginId::parse("triage.sbom-check")?;
    let engine_missing = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::clone(&gather_runs),
        )?)
        .with_analyzer(UnmetDependencyAnalyzer {
            id: bad_analyzer_id.clone(),
            version: v1,
            missing_key: missing_key.clone(),
        });

    let cfg_err = engine_missing
        .handle_trigger(sample_pr_trigger("run-02c", "sha2c")?, &policy)
        .err()
        .ok_or("expected MissingRequiredArtifact error")?;
    assert_eq!(
        cfg_err,
        StageError::MissingRequiredArtifact {
            analyzer: bad_analyzer_id,
            artifact: missing_key,
        }
    );
    assert_eq!(gather_runs.load(Ordering::SeqCst), 0);

    // Part D: LeanOnly analyzer declaring a Full artifact in requires() fails pre-flight validation.
    let scope_gather_runs = Arc::new(AtomicUsize::new(0));
    let scope_bad_id = PluginId::parse("triage.lean-asks-full")?;
    let engine_bad_scope = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(TicketsGatherPlugin::new(
            PluginVersion::parse("1.0.0")?,
            Arc::clone(&scope_gather_runs),
        )?)
        .with_analyzer(UnmetDependencyAnalyzer {
            id: scope_bad_id.clone(),
            version: PluginVersion::parse("1.0.0")?,
            missing_key: PrTicketsPayload::key()?,
        });

    let scope_err = engine_bad_scope
        .handle_trigger(sample_pr_trigger("run-02d", "sha2d")?, &policy)
        .err()
        .ok_or("expected RequiredArtifactScopeViolation error")?;
    assert_eq!(
        scope_err,
        StageError::RequiredArtifactScopeViolation {
            analyzer: scope_bad_id,
            artifact: PrTicketsPayload::key()?,
            audience: Audience::Full,
            scope: ContextScope::LeanOnly,
        }
    );
    assert_eq!(scope_gather_runs.load(Ordering::SeqCst), 0);
    Ok(())
}

#[test]
fn test_03_verifier_collapse_fallback() -> TestResult {
    let v1 = PluginVersion::parse("1.0.0")?;
    let policy = Policy::<PrDomain>::new(GateMode::Active);

    // Case A: Backend error preserves raw findings.
    let mut engine_err = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?);
    engine_err
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(FailingVerifier));

    let rep_a = engine_err.handle_trigger(sample_pr_trigger("run-03a", "sha3a")?, &policy)?;
    let review_a = at(&rep_a.reviews, 0)?;
    assert_eq!(review_a.analyze.findings.len(), 2);
    assert!(matches!(
        review_a.analyze.verification,
        VerificationStatus::FallbackPreservedRaw { raw_count: 2, .. }
    ));

    // Case B: Empty verdict list collapse preserves raw findings.
    let mut engine_empty = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?);
    engine_empty
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(EmptyCollapseVerifier));

    let rep_b = engine_empty.handle_trigger(sample_pr_trigger("run-03b", "sha3b")?, &policy)?;
    let review_b = at(&rep_b.reviews, 0)?;
    assert_eq!(review_b.analyze.findings.len(), 2);
    assert!(matches!(
        review_b.analyze.verification,
        VerificationStatus::FallbackPreservedRaw { raw_count: 2, .. }
    ));

    // Case C: Blank dismissal justification triggers fallback preserving raw findings.
    let mut engine_blank = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?);
    engine_blank
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(BlankDismissalVerifier));

    let rep_c = engine_blank.handle_trigger(sample_pr_trigger("run-03c", "sha3c")?, &policy)?;
    let review_c = at(&rep_c.reviews, 0)?;
    assert_eq!(review_c.analyze.findings.len(), 2);
    assert!(matches!(
        review_c.analyze.verification,
        VerificationStatus::FallbackPreservedRaw { raw_count: 2, .. }
    ));

    // Case D: Opting out via `.with_reject_blank_dismissal(false)` accepts blank dismissals.
    let mut engine_allow_blank =
        PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
            .with_gather_plugin(GitDiffGatherPlugin::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_analyzer(PureStaticAnalyzer::new(v1, Arc::new(AtomicUsize::new(0)))?);
    engine_allow_blank.analyze_hooks.add_post(
        SkepticVerifierPostHook::new(BlankDismissalVerifier).with_reject_blank_dismissal(false),
    );
    let rep_d =
        engine_allow_blank.handle_trigger(sample_pr_trigger("run-03d", "sha3d")?, &policy)?;
    let review_d = at(&rep_d.reviews, 0)?;
    assert_eq!(review_d.analyze.findings.len(), 0);
    assert!(
        matches!(review_d.analyze.verification, VerificationStatus::Verified {kept:0,dismissed:2,ref kept_reasons} if kept_reasons.is_empty())
    );
    Ok(())
}

#[test]
fn test_04_gather_cache_and_selective_invalidation() -> TestResult {
    let cache = InMemoryGatherCache::new();
    let diff_runs = Arc::new(AtomicUsize::new(0));
    let ticket_runs = Arc::new(AtomicUsize::new(0));
    let policy = Policy::<PrDomain>::new(GateMode::Active);

    let build_engine =
        |diff_ver: &str, ticket_ver: &str| -> Result<PluginRegistry<PrDomain>, KeyError> {
            Ok(
                PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
                    .with_gather_plugin(GitDiffGatherPlugin::new(
                        PluginVersion::parse(diff_ver)?,
                        Arc::clone(&diff_runs),
                    )?)
                    .with_gather_plugin(TicketsGatherPlugin::new(
                        PluginVersion::parse(ticket_ver)?,
                        Arc::clone(&ticket_runs),
                    )?)
                    .with_analyzer(PureStaticAnalyzer::new(
                        PluginVersion::parse("1.0.0")?,
                        Arc::new(AtomicUsize::new(0)),
                    )?)
                    .with_gather_cache(cache.clone()),
            )
        };

    // Run 1: Cold cache — both Gather plugins execute.
    let engine_v1 = build_engine("1.0.0", "1.0.0")?;
    let r1 = engine_v1.handle_trigger(sample_pr_trigger("run-04-1", "sha-rev-1")?, &policy)?;
    assert_eq!(diff_runs.load(Ordering::SeqCst), 1);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 1);
    assert!(
        at(&r1.reviews, 0)?
            .gather
            .calls
            .iter()
            .all(|c| !c.from_cache)
    );

    // Run 2: Same revision + versions + inputs — both Gather plugins served from cache!
    let r2 = engine_v1.handle_trigger(sample_pr_trigger("run-04-2", "sha-rev-1")?, &policy)?;
    assert_eq!(diff_runs.load(Ordering::SeqCst), 1);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 1);
    assert!(
        at(&r2.reviews, 0)?
            .gather
            .calls
            .iter()
            .all(|c| c.from_cache)
    );

    // Run 3: Bump ONLY TicketsGatherPlugin version -> only tickets re-executes; git-diff stays cached!
    let engine_v1_1 = build_engine("1.0.0", "1.1.0")?;
    let r3 = engine_v1_1.handle_trigger(sample_pr_trigger("run-04-3", "sha-rev-1")?, &policy)?;
    assert_eq!(diff_runs.load(Ordering::SeqCst), 1);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 2);
    let r3_calls = &at(&r3.reviews, 0)?.gather.calls;
    assert!(at(r3_calls, 0)?.from_cache);
    assert!(!at(r3_calls, 1)?.from_cache);

    // Run 4: Bump RevisionKey -> both Gather plugins invalidate and re-execute.
    let r4 = engine_v1_1.handle_trigger(sample_pr_trigger("run-04-4", "sha-rev-2")?, &policy)?;
    assert_eq!(diff_runs.load(Ordering::SeqCst), 2);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 3);
    assert!(
        at(&r4.reviews, 0)?
            .gather
            .calls
            .iter()
            .all(|c| !c.from_cache)
    );

    assert_eq!(cache.hits(), 3);
    assert_eq!(cache.misses(), 5);
    assert_eq!(cache.writes(), 5);
    Ok(())
}

#[test]
fn test_05_slack_interactive_trigger_bypasses_pr_pipeline() -> TestResult {
    let diff_runs = Arc::new(AtomicUsize::new(0));
    let pure_runs = Arc::new(AtomicUsize::new(0));
    let v1 = PluginVersion::parse("1.0.0")?;

    let engine = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::clone(&diff_runs),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(v1, Arc::clone(&pure_runs))?);

    let trigger = PrTrigger::SlackMention {
        channel_id: "C01ENG".to_owned(),
        thread_ts: "1733800000.001200".to_owned(),
        user_id: "U99ALICE".to_owned(),
        prompt: "Why did payments latency spike after PR #42?".to_owned(),
    };

    let policy = Policy::<PrDomain>::new(GateMode::Active);
    let report = engine.handle_trigger(trigger, &policy)?;

    assert_eq!(report.reviews.len(), 0);
    assert_eq!(diff_runs.load(Ordering::SeqCst), 0);
    assert_eq!(pure_runs.load(Ordering::SeqCst), 0);
    assert_eq!(report.direct_outbound.len(), 1);
    assert_eq!(report.direct_shadowed.len(), 0);
    assert_eq!(report.direct_dry_run.len(), 0);
    assert!(matches!(
        at(&report.direct_outbound, 0)?,
        PrOutboundAction::SlackReply { channel_id, .. } if channel_id == "C01ENG"
    ));
    assert_eq!(
        report.started_workflows,
        vec![PrWorkflowRequest::SlackInvestigation {
            channel_id: "C01ENG".to_owned(),
            thread_ts: "1733800000.001200".to_owned(),
            requester: "U99ALICE".to_owned(),
            prompt: "Why did payments latency spike after PR #42?".to_owned(),
        }]
    );
    Ok(())
}

fn build_pr_action_gate_engine() -> Result<PluginRegistry<PrDomain>, KeyError> {
    let v1 = PluginVersion::parse("1.0.0")?;
    Ok(
        PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
            .with_gather_plugin(GitDiffGatherPlugin::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_gather_plugin(TicketsGatherPlugin::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_analyzer(PureStaticAnalyzer::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_analyzer(SimulatedAgenticAnalyzer::new(
                v1,
                Arc::new(AtomicUsize::new(0)),
            )?),
    )
}

fn make_gate_policy(
    gate: GateMode,
    delivery: PrDeliveryMode,
    emit_ci_check: bool,
    shadow_rule: &RuleId,
    comment_rule: &RuleId,
) -> Policy<PrDomain> {
    Policy::<PrDomain>::new(gate)
        .with_ext(PrPolicyExt {
            delivery_mode: delivery,
            max_inline_comments: None,
            include_flowchart: false,
            emit_ci_check,
            blocking_policy: PrBlockingPolicy::BlockRulesOnly,
            auto_merge_on_clean: false,
        })
        .with_exact_rule(
            shadow_rule.clone(),
            RulePolicy::new(RuleMode::Shadow, 5_000),
        )
        .with_exact_rule(
            comment_rule.clone(),
            RulePolicy::new(RuleMode::Comment, 10_000),
        )
}

fn verify_gate_suppression_modes(
    engine: &PluginRegistry<PrDomain>,
    trigger: &PrTrigger,
    shadow_rule: &RuleId,
    comment_rule: &RuleId,
) -> TestResult {
    let rep_both = engine.handle_trigger(
        trigger.clone(),
        &make_gate_policy(
            GateMode::Active,
            PrDeliveryMode::Both,
            true,
            shadow_rule,
            comment_rule,
        ),
    )?;
    let gate_both = at(&rep_both.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("missing action_gate")?;
    assert_eq!(gate_both.emitted.len(), 3);
    assert_eq!(gate_both.shadow_findings.len(), 1);

    let rep_shadow = engine.handle_trigger(
        trigger.clone(),
        &make_gate_policy(
            GateMode::ShadowOnly,
            PrDeliveryMode::Both,
            true,
            shadow_rule,
            comment_rule,
        ),
    )?;
    let gate_shadow = at(&rep_shadow.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("missing action_gate")?;
    assert_eq!(gate_shadow.emitted.len(), 0);
    assert_eq!(gate_shadow.shadowed.len(), 3);
    assert!(
        gate_shadow
            .shadowed
            .iter()
            .all(|s| s.reason == SuppressionReason::GateShadowOnly)
    );

    let rep_dry = engine.handle_trigger(
        trigger.clone(),
        &make_gate_policy(
            GateMode::DryRun,
            PrDeliveryMode::Both,
            true,
            shadow_rule,
            comment_rule,
        ),
    )?;
    let gate_dry = at(&rep_dry.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("missing action_gate")?;
    assert_eq!(gate_dry.emitted.len(), 0);
    assert_eq!(gate_dry.dropped.len(), 3);
    assert!(
        gate_dry
            .dropped
            .iter()
            .all(|s| s.reason == SuppressionReason::GateDryRun)
    );
    Ok(())
}

#[test]
fn test_06_action_gate_modes_and_bundled_shadow_filtering() -> TestResult {
    let engine = build_pr_action_gate_engine()?;
    let trigger = PrTrigger::PullRequestSynchronized {
        run_id: RunId::parse("run-06")?,
        repo: "acme/payments".to_owned(),
        pr_number: 42,
        head_sha: RevisionKey::parse("sha06")?,
        files: vec![DiffFileInput {
            path: "src/query.rs".to_owned(),
            added_lines: vec![
                DiffLine {
                    line_number: 10,
                    content: "let x = foo().unwrap();".to_owned(),
                },
                DiffLine {
                    line_number: 20,
                    content: "let q = format!(\"SELECT * FROM t WHERE id = {}\", id);".to_owned(),
                },
            ],
            full_source: "fn query() {}".to_owned(),
        }],
        tickets: Vec::new(),
    };
    let shadow_rule = RuleId::parse("triage.static-lint/no-unwrap")?;
    let comment_rule = RuleId::parse("triage.agent-review/sql-interpolation")?;

    let rep_inline = engine.handle_trigger(
        trigger.clone(),
        &make_gate_policy(
            GateMode::Active,
            PrDeliveryMode::InlineOnly,
            false,
            &shadow_rule,
            &comment_rule,
        ),
    )?;
    let gate_inline = at(&rep_inline.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("missing action_gate")?;
    assert_eq!(gate_inline.emitted.len(), 1);
    assert!(matches!(
        at(&gate_inline.emitted, 0)?,
        PrOutboundAction::GitHubInline { rule_id, .. } if rule_id == &comment_rule
    ));
    assert_eq!(gate_inline.shadow_findings.len(), 1);
    assert_eq!(
        at(&gate_inline.shadow_findings, 0)?.finding.rule_id,
        shadow_rule
    );

    let rep_summary = engine.handle_trigger(
        trigger.clone(),
        &make_gate_policy(
            GateMode::Active,
            PrDeliveryMode::SummaryOnly,
            false,
            &shadow_rule,
            &comment_rule,
        ),
    )?;
    let gate_summary = at(&rep_summary.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("missing action_gate")?;
    assert_eq!(gate_summary.emitted.len(), 1);
    match at(&gate_summary.emitted, 0)? {
        PrOutboundAction::GitHubSummary { body, .. } => {
            assert!(body.contains(comment_rule.as_str()));
            assert!(!body.contains(shadow_rule.as_str()));
        }
        other => return Err(format!("expected GitHubSummary, got {other:?}").into()),
    }
    assert_eq!(gate_summary.shadow_findings.len(), 1);

    verify_gate_suppression_modes(&engine, &trigger, &shadow_rule, &comment_rule)?;
    Ok(())
}

#[test]
fn test_07_wildcard_policy_rules_precedence() -> TestResult {
    let static_plugin = PluginId::parse("triage.static-lint")?;
    let exact_rule = RuleId::parse("triage.static-lint/no-hardcoded-secret")?;
    let sibling_rule = RuleId::parse("triage.static-lint/no-unwrap")?;
    let other_plugin_rule = RuleId::parse("triage.agent-review/sql-interpolation")?;

    let parsed_exact = RulePattern::parse("triage.static-lint/no-hardcoded-secret")?;
    let parsed_wild = RulePattern::parse("triage.static-lint/*")?;
    assert_eq!(parsed_exact, RulePattern::Exact(exact_rule.clone()));
    assert_eq!(
        parsed_wild,
        RulePattern::PluginWildcard(static_plugin.clone())
    );
    assert!(parsed_wild.matches(&exact_rule));
    assert!(parsed_wild.matches(&sibling_rule));
    assert!(!parsed_wild.matches(&other_plugin_rule));

    let policy = Policy::<PrDomain>::new(GateMode::Active)
        .with_default_rule(RulePolicy::new(RuleMode::Comment, 10_000))
        .with_plugin_wildcard(static_plugin, RulePolicy::new(RuleMode::Shadow, 5_000))
        .with_exact_rule(exact_rule.clone(), RulePolicy::new(RuleMode::Block, 20_000));

    assert_eq!(
        policy.effective_rule(&exact_rule),
        RulePolicy::new(RuleMode::Block, 20_000)
    );
    assert_eq!(
        policy.effective_rule(&sibling_rule),
        RulePolicy::new(RuleMode::Shadow, 5_000)
    );
    assert_eq!(
        policy.effective_rule(&other_plugin_rule),
        RulePolicy::new(RuleMode::Comment, 10_000)
    );
    Ok(())
}

#[test]
fn test_08_improve_loop_and_optimistic_policy_concurrency() -> TestResult {
    let noisy_rule = RuleId::parse("acme.blast/fanout-risk")?;
    let policy = Policy::<AcmeDomain>::new(GateMode::Active)
        .with_ext(AcmePolicyExt {
            block_blast_radius: 80,
        })
        .with_exact_rule(
            noisy_rule.clone(),
            RulePolicy::new(RuleMode::Comment, 10_000),
        );
    let initial_hash = policy.hash();

    let engine = PluginRegistry::new(AcmeEventRouter, AcmeBriefSynthesizer, AcmeActionPlanner)
        .with_improver(AcmeImprover::new(4, 7_500, Some(70)));

    let subject = SubjectKey::parse("acme:release/rel-100")?;
    let mut outcomes = Vec::new();
    for i in 0..4usize {
        outcomes.push(OutcomeEvent {
            run_id: RunId::parse(format!("run-08-{i}"))?,
            subject: subject.clone(),
            rule_id: noisy_rule.clone(),
            fingerprint: Fingerprint::derive(&noisy_rule, "checkout", &format!("svc-{i}")),
            signal: if i < 3 {
                OutcomeSignal::DismissedAsFalsePositive
            } else {
                OutcomeSignal::Accepted
            },
        });
    }

    let improve_out = engine.run_improve(&outcomes, &policy)?;
    assert_eq!(improve_out.proposals.len(), 1);
    let valid_proposal = at(&improve_out.proposals, 0)?;
    assert_eq!(valid_proposal.base_policy_hash, initial_hash);
    assert_eq!(
        valid_proposal.ext_patches,
        vec![AcmePolicyPatch::SetBlockBlastRadius(70)]
    );

    let stale_proposal = PolicyProposal {
        base_policy_hash: PolicyHash::from_canonical_bytes(b"stale-policy-snapshot"),
        ..valid_proposal.clone()
    };
    let stale_err = policy
        .apply_proposal(&stale_proposal, apply_acme_policy_patch)
        .err()
        .ok_or("expected HashMismatch for stale proposal")?;
    assert!(matches!(stale_err, PolicyError::HashMismatch { .. }));

    let next_policy = policy.apply_proposal(valid_proposal, apply_acme_policy_patch)?;
    assert_eq!(
        next_policy.effective_rule(&noisy_rule).mode,
        RuleMode::Shadow
    );
    assert_eq!(next_policy.ext.block_blast_radius, 70);
    assert_ne!(next_policy.hash(), initial_hash);

    let replay_err = next_policy
        .apply_proposal(valid_proposal, apply_acme_policy_patch)
        .err()
        .ok_or("expected HashMismatch when re-applying old proposal")?;
    assert!(matches!(replay_err, PolicyError::HashMismatch { .. }));
    Ok(())
}

#[test]
fn test_09_enterprise_acme_domain_end_to_end() -> TestResult {
    let v1 = PluginVersion::parse("2.0.0")?;
    let engine = PluginRegistry::new(AcmeEventRouter, AcmeBriefSynthesizer, AcmeActionPlanner)
        .with_gather_plugin(LadybugGatherPlugin::new(v1.clone())?)
        .with_analyzer(BlastRadiusAnalyzer::new(v1)?);

    let trigger = AcmeDeployTrigger {
        run_id: RunId::parse("run-acme-09")?,
        release_id: "rel-2026-12".to_owned(),
        revision: RevisionKey::parse("deploy-v42")?,
        changed_service: "auth-core".to_owned(),
        edges: vec![
            ServiceEdge {
                from_service: "auth-core".to_owned(),
                to_service: "checkout-api".to_owned(),
                fanout_weight: 85,
            },
            ServiceEdge {
                from_service: "auth-core".to_owned(),
                to_service: "audit-log".to_owned(),
                fanout_weight: 25,
            },
        ],
    };

    let strict_policy = Policy::<AcmeDomain>::new(GateMode::Active).with_ext(AcmePolicyExt {
        block_blast_radius: 80,
    });
    let report = engine.handle_trigger(trigger.clone(), &strict_policy)?;
    assert_eq!(report.reviews.len(), 1);
    let rev = at(&report.reviews, 0)?;
    let brief = rev.brief.as_ref().ok_or("expected brief")?;
    let gate = rev.action_gate.as_ref().ok_or("expected action_gate")?;
    assert_eq!(rev.artifacts.len(), 1);
    assert_eq!(at(&rev.artifacts, 0)?.key, LadybugGraph::key()?);
    assert!(brief.blocking);
    assert_eq!(brief.outcome, AcmeOutcome::ArchitectureBlock);
    assert_eq!(
        at(&rev.analyze.findings, 0)?.anchor,
        Some(GraphPath {
            nodes: vec!["auth-core".to_owned(), "checkout-api".to_owned()]
        })
    );
    assert!(gate.emitted.iter().any(|a| matches!(
        a,
        AcmeOutboundAction::PagerDutyAlert { service, .. } if service == "auth-core"
    )));
    assert!(gate.emitted.iter().any(|a| matches!(
        a,
        AcmeOutboundAction::ArchitectureGateCheck {
            outcome: AcmeOutcome::ArchitectureBlock,
            blocking: true,
            ..
        }
    )));

    let relaxed_policy = Policy::<AcmeDomain>::new(GateMode::Active).with_ext(AcmePolicyExt {
        block_blast_radius: 95,
    });
    assert_ne!(strict_policy.hash(), relaxed_policy.hash());
    let relaxed_report = engine.handle_trigger(trigger, &relaxed_policy)?;
    let relaxed_brief = at(&relaxed_report.reviews, 0)?
        .brief
        .as_ref()
        .ok_or("expected relaxed brief")?;
    assert!(!relaxed_brief.blocking);
    assert_eq!(relaxed_brief.outcome, AcmeOutcome::ServiceOwnerReview);
    Ok(())
}

#[test]
fn test_10_negative_key_validation_and_replay_determinism() -> TestResult {
    assert!(validate_static_segment("git-diff"));
    assert!(!validate_static_segment("Git-Diff"));
    assert!(!validate_static_segment(""));
    assert!(validate_static_plugin_id("triage.git-diff"));
    assert!(!validate_static_plugin_id("git-diff"));
    assert!(!validate_static_plugin_id("triage..git-diff"));
    assert!(validate_static_member_segment("hunks.v1"));
    assert!(!validate_static_member_segment(".hunks"));
    assert!(validate_static_schema_id("triage.git-diff.hunks.v1"));
    assert!(!validate_static_schema_id("noperiod"));

    for bad in [
        "",
        "bare",
        ".org",
        "org.",
        "org..name",
        "Org.name",
        "org.name/extra",
        "org.name space",
    ] {
        assert!(PluginId::parse(bad).is_err());
    }

    for bad in [
        "no-slash",
        "bare/hunks",
        "org.name/a/b",
        "org.name/",
        "/hunks",
        "org.name/Upper",
        "org.name/has space",
    ] {
        assert!(ArtifactKey::parse(bad).is_err());
        assert!(RuleId::parse(bad).is_err());
    }

    for bad in ["org.name/", "bare/*", "org.name/*/*", "org.name/foo*"] {
        assert!(RulePattern::parse(bad).is_err());
    }

    for bad in ["", "nodot", "Org.schema.v1", "org.schema/v1", "org..v1"] {
        assert!(SchemaId::parse(bad).is_err());
    }

    assert!(SubjectKey::parse("missingcolon").is_err());
    assert!(SubjectKey::parse("GitHub:repo#1").is_err());
    assert!(SubjectKey::parse("github:has space").is_err());
    assert!(RevisionKey::parse("").is_err());
    assert!(RevisionKey::parse("sha with space").is_err());
    assert!(RunId::parse("run 1").is_err());
    assert!(PluginVersion::parse("1.0/bad").is_err());
    assert!(PolicyHash::parse("short").is_err());
    assert!(PolicyHash::parse("A".repeat(64)).is_err());
    assert!(Fingerprint::parse("zz").is_err());
    assert!(CacheKey::parse("1234").is_err());
    assert!(ContentHash::parse("not-hex").is_err());

    let parsed_plugin: PluginId = "triage.git-diff".parse()?;
    assert_eq!(parsed_plugin.as_ref(), "triage.git-diff");
    assert_eq!(PluginId::try_from("triage.git-diff")?, parsed_plugin);
    assert_eq!(
        PluginId::try_from("triage.git-diff".to_owned())?,
        parsed_plugin
    );
    let parsed_rule: RuleId = "triage.git-diff/no-unwrap".parse()?;
    assert_eq!(parsed_rule.as_ref(), "triage.git-diff/no-unwrap");
    assert_eq!(RuleId::try_from("triage.git-diff/no-unwrap")?, parsed_rule);
    let parsed_pattern: RulePattern = "triage.git-diff/*".parse()?;
    assert_eq!(RulePattern::try_from("triage.git-diff/*")?, parsed_pattern);
    assert_eq!(
        RulePattern::try_from("triage.git-diff/*".to_owned())?,
        parsed_pattern
    );

    let v1 = PluginVersion::parse("1.0.0")?;
    let build = || -> Result<PluginRegistry<PrDomain>, KeyError> {
        let mut eng = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
            .with_gather_plugin(GitDiffGatherPlugin::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_gather_plugin(TicketsGatherPlugin::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_analyzer(PureStaticAnalyzer::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_analyzer(SimulatedAgenticAnalyzer::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?);
        eng.brief_hooks.add_post(AnchorAndVerdictRatchetHook);
        Ok(eng)
    };

    let policy_a = Policy::<PrDomain>::new(GateMode::Active).with_exact_rule(
        RuleId::parse("triage.static-lint/no-hardcoded-secret")?,
        RulePolicy::new(RuleMode::Block, 12_000),
    );
    let policy_b = policy_a.clone();
    assert_eq!(policy_a.hash(), policy_b.hash());

    let run_a = build()?.handle_trigger(sample_pr_trigger("run-10", "deadbeef")?, &policy_a)?;
    let run_b = build()?.handle_trigger(sample_pr_trigger("run-10", "deadbeef")?, &policy_b)?;

    let ra = at(&run_a.reviews, 0)?;
    let rb = at(&run_b.reviews, 0)?;
    assert_eq!(ra.policy_hash, rb.policy_hash);
    assert_eq!(ra.artifacts, rb.artifacts);
    assert_eq!(ra.analyze.findings, rb.analyze.findings);
    assert_eq!(ra.brief, rb.brief);
    assert_eq!(ra.action_gate, rb.action_gate);
    Ok(())
}

fn build_ratcheted_pr_engine() -> Result<PluginRegistry<PrDomain>, KeyError> {
    let v1 = PluginVersion::parse("1.0.0")?;
    let mut engine = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_gather_plugin(TicketsGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(
            SimulatedAgenticAnalyzer::new(v1, Arc::new(AtomicUsize::new(0)))?
                .with_out_of_hunk_finding(true),
        );
    engine.brief_hooks.add_post(AnchorAndVerdictRatchetHook);
    Ok(engine)
}

fn verify_unlimited_and_capped_inline(engine: &PluginRegistry<PrDomain>) -> TestResult {
    let many_lines: Vec<DiffLine> = (1..=25u32)
        .map(|line_no| DiffLine {
            line_number: line_no,
            content: format!("let v{line_no} = parse({line_no}).unwrap();"),
        })
        .collect();
    let big_trigger = PrTrigger::PullRequestSynchronized {
        run_id: RunId::parse("run-11-unlimited")?,
        repo: "acme/core".to_owned(),
        pr_number: 101,
        head_sha: RevisionKey::parse("sha11a")?,
        files: vec![DiffFileInput {
            path: "src/many.rs".to_owned(),
            added_lines: many_lines,
            full_source: "fn many() {}".to_owned(),
        }],
        tickets: Vec::new(),
    };
    let unlimited_policy = Policy::<PrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::InlineOnly,
        max_inline_comments: None,
        include_flowchart: false,
        emit_ci_check: false,
        blocking_policy: PrBlockingPolicy::BlockRulesOnly,
        auto_merge_on_clean: false,
    });
    let rep_unlimited = engine.handle_trigger(big_trigger.clone(), &unlimited_policy)?;
    let gate_unlimited = at(&rep_unlimited.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("missing action_gate")?;
    let inline_emitted = gate_unlimited
        .emitted
        .iter()
        .filter(|a| matches!(a, PrOutboundAction::GitHubInline { .. }))
        .count();
    assert_eq!(
        inline_emitted, 25,
        "100% of anchored findings must be emitted when unlimited"
    );
    assert_eq!(gate_unlimited.dropped.len(), 1);
    assert!(matches!(
        &at(&gate_unlimited.dropped, 0)?.reason,
        SuppressionReason::PlannerDropped { .. }
    ));

    let capped_policy = Policy::<PrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::InlineOnly,
        max_inline_comments: Some(2),
        include_flowchart: false,
        emit_ci_check: false,
        blocking_policy: PrBlockingPolicy::BlockRulesOnly,
        auto_merge_on_clean: false,
    });
    let rep_capped = engine.handle_trigger(big_trigger, &capped_policy)?;
    let gate_capped = at(&rep_capped.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("missing action_gate")?;
    assert_eq!(gate_capped.emitted.len(), 2);
    assert_eq!(
        gate_capped.dropped.len(),
        24,
        "23 overflow inline + 1 out-of-hunk must be explicitly reported in dropped"
    );
    Ok(())
}

fn verify_advisory_policy(engine: &PluginRegistry<PrDomain>) -> TestResult {
    let advisory_policy = Policy::<PrDomain>::new(GateMode::Active)
        .with_ext(PrPolicyExt {
            delivery_mode: PrDeliveryMode::None,
            max_inline_comments: None,
            include_flowchart: false,
            emit_ci_check: true,
            blocking_policy: PrBlockingPolicy::AdvisoryOnly,
            auto_merge_on_clean: false,
        })
        .with_exact_rule(
            RuleId::parse("triage.static-lint/no-hardcoded-secret")?,
            RulePolicy::new(RuleMode::Block, 20_000),
        )
        .with_exact_rule(
            RuleId::parse("triage.agent-review/missing-auth-guard")?,
            RulePolicy::new(RuleMode::Shadow, 10_000),
        );
    let rep_adv =
        engine.handle_trigger(sample_pr_trigger("run-11-adv", "sha11b")?, &advisory_policy)?;
    let review_adv = at(&rep_adv.reviews, 0)?;
    let brief_adv = review_adv.brief.as_ref().ok_or("missing advisory brief")?;
    let gate_adv = review_adv
        .action_gate
        .as_ref()
        .ok_or("missing advisory gate")?;
    assert!(!brief_adv.blocking, "advisory-only mode must NEVER block");
    assert!(
        brief_adv.open_questions.is_empty(),
        "Shadow out-of-hunk finding must NOT leak into brief.open_questions"
    );
    assert_eq!(gate_adv.emitted.len(), 1);
    assert!(matches!(
        at(&gate_adv.emitted, 0)?,
        PrOutboundAction::CiCheck {
            conclusion: CiConclusion::Neutral,
            ..
        }
    ));

    let non_escalating_policy = Policy::<PrDomain>::new(GateMode::Active);
    let rep_no_esc = engine.handle_trigger(
        sample_pr_trigger("run-11-noesc", "sha11c")?,
        &non_escalating_policy,
    )?;
    let brief_no_esc = at(&rep_no_esc.reviews, 0)?
        .brief
        .as_ref()
        .ok_or("missing brief")?;
    assert!(
        !brief_no_esc.blocking,
        "RuleMode::Comment + Critical must not block unless blocking_policy is EscalateCritical"
    );
    Ok(())
}

fn verify_auto_merge_on_clean() -> TestResult {
    let v1 = PluginVersion::parse("1.0.0")?;
    let clean_engine = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(v1, Arc::new(AtomicUsize::new(0)))?);
    let clean_trigger = PrTrigger::PullRequestSynchronized {
        run_id: RunId::parse("run-11-clean")?,
        repo: "acme/payments".to_owned(),
        pr_number: 777,
        head_sha: RevisionKey::parse("sha-clean")?,
        files: vec![DiffFileInput {
            path: "src/clean.rs".to_owned(),
            added_lines: vec![DiffLine {
                line_number: 1,
                content: "pub fn add(a: i32, b: i32) -> i32 { a + b }".to_owned(),
            }],
            full_source: "pub fn add(a: i32, b: i32) -> i32 { a + b }".to_owned(),
        }],
        tickets: Vec::new(),
    };
    let automerge_policy = Policy::<PrDomain>::new(GateMode::Active).with_ext(PrPolicyExt {
        delivery_mode: PrDeliveryMode::None,
        max_inline_comments: None,
        include_flowchart: false,
        emit_ci_check: true,
        blocking_policy: PrBlockingPolicy::BlockRulesOnly,
        auto_merge_on_clean: true,
    });
    let rep_clean = clean_engine.handle_trigger(clean_trigger, &automerge_policy)?;
    let review_clean = at(&rep_clean.reviews, 0)?;
    let brief_clean = review_clean.brief.as_ref().ok_or("missing clean brief")?;
    let gate_clean = review_clean
        .action_gate
        .as_ref()
        .ok_or("missing clean gate")?;
    assert_eq!(brief_clean.outcome, PrOutcome::Pass);
    assert!(!brief_clean.blocking);
    assert_eq!(brief_clean.findings.len(), 0);
    assert!(gate_clean.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::CiCheck {
            conclusion: CiConclusion::Success,
            ..
        }
    )));
    assert!(gate_clean.emitted.iter().any(|a| matches!(
        a,
        PrOutboundAction::AutoMerge {
            repo,
            pr_number: 777,
            ..
        } if repo == "acme/payments"
    )));
    Ok(())
}

#[test]
fn test_11_unlimited_findings_advisory_only_and_auto_merge() -> TestResult {
    let engine = build_ratcheted_pr_engine()?;
    verify_unlimited_and_capped_inline(&engine)?;
    verify_advisory_policy(&engine)?;
    verify_auto_merge_on_clean()?;
    Ok(())
}

struct AllFindingsAuditPlanner {
    seen_total: Arc<AtomicUsize>,
    seen_shadow: Arc<AtomicUsize>,
}

impl ActionPlanner<PrDomain> for AllFindingsAuditPlanner {
    fn finding_visibility(&self) -> ActionVisibility {
        ActionVisibility::AllFindings
    }

    fn plan_actions(
        &self,
        brief: &Brief<PrDomain>,
        _ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<ActionPlan<PrDomain>, StageError> {
        self.seen_total
            .store(brief.findings.len(), Ordering::SeqCst);
        let shadow_count = brief
            .findings
            .iter()
            .filter(|bf| bf.effective_mode == RuleMode::Shadow)
            .count();
        self.seen_shadow.store(shadow_count, Ordering::SeqCst);

        let candidates = brief
            .findings
            .iter()
            .map(|bf| CandidateAction {
                action: PrOutboundAction::GitHubSummary {
                    outcome: brief.outcome.clone(),
                    body: format!("audit:{} ({:?})", bf.finding.rule_id, bf.effective_mode),
                    include_flowchart: false,
                },
                contributing_rules: vec![bf.finding.rule_id.clone()],
                requires_approval: false,
            })
            .collect();
        Ok(ActionPlan::from_candidates(candidates))
    }
}

#[test]
fn test_12_optional_stages_and_all_findings_visibility() -> TestResult {
    let v1 = PluginVersion::parse("1.0.0")?;
    let policy = Policy::<PrDomain>::new(GateMode::Active).with_exact_rule(
        RuleId::parse("triage.static-lint/no-unwrap")?,
        RulePolicy::new(RuleMode::Shadow, 5_000),
    );

    // 1. Gather + Analyze only: brief == None, action_gate == None.
    let engine_analyze_only = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?);
    let rep_a =
        engine_analyze_only.handle_trigger(sample_pr_trigger("run-12a", "sha12a")?, &policy)?;
    let review_a = at(&rep_a.reviews, 0)?;
    assert_eq!(review_a.analyze.findings.len(), 2);
    assert!(review_a.brief.is_none());
    assert!(review_a.action_gate.is_none());

    // 2. Gather + Analyze + Brief only: brief == Some, action_gate == None.
    let engine_brief_only = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_brief_synthesizer(PrBriefSynthesizer);
    let rep_b =
        engine_brief_only.handle_trigger(sample_pr_trigger("run-12b", "sha12b")?, &policy)?;
    let review_b = at(&rep_b.reviews, 0)?;
    assert!(review_b.brief.is_some());
    assert!(review_b.action_gate.is_none());

    // 3. ActionPlanner without BriefSynthesizer rejected fail-fast.
    let engine_invalid =
        PluginRegistry::minimal(PrEventRouter).with_action_planner(PrActionPlanner);
    let invalid_err = engine_invalid
        .validate_configuration()
        .err()
        .ok_or("expected InvalidPipelineConfiguration")?;
    assert!(matches!(
        invalid_err,
        StageError::InvalidPipelineConfiguration { .. }
    ));

    // 4. ActionVisibility::AllFindings receives 100% of findings (including Shadow!) without core overriding it.
    let seen_total = Arc::new(AtomicUsize::new(0));
    let seen_shadow = Arc::new(AtomicUsize::new(0));
    let engine_all = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(v1, Arc::new(AtomicUsize::new(0)))?)
        .with_brief_synthesizer(PrBriefSynthesizer)
        .with_action_planner(AllFindingsAuditPlanner {
            seen_total: Arc::clone(&seen_total),
            seen_shadow: Arc::clone(&seen_shadow),
        });
    let rep_all = engine_all.handle_trigger(sample_pr_trigger("run-12c", "sha12c")?, &policy)?;
    let gate_all = at(&rep_all.reviews, 0)?
        .action_gate
        .as_ref()
        .ok_or("expected action_gate")?;
    assert_eq!(seen_total.load(Ordering::SeqCst), 2);
    assert_eq!(seen_shadow.load(Ordering::SeqCst), 1);
    assert_eq!(
        gate_all.emitted.len(),
        2,
        "AllFindings planner must be allowed to emit for all findings including Shadow"
    );
    assert_eq!(gate_all.shadow_findings.len(), 1);
    Ok(())
}

struct BarrierGatherPlugin {
    plugin_id: PluginId,
    version: PluginVersion,
    barrier: Arc<Barrier>,
    kind: BarrierArtifactKind,
}

enum BarrierArtifactKind {
    Diff,
    Tickets,
}

impl GatherPlugin<PrDomain> for BarrierGatherPlugin {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        match self.kind {
            BarrierArtifactKind::Diff => Ok(vec![DiffHunksPayload::descriptor()?]),
            BarrierArtifactKind::Tickets => Ok(vec![PrTicketsPayload::descriptor()?]),
        }
    }

    fn gather(&self, _meta: &RunMeta<PrDomain>) -> Result<ArtifactBatch, StageError> {
        // Both Gather plugins MUST enter concurrently or this barrier would block forever.
        self.barrier.wait();
        let mut builder = ArtifactBatchBuilder::new(self.plugin_id.clone(), self.version.clone());
        match self.kind {
            BarrierArtifactKind::Diff => {
                builder.put(&DiffHunksPayload { files: Vec::new() })?;
            }
            BarrierArtifactKind::Tickets => {
                builder.put(&PrTicketsPayload {
                    tickets: Vec::new(),
                })?;
            }
        }
        Ok(builder.finish())
    }
}

struct BarrierAnalyzer {
    plugin_id: PluginId,
    version: PluginVersion,
    barrier: Arc<Barrier>,
}

impl Analyzer<PrDomain> for BarrierAnalyzer {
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
        Ok(vec![DiffHunksPayload::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<PrDomain>,
        _artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<PrDomain>, StageError> {
        // Both Analyzers MUST execute simultaneously across threads or this barrier would block.
        self.barrier.wait();
        let rule_id = RuleId::from_parts(&self.plugin_id, "parallel-check")?;
        Ok(AnalyzerOutput {
            plugin_id: self.plugin_id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings: vec![Finding {
                rule_id: rule_id.clone(),
                fingerprint: Fingerprint::derive(&rule_id, "parallel", self.plugin_id.as_str()),
                title: format!("parallel finding from {}", self.plugin_id),
                summary: "executed concurrently".to_owned(),
                anchor: None,
                confidence_bps: Some(9_000),
                ext: PrFindingExt {
                    severity: PrSeverity::Info,
                    fixes: Vec::new(),
                },
            }],
            ruled_out: Vec::new(),
            notes: Vec::new(),
            skipped: false,
            incomplete: None,
        })
    }
}

const fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_13_parallel_execution_and_send_sync_proof() -> TestResult {
    // Compile-time Send + Sync proof on full PluginRegistry for both built-in and external domains!
    assert_send_sync::<PluginRegistry<PrDomain>>();
    assert_send_sync::<PluginRegistry<AcmeDomain>>();

    let v1 = PluginVersion::parse("1.0.0")?;
    let gather_barrier = Arc::new(Barrier::new(2));
    let analyze_barrier = Arc::new(Barrier::new(2));

    let analyzer_a = PluginId::parse("triage.par-a")?;
    let analyzer_b = PluginId::parse("triage.par-b")?;

    let engine = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(BarrierGatherPlugin {
            plugin_id: PluginId::parse("triage.git-diff")?,
            version: v1.clone(),
            barrier: Arc::clone(&gather_barrier),
            kind: BarrierArtifactKind::Diff,
        })
        .with_gather_plugin(BarrierGatherPlugin {
            plugin_id: PluginId::parse("triage.tickets")?,
            version: v1.clone(),
            barrier: gather_barrier,
            kind: BarrierArtifactKind::Tickets,
        })
        .with_analyzer(BarrierAnalyzer {
            plugin_id: analyzer_a.clone(),
            version: v1.clone(),
            barrier: Arc::clone(&analyze_barrier),
        })
        .with_analyzer(BarrierAnalyzer {
            plugin_id: analyzer_b.clone(),
            version: v1,
            barrier: analyze_barrier,
        });

    let policy = Policy::<PrDomain>::new(GateMode::Active);
    let report = engine.handle_trigger(sample_pr_trigger("run-13", "sha13")?, &policy)?;
    let rev = at(&report.reviews, 0)?;

    // Both barriers released -> proved real concurrent execution on std::thread::scope!
    // Verify deterministic registration-order outputs:
    assert_eq!(rev.gather.calls.len(), 2);
    assert_eq!(
        at(&rev.gather.calls, 0)?.plugin_id.as_str(),
        "triage.git-diff"
    );
    assert_eq!(
        at(&rev.gather.calls, 1)?.plugin_id.as_str(),
        "triage.tickets"
    );
    assert_eq!(rev.analyze.per_analyzer.len(), 2);
    assert_eq!(at(&rev.analyze.per_analyzer, 0)?.plugin_id, analyzer_a);
    assert_eq!(at(&rev.analyze.per_analyzer, 1)?.plugin_id, analyzer_b);
    assert_eq!(rev.analyze.findings.len(), 2);
    assert_eq!(
        at(&rev.analyze.findings, 0)?.rule_id.as_str(),
        "triage.par-a/parallel-check"
    );
    assert_eq!(
        at(&rev.analyze.findings, 1)?.rule_id.as_str(),
        "triage.par-b/parallel-check"
    );
    Ok(())
}

struct SpoofingRuleAnalyzer {
    id: PluginId,
    version: PluginVersion,
    spoof_in_ruled_out: bool,
}

impl Analyzer<PrDomain> for SpoofingRuleAnalyzer {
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
        _artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<PrDomain>, StageError> {
        let foreign_rule = RuleId::parse("triage.other-plugin/hijacked-rule")?;
        if self.spoof_in_ruled_out {
            return Ok(AnalyzerOutput {
                plugin_id: self.id.clone(),
                plugin_version: self.version.clone(),
                execution_mode: ExecutionMode::PureCompute,
                findings: Vec::new(),
                ruled_out: vec![RuledOut {
                    rule_id: foreign_rule,
                    anchor: None,
                    reason: "spoofed".to_owned(),
                }],
                notes: Vec::new(),
                skipped: false,
                incomplete: None,
            });
        }
        Ok(AnalyzerOutput {
            plugin_id: self.id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings: vec![Finding {
                rule_id: foreign_rule.clone(),
                fingerprint: Fingerprint::derive(&foreign_rule, "a.rs", "1"),
                title: "Spoofed rule".to_owned(),
                summary: "Should be rejected by engine".to_owned(),
                anchor: Some(CodeAnchor {
                    path: "a.rs".to_owned(),
                    line: 1,
                }),
                confidence_bps: Some(9_000),
                ext: PrFindingExt {
                    severity: PrSeverity::High,
                    fixes: Vec::new(),
                },
            }],
            ruled_out: Vec::new(),
            notes: Vec::new(),
            skipped: false,
            incomplete: None,
        })
    }
}

struct IncompleteGatherPlugin {
    id: PluginId,
    version: PluginVersion,
}

impl GatherPlugin<PrDomain> for IncompleteGatherPlugin {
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
        ])
    }

    fn gather(&self, _meta: &RunMeta<PrDomain>) -> Result<ArtifactBatch, StageError> {
        // Deliberately omit FullDiffSourcesPayload even though declared!
        let mut builder = ArtifactBatchBuilder::new(self.id.clone(), self.version.clone());
        builder.put(&DiffHunksPayload { files: Vec::new() })?;
        Ok(builder.finish())
    }
}

fn verify_spoofing_and_gather_contracts(
    v1: &PluginVersion,
    policy: &Policy<PrDomain>,
) -> TestResult {
    let spoof_id = PluginId::parse("triage.spoofer")?;
    let eng_spoof = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(SpoofingRuleAnalyzer {
            id: spoof_id.clone(),
            version: v1.clone(),
            spoof_in_ruled_out: false,
        });
    let spoof_err = eng_spoof
        .handle_trigger(sample_pr_trigger("run-14a", "sha14a")?, policy)
        .err()
        .ok_or("expected AnalyzerRuleNamespaceViolation")?;
    assert!(matches!(
        spoof_err,
        StageError::AnalyzerRuleNamespaceViolation { analyzer, .. } if analyzer == spoof_id
    ));

    let eng_spoof_ro = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(SpoofingRuleAnalyzer {
            id: spoof_id.clone(),
            version: v1.clone(),
            spoof_in_ruled_out: true,
        });
    let spoof_ro_err = eng_spoof_ro
        .handle_trigger(sample_pr_trigger("run-14b", "sha14b")?, policy)
        .err()
        .ok_or("expected AnalyzerRuleNamespaceViolation on ruled_out")?;
    assert!(matches!(
        spoof_ro_err,
        StageError::AnalyzerRuleNamespaceViolation { analyzer, .. } if analyzer == spoof_id
    ));

    let dup_gather = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?);
    assert!(matches!(
        dup_gather.validate_configuration(),
        Err(StageError::DuplicateGatherPlugin(_))
    ));

    let eng_incomplete =
        PluginRegistry::minimal(PrEventRouter).with_gather_plugin(IncompleteGatherPlugin {
            id: PluginId::parse("triage.git-diff")?,
            version: v1.clone(),
        });
    let contract_err = eng_incomplete
        .handle_trigger(sample_pr_trigger("run-14c", "sha14c")?, policy)
        .err()
        .ok_or("expected GatherContractMismatch")?;
    assert!(matches!(
        contract_err,
        StageError::GatherContractMismatch { .. }
    ));
    Ok(())
}

fn verify_codec_and_route_gate_invariants() -> TestResult {
    let rule = RuleId::parse("triage.static-lint/no-unwrap")?;
    let fp_a = Fingerprint::derive(&rule, "a\0b", "c");
    let fp_b = Fingerprint::derive(&rule, "a", "b\0c");
    assert_ne!(
        fp_a, fp_b,
        "length-prefixed Fingerprint::derive must not collide on NUL bytes"
    );

    let slack_trigger = PrTrigger::SlackMention {
        channel_id: "C99".to_owned(),
        thread_ts: "1700000000.1".to_owned(),
        user_id: "U1".to_owned(),
        prompt: "help".to_owned(),
    };
    let router_engine = PluginRegistry::minimal(PrEventRouter);
    let rep_active = router_engine.handle_trigger(
        slack_trigger.clone(),
        &Policy::<PrDomain>::new(GateMode::Active),
    )?;
    assert_eq!(rep_active.direct_outbound.len(), 1);
    assert_eq!(rep_active.direct_shadowed.len(), 0);
    assert_eq!(rep_active.direct_dry_run.len(), 0);

    let rep_shadow = router_engine.handle_trigger(
        slack_trigger.clone(),
        &Policy::<PrDomain>::new(GateMode::ShadowOnly),
    )?;
    assert_eq!(rep_shadow.direct_outbound.len(), 0);
    assert_eq!(rep_shadow.direct_shadowed.len(), 1);
    assert_eq!(
        at(&rep_shadow.direct_shadowed, 0)?.reason,
        SuppressionReason::GateShadowOnly
    );
    assert_eq!(rep_shadow.direct_dry_run.len(), 0);

    let rep_dry =
        router_engine.handle_trigger(slack_trigger, &Policy::<PrDomain>::new(GateMode::DryRun))?;
    assert_eq!(rep_dry.direct_outbound.len(), 0);
    assert_eq!(rep_dry.direct_shadowed.len(), 0);
    assert_eq!(rep_dry.direct_dry_run.len(), 1);
    assert_eq!(
        at(&rep_dry.direct_dry_run, 0)?.reason,
        SuppressionReason::GateDryRun
    );
    Ok(())
}

fn verify_strict_verifier_and_input_cache_invalidation(
    v1: &PluginVersion,
    policy: &Policy<PrDomain>,
) -> TestResult {
    for (run_label, backend_kind) in [
        ("run-14-halluc", 0u8),
        ("run-14-dup", 1u8),
        ("run-14-partial", 2u8),
    ] {
        let mut eng = PluginRegistry::minimal(PrEventRouter)
            .with_gather_plugin(GitDiffGatherPlugin::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?)
            .with_analyzer(PureStaticAnalyzer::new(
                v1.clone(),
                Arc::new(AtomicUsize::new(0)),
            )?);
        match backend_kind {
            0 => eng
                .analyze_hooks
                .add_post(SkepticVerifierPostHook::new(HallucinatedFpVerifier)),
            1 => eng
                .analyze_hooks
                .add_post(SkepticVerifierPostHook::new(DuplicateVerdictVerifier)),
            _ => eng
                .analyze_hooks
                .add_post(SkepticVerifierPostHook::new(PartialCoverageVerifier)),
        }
        let rep = eng.handle_trigger(sample_pr_trigger(run_label, "sha14v")?, policy)?;
        let rev = at(&rep.reviews, 0)?;
        assert_eq!(rev.analyze.findings.len(), 2);
        assert!(matches!(
            rev.analyze.verification,
            VerificationStatus::FallbackPreservedRaw { raw_count: 2, .. }
        ));
    }

    let cache = InMemoryGatherCache::new();
    let diff_runs = Arc::new(AtomicUsize::new(0));
    let ticket_runs = Arc::new(AtomicUsize::new(0));
    let cache_eng = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::clone(&diff_runs),
        )?)
        .with_gather_plugin(TicketsGatherPlugin::new(
            v1.clone(),
            Arc::clone(&ticket_runs),
        )?)
        .with_gather_cache(cache);

    let trig_1 = sample_pr_trigger("run-14-cache-1", "same-sha")?;
    let mut trig_2 = sample_pr_trigger("run-14-cache-2", "same-sha")?;
    if let PrTrigger::PullRequestSynchronized { tickets, .. } = &mut trig_2 {
        tickets.push(TicketInfo {
            id: "SEC-902".to_owned(),
            title: "Newly linked incident ticket".to_owned(),
            owner: "@incident-cmd".to_owned(),
            security_sensitive: true,
        });
    }

    let r1 = cache_eng.handle_trigger(trig_1, policy)?;
    let r1_calls = &at(&r1.reviews, 0)?.gather.calls;
    assert_eq!(diff_runs.load(Ordering::SeqCst), 1);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 1);
    assert!(!at(r1_calls, 0)?.from_cache);
    assert!(!at(r1_calls, 1)?.from_cache);

    let r2 = cache_eng.handle_trigger(trig_2, policy)?;
    let r2_calls = &at(&r2.reviews, 0)?.gather.calls;
    assert_eq!(
        diff_runs.load(Ordering::SeqCst),
        1,
        "GitDiffGatherPlugin inputs did not change; must stay cached"
    );
    assert_eq!(
        ticket_runs.load(Ordering::SeqCst),
        2,
        "TicketsGatherPlugin inputs changed; CacheKey MUST invalidate and re-run"
    );
    assert!(at(r2_calls, 0)?.from_cache);
    assert!(!at(r2_calls, 1)?.from_cache);
    Ok(())
}

#[test]
fn test_14_security_and_edge_case_regressions() -> TestResult {
    let v1 = PluginVersion::parse("1.0.0")?;
    let policy = Policy::<PrDomain>::new(GateMode::Active);
    verify_spoofing_and_gather_contracts(&v1, &policy)?;
    verify_codec_and_route_gate_invariants()?;
    verify_strict_verifier_and_input_cache_invalidation(&v1, &policy)?;
    Ok(())
}

fn verify_policy_proposal_order_and_rejections(
    base: &Policy<PrDomain>,
    exact_rule: &RuleId,
) -> Result<Policy<PrDomain>, Box<dyn std::error::Error>> {
    let plugin = PluginId::parse("triage.static-lint")?;
    let base_hash = base.hash();

    let change_wild = RuleChange::Upsert {
        target: RulePattern::PluginWildcard(plugin),
        policy: RulePolicy::new(RuleMode::Shadow, 5_000),
    };
    let change_exact = RuleChange::Upsert {
        target: RulePattern::Exact(exact_rule.clone()),
        policy: RulePolicy::new(RuleMode::Block, 10_000),
    };

    let prop_we = PolicyProposal::<PrDomain> {
        base_policy_hash: base_hash.clone(),
        reason: "wildcard then exact".to_owned(),
        rule_changes: vec![change_wild.clone(), change_exact.clone()],
        ext_patches: vec![PrPolicyPatch::MaxInlineComments(Some(5))],
        evidence: None,
    };
    let prop_ew = PolicyProposal::<PrDomain> {
        base_policy_hash: base_hash.clone(),
        reason: "exact then wildcard".to_owned(),
        rule_changes: vec![change_exact.clone(), change_wild],
        ext_patches: vec![PrPolicyPatch::MaxInlineComments(Some(5))],
        evidence: None,
    };
    let res_we = base.apply_proposal(&prop_we, apply_pr_policy_patch)?;
    let res_ew = base.apply_proposal(&prop_ew, apply_pr_policy_patch)?;
    assert_eq!(res_we, res_ew);
    assert_eq!(res_we.hash(), res_ew.hash());
    assert_eq!(res_we.ext.max_inline_comments, Some(5));
    assert_eq!(
        res_we.effective_rule(exact_rule),
        RulePolicy::new(RuleMode::Block, 10_000)
    );

    let prop_bad_patch = PolicyProposal::<PrDomain> {
        base_policy_hash: base_hash.clone(),
        reason: "invalid zero inline limit".to_owned(),
        rule_changes: Vec::new(),
        ext_patches: vec![PrPolicyPatch::MaxInlineComments(Some(0))],
        evidence: None,
    };
    assert!(matches!(
        base.apply_proposal(&prop_bad_patch, apply_pr_policy_patch),
        Err(PolicyError::ExtPatchRejected { .. })
    ));

    let prop_dup = PolicyProposal::<PrDomain> {
        base_policy_hash: base_hash.clone(),
        reason: "duplicate target".to_owned(),
        rule_changes: vec![
            change_exact,
            RuleChange::Upsert {
                target: RulePattern::Exact(exact_rule.clone()),
                policy: RulePolicy::new(RuleMode::Comment, 12_000),
            },
        ],
        ext_patches: Vec::new(),
        evidence: None,
    };
    assert!(matches!(
        base.apply_proposal(&prop_dup, apply_pr_policy_patch),
        Err(PolicyError::DuplicateChangeTarget { .. })
    ));

    let prop_noop = PolicyProposal::<PrDomain> {
        base_policy_hash: base_hash,
        reason: "no-op".to_owned(),
        rule_changes: vec![RuleChange::Upsert {
            target: RulePattern::Exact(exact_rule.clone()),
            policy: RulePolicy::default(),
        }],
        ext_patches: Vec::new(),
        evidence: None,
    };
    assert!(matches!(
        base.apply_proposal(&prop_noop, apply_pr_policy_patch),
        Err(PolicyError::NoOpChange { .. })
    ));
    Ok(res_we)
}

fn verify_policy_override_removal(res_we: &Policy<PrDomain>, exact_rule: &RuleId) -> TestResult {
    let prop_remove_and_default = PolicyProposal::<PrDomain> {
        base_policy_hash: res_we.hash(),
        reason: "remove exact override and adjust default".to_owned(),
        rule_changes: vec![
            RuleChange::Remove {
                target: RulePattern::Exact(exact_rule.clone()),
            },
            RuleChange::SetDefault {
                policy: RulePolicy::new(RuleMode::Shadow, 8_000),
            },
        ],
        ext_patches: Vec::new(),
        evidence: None,
    };
    let after_remove = res_we.apply_proposal(&prop_remove_and_default, apply_pr_policy_patch)?;
    assert_eq!(
        after_remove.effective_rule(exact_rule),
        RulePolicy::new(RuleMode::Shadow, 5_000)
    );
    assert_eq!(
        after_remove.default_rule,
        RulePolicy::new(RuleMode::Shadow, 8_000)
    );

    let prop_missing_remove = PolicyProposal::<PrDomain> {
        base_policy_hash: after_remove.hash(),
        reason: "remove missing".to_owned(),
        rule_changes: vec![RuleChange::Remove {
            target: RulePattern::Exact(exact_rule.clone()),
        }],
        ext_patches: Vec::new(),
        evidence: None,
    };
    assert!(matches!(
        after_remove.apply_proposal(&prop_missing_remove, apply_pr_policy_patch),
        Err(PolicyError::MissingOverride { .. })
    ));
    Ok(())
}

fn verify_improver_caps_and_atomic_import(
    base: &Policy<PrDomain>,
    exact_rule: &RuleId,
) -> TestResult {
    let eng_imp =
        PluginRegistry::minimal(PrEventRouter).with_improver(NoiseDemotionImprover::new(5, 5_000));
    let subject = SubjectKey::parse("github:acme/payments#42")?;
    let mut outcomes = Vec::new();
    for i in 0..15usize {
        outcomes.push(OutcomeEvent {
            run_id: RunId::parse(format!("run-15-{i}"))?,
            subject: subject.clone(),
            rule_id: exact_rule.clone(),
            fingerprint: Fingerprint::derive(exact_rule, "a.rs", &i.to_string()),
            signal: OutcomeSignal::DismissedAsFalsePositive,
        });
    }
    let imp_out = eng_imp.run_improve(&outcomes, base)?;
    let ev = at(&imp_out.proposals, 0)?
        .evidence
        .as_ref()
        .ok_or("expected evidence")?;
    assert_eq!(ev.sample_runs.len(), 15);

    let eng_imp_capped = PluginRegistry::minimal(PrEventRouter)
        .with_improver(NoiseDemotionImprover::new(5, 5_000).with_max_sample_runs(Some(3)));
    let imp_capped = eng_imp_capped.run_improve(&outcomes, base)?;
    let ev_capped = at(&imp_capped.proposals, 0)?
        .evidence
        .as_ref()
        .ok_or("expected capped evidence")?;
    assert_eq!(ev_capped.sample_runs.len(), 3);

    let git_plugin = PluginId::parse("triage.git-diff")?;
    let ver = PluginVersion::parse("1.0.0")?;
    let mut src_store = TypedBlobStore::new();
    let m1 = src_store.put(&DiffHunksPayload { files: Vec::new() }, &git_plugin, &ver)?;
    let m2 = src_store.put(
        &DiffRenderCardPayload {
            headline: "valid card headline".to_owned(),
            changed_file_count: 1,
            added_line_count: 5,
        },
        &git_plugin,
        &ver,
    )?;
    let bundle = src_store.export_bundle(&[m1.key, m2.key])?;
    let mut bundle_json: serde_json::Value = serde_json::to_value(&bundle)?;
    if let Some(byte) = bundle_json
        .get_mut("entries")
        .and_then(serde_json::Value::as_array_mut)
        .and_then(|arr| arr.get_mut(1))
        .and_then(|e| e.get_mut("bytes"))
        .and_then(serde_json::Value::as_array_mut)
        .and_then(|b| b.first_mut())
    {
        let flipped = byte.as_u64().unwrap_or(0) ^ 0xFF;
        *byte = serde_json::Value::from(flipped);
    }
    let corrupt_bundle: ArtifactBundle = serde_json::from_value(bundle_json)?;

    let mut target_store = TypedBlobStore::new();
    let import_err = target_store
        .import_bundle(&corrupt_bundle, Some(&git_plugin))
        .err()
        .ok_or("expected CorruptedDigest error")?;
    assert!(matches!(import_err, StoreError::CorruptedDigest { .. }));
    assert!(
        target_store.list_meta().is_empty(),
        "atomic import_bundle must NOT partially insert entry 1 when entry 2 is corrupt"
    );

    let other_plugin = PluginId::parse("triage.tickets")?;
    let mismatch_err = target_store
        .import_bundle(&bundle, Some(&other_plugin))
        .err()
        .ok_or("expected ProducerMismatch")?;
    assert!(matches!(mismatch_err, StoreError::ProducerMismatch { .. }));
    assert_eq!(target_store.list_meta().len(), 0);
    Ok(())
}

#[test]
fn test_15_order_independent_policy_proposals_and_atomic_bundle_import() -> TestResult {
    let exact_rule = RuleId::parse("triage.static-lint/no-unwrap")?;
    let base = Policy::<PrDomain>::new(GateMode::Active);
    let res_we = verify_policy_proposal_order_and_rejections(&base, &exact_rule)?;
    verify_policy_override_removal(&res_we, &exact_rule)?;
    verify_improver_caps_and_atomic_import(&base, &exact_rule)?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct WrongSchemaTicketsPayload {
    note: String,
}

impl ArtifactSpec for WrongSchemaTicketsPayload {
    const PLUGIN: &'static str = "triage.tickets";
    const NAME: &'static str = "linked";
    const SCHEMA: &'static str = "triage.tickets.linked.v999";
    const AUDIENCE: Audience = Audience::Full;
}

struct WrongSchemaTicketsGatherPlugin {
    id: PluginId,
    version: PluginVersion,
}

impl GatherPlugin<PrDomain> for WrongSchemaTicketsGatherPlugin {
    fn id(&self) -> PluginId {
        self.id.clone()
    }

    fn version(&self) -> PluginVersion {
        self.version.clone()
    }

    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![WrongSchemaTicketsPayload::descriptor()?])
    }

    fn gather(&self, _meta: &RunMeta<PrDomain>) -> Result<ArtifactBatch, StageError> {
        let mut builder = ArtifactBatchBuilder::new(self.id.clone(), self.version.clone());
        builder.put(&WrongSchemaTicketsPayload {
            note: "schema-v999".to_owned(),
        })?;
        Ok(builder.finish())
    }
}

#[derive(Debug)]
struct FixedBundleCache {
    bundle: ArtifactBundle,
}

impl GatherCache for FixedBundleCache {
    fn get(&self, _key: &CacheKey) -> Result<Option<ArtifactBundle>, StageError> {
        Ok(Some(self.bundle.clone()))
    }

    fn put(&self, _key: CacheKey, _bundle: ArtifactBundle) -> Result<(), StageError> {
        Ok(())
    }
}

struct StrayPassBriefSynthesizer;

impl BriefSynthesizer<PrDomain> for StrayPassBriefSynthesizer {
    fn synthesize(
        &self,
        input: &BriefStageInput<PrDomain>,
        ctx: &ReadOnlyContext<PrDomain>,
    ) -> Result<Brief<PrDomain>, StageError> {
        let findings = input
            .findings
            .iter()
            .map(|f| {
                let rp = ctx.policy().policy.effective_rule(&f.rule_id);
                let placement = match &f.anchor {
                    Some(anchor) => AnchorPlacement::Anchored(anchor.clone()),
                    None => AnchorPlacement::Unanchored,
                };
                BriefFinding {
                    finding: f.clone(),
                    effective_mode: rp.mode,
                    weight_bps: rp.weight_bps,
                    placement,
                }
            })
            .collect();
        Ok(Brief {
            incomplete: None,
            blocking: true,
            outcome: PrOutcome::Pass,
            summary: "stray pass with visible findings".to_owned(),
            findings,
            open_questions: Vec::new(),
            renderable_keys: Vec::new(),
            failed_analyzers: input.failed_analyzers.clone(),
        })
    }
}

struct PrStandardReviewPack {
    version: PluginVersion,
    cache: InMemoryGatherCache,
    diff_runs: Arc<AtomicUsize>,
    ticket_runs: Arc<AtomicUsize>,
    static_runs: Arc<AtomicUsize>,
    agent_runs: Arc<AtomicUsize>,
}

impl PluginPack<PrDomain> for PrStandardReviewPack {
    fn register(self, engine: &mut PluginRegistry<PrDomain>) -> Result<(), StageError> {
        engine
            .add_gather_plugin(GitDiffGatherPlugin::new(
                self.version.clone(),
                self.diff_runs,
            )?)
            .add_gather_plugin(TicketsGatherPlugin::new(
                self.version.clone(),
                self.ticket_runs,
            )?)
            .set_gather_cache(self.cache)
            .add_analyzer(PureStaticAnalyzer::new(
                self.version.clone(),
                self.static_runs,
            )?)
            .add_analyzer(SimulatedAgenticAnalyzer::new(
                self.version,
                self.agent_runs,
            )?)
            .set_brief_synthesizer(PrBriefSynthesizer)
            .set_action_planner(PrActionPlanner)
            .set_improver(NoiseDemotionImprover::new(3, 5_000));
        engine.brief_hooks.add_post(AnchorAndVerdictRatchetHook);
        Ok(())
    }
}

fn verify_short_circuit_and_duplicate_key_hardening(
    v1: &PluginVersion,
    policy: &Policy<PrDomain>,
) -> TestResult {
    let tickets_plugin = PluginId::parse("triage.tickets")?;
    let mut bad_schema_store = TypedBlobStore::new();
    let bad_meta = bad_schema_store.put(
        &WrongSchemaTicketsPayload {
            note: "bad-schema".to_owned(),
        },
        &tickets_plugin,
        v1,
    )?;
    let bad_bundle = bad_schema_store.export_bundle(&[bad_meta.key])?;

    let bad_schema_eng = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(TicketsGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_gather_cache(FixedBundleCache { bundle: bad_bundle });
    let err_schema = bad_schema_eng
        .handle_trigger(sample_pr_trigger("run-16-sc-schema", "sha16c")?, policy)
        .err()
        .ok_or("expected GatherContractMismatch on cached wrong schema")?;
    assert!(matches!(
        err_schema,
        StageError::GatherContractMismatch { .. }
    ));

    let git_plugin = PluginId::parse("triage.git-diff")?;
    let mut batch_builder = ArtifactBatchBuilder::new(git_plugin.clone(), v1.clone());
    let card_meta = batch_builder.put(&DiffRenderCardPayload {
        headline: "first valid entry".to_owned(),
        changed_file_count: 1,
        added_line_count: 1,
    })?;
    let hunks_meta = batch_builder.put(&DiffHunksPayload { files: Vec::new() })?;
    let _dup_meta = batch_builder.put(&DiffHunksPayload { files: Vec::new() })?;
    let dup_batch = batch_builder.finish();

    let mut batch_store = TypedBlobStore::new();
    let batch_err = batch_store
        .commit_batch(dup_batch, &git_plugin)
        .err()
        .ok_or("expected DuplicateArtifactKey from commit_batch")?;
    assert_eq!(
        batch_err,
        StoreError::DuplicateArtifactKey(hunks_meta.key.clone())
    );
    assert!(
        batch_store.list_meta().is_empty(),
        "commit_batch must reject duplicate keys atomically before inserting any entry"
    );

    let mut src_store = TypedBlobStore::new();
    src_store.put(
        &DiffRenderCardPayload {
            headline: "valid".to_owned(),
            changed_file_count: 1,
            added_line_count: 1,
        },
        &git_plugin,
        v1,
    )?;
    src_store.put(&DiffHunksPayload { files: Vec::new() }, &git_plugin, v1)?;
    let dup_bundle = src_store.export_bundle(&[
        card_meta.key,
        hunks_meta.key.clone(),
        hunks_meta.key.clone(),
    ])?;
    let mut import_store = TypedBlobStore::new();
    let import_err = import_store
        .import_bundle(&dup_bundle, Some(&git_plugin))
        .err()
        .ok_or("expected DuplicateArtifactKey from import_bundle")?;
    assert_eq!(import_err, StoreError::DuplicateArtifactKey(hunks_meta.key));
    assert!(
        import_store.list_meta().is_empty(),
        "import_bundle must reject duplicate keys atomically before inserting any entry"
    );
    Ok(())
}

fn verify_ratchet_hardening(v1: &PluginVersion, policy: &Policy<PrDomain>) -> TestResult {
    let mut ratchet_err_eng = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_gather_plugin(WrongSchemaTicketsGatherPlugin {
            id: PluginId::parse("triage.tickets")?,
            version: v1.clone(),
        })
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_brief_synthesizer(PrBriefSynthesizer);
    ratchet_err_eng
        .brief_hooks
        .add_post(AnchorAndVerdictRatchetHook);
    let ratchet_err = ratchet_err_eng
        .handle_trigger(sample_pr_trigger("run-16-ratchet-err", "sha16d")?, policy)
        .err()
        .ok_or("expected AnchorAndVerdictRatchetHook to propagate StoreError")?;
    assert!(matches!(
        &ratchet_err,
        StageError::Hook(HookError {
            hook_name,
            message,
        }) if hook_name=="triage.builtin/anchor-and-verdict-ratchet" && message.contains("schema mismatch")
    ));

    let mut non_blocking_policy = Policy::<PrDomain>::new(GateMode::Active);
    non_blocking_policy.ext.blocking_policy = PrBlockingPolicy::BlockRulesOnly;
    let mut stray_pass_eng = PluginRegistry::minimal(PrEventRouter)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(
            v1.clone(),
            Arc::new(AtomicUsize::new(0)),
        )?)
        .with_brief_synthesizer(StrayPassBriefSynthesizer);
    stray_pass_eng
        .brief_hooks
        .add_post(AnchorAndVerdictRatchetHook);
    let stray_rep = stray_pass_eng.handle_trigger(
        sample_pr_trigger("run-16-stray-pass", "sha16e")?,
        &non_blocking_policy,
    )?;
    let stray_brief = at(&stray_rep.reviews, 0)?
        .brief
        .as_ref()
        .ok_or("expected brief")?;
    assert!(!stray_brief.blocking);
    assert_eq!(stray_brief.outcome, PrOutcome::AuthorFix);
    Ok(())
}

fn verify_plugin_packs(v1: &PluginVersion, policy: &Policy<PrDomain>) -> TestResult {
    let cache = InMemoryGatherCache::new();
    let diff_runs = Arc::new(AtomicUsize::new(0));
    let ticket_runs = Arc::new(AtomicUsize::new(0));
    let static_runs = Arc::new(AtomicUsize::new(0));
    let agent_runs = Arc::new(AtomicUsize::new(0));

    let mut pack_eng = PluginRegistry::minimal(PrEventRouter);
    pack_eng.register_pack(PrStandardReviewPack {
        version: v1.clone(),
        cache: cache.clone(),
        diff_runs: Arc::clone(&diff_runs),
        ticket_runs: Arc::clone(&ticket_runs),
        static_runs: Arc::clone(&static_runs),
        agent_runs: Arc::clone(&agent_runs),
    })?;

    let mut pack_policy = Policy::<PrDomain>::new(GateMode::Active);
    pack_policy.ext.blocking_policy = PrBlockingPolicy::EscalateCritical;

    let report_1 =
        pack_eng.handle_trigger(sample_pr_trigger("run-16-pack-1", "sha16p")?, &pack_policy)?;
    assert_eq!(report_1.reviews.len(), 1);
    assert_eq!(diff_runs.load(Ordering::SeqCst), 1);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 1);
    assert_eq!(static_runs.load(Ordering::SeqCst), 1);
    assert_eq!(agent_runs.load(Ordering::SeqCst), 1);
    let review_1 = at(&report_1.reviews, 0)?;
    let pack_brief = review_1.brief.as_ref().ok_or("expected brief")?;
    assert!(pack_brief.blocking);
    assert_eq!(
        pack_brief.outcome,
        PrOutcome::RouteToPerson {
            owner: "@sec-oncall".to_owned(),
        }
    );
    let pack_gate = review_1
        .action_gate
        .as_ref()
        .ok_or("expected action gate")?;
    assert_ne!(pack_gate.emitted.len(), 0);

    let report_2 =
        pack_eng.handle_trigger(sample_pr_trigger("run-16-pack-2", "sha16p")?, &pack_policy)?;
    assert_eq!(diff_runs.load(Ordering::SeqCst), 1);
    assert_eq!(ticket_runs.load(Ordering::SeqCst), 1);
    assert!(
        at(&report_2.reviews, 0)?
            .gather
            .calls
            .iter()
            .all(|c| c.from_cache)
    );

    let noisy_rule = RuleId::parse("triage.static-lint/no-unwrap")?;
    let subj = SubjectKey::parse("github:acme/payments#42")?;
    let outcomes = (0..3usize)
        .map(|i| {
            Ok::<_, KeyError>(OutcomeEvent {
                run_id: RunId::parse(format!("run-16-imp-{i}"))?,
                subject: subj.clone(),
                rule_id: noisy_rule.clone(),
                fingerprint: Fingerprint::derive(&noisy_rule, "src/billing.rs", &i.to_string()),
                signal: OutcomeSignal::DismissedAsFalsePositive,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let imp_out = pack_eng.run_improve(&outcomes, policy)?;
    assert_eq!(imp_out.proposals.len(), 1);

    let builder_eng = PluginRegistry::minimal(PrEventRouter).with_pack(PrStandardReviewPack {
        version: PluginVersion::parse("1.0.0")?,
        cache,
        diff_runs: Arc::new(AtomicUsize::new(0)),
        ticket_runs: Arc::new(AtomicUsize::new(0)),
        static_runs: Arc::new(AtomicUsize::new(0)),
        agent_runs: Arc::new(AtomicUsize::new(0)),
    })?;
    builder_eng.validate_configuration()?;
    Ok(())
}

#[test]
fn test_16_hardening_short_circuit_dup_keys_ratchet_and_packs() -> TestResult {
    let v1 = PluginVersion::parse("1.0.0")?;
    let policy = Policy::<PrDomain>::new(GateMode::Active);
    verify_short_circuit_and_duplicate_key_hardening(&v1, &policy)?;
    verify_ratchet_hardening(&v1, &policy)?;
    verify_plugin_packs(&v1, &policy)?;
    Ok(())
}

fn interrupt_verification(path: &std::path::Path) -> rusqlite::Result<rusqlite::Connection> {
    // Damage the stored evidence at the analysis boundary. Even a valid
    // JSON payload with the wrong hash must never reach verification.
    let db = rusqlite::Connection::open(path)?;
    db.execute_batch(
        "CREATE TABLE backup AS SELECT * FROM blobs WHERE 0;
            CREATE TRIGGER interrupt AFTER INSERT ON events
            WHEN json_extract(NEW.json, '$.kind') = 'input.signal' BEGIN
              INSERT INTO backup SELECT * FROM blobs;
              UPDATE blobs SET bytes = CAST(zeroblob(16) || x'7B7D' AS BLOB);
            END;",
    )?;
    Ok(db)
}

#[tokio::test(flavor = "current_thread")]
async fn resume_and_fork_reuse_analysis_after_evidence_repair() -> TestResult {
    use corbits_core::LocalRuntime;
    use triage_proto::registry::ReviewRunReport;
    use triage_runtime::{Start, dispatch};
    type Output = Result<ReviewRunReport<PrDomain>, StageError>;
    let gathered = Arc::new(AtomicUsize::new(0));
    let analyzed = Arc::new(AtomicUsize::new(0));
    let version = PluginVersion::parse("1.0.0")?;
    let registry = PluginRegistry::new(PrEventRouter, PrBriefSynthesizer, PrActionPlanner)
        .with_gather_plugin(GitDiffGatherPlugin::new(
            version.clone(),
            Arc::clone(&gathered),
        )?)
        .with_analyzer(PureStaticAnalyzer::new(version, Arc::clone(&analyzed))?);
    let mut original = registry.clone();
    original
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(FailingVerifier));
    let policy = Policy::<PrDomain>::new(GateMode::Active);
    let mut trigger = sample_pr_trigger("branch", "sha1")?;
    if let PrTrigger::PullRequestSynchronized { files, .. } = &mut trigger {
        files.first_mut().ok_or("file")?.added_lines.push(DiffLine {
            line_number: 27,
            content: "evidence".repeat(16384),
        });
    }
    let dir = std::env::temp_dir().join(format!("triage-branch-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let open = || corbits_core_sqlite::open(&dir.join("review.db"), "branch");
    let revision = ContentHash::from_bytes(b"branch");
    let host = || -> Result<LocalRuntime, Box<dyn std::error::Error>> {
        Ok(LocalRuntime::builder()
            .name("branch")
            .stores(open()?)
            .build()?)
    };
    let id = {
        let runtime = host()?;
        let db = interrupt_verification(&dir.join("review.db"))?;
        let start = Start::Record {
            revision: revision.clone(),
            settings: "test".into(),
        };
        let error = dispatch(&runtime, &original, &trigger, &policy, start)
            .await
            .err()
            .ok_or("accepted corrupt evidence")?;
        assert!(
            error
                .to_string()
                .contains("Cannot read evidence for verify")
                && error.to_string().contains("corrupt"),
            "{error}"
        );
        runtime.shutdown().await;
        db.execute_batch("DROP TRIGGER interrupt; REPLACE INTO blobs SELECT * FROM backup;")?;
        let runtime = host()?;
        let resume = Start::Resume { revision };
        let resumed = dispatch(&runtime, &original, &trigger, &policy, resume).await?;
        let report = at(&resumed.reviews, 0)?;
        assert!(matches!(
            report.analyze.verification,
            VerificationStatus::FallbackPreservedRaw { raw_count: 2, .. }
        ));
        runtime.shutdown().await;
        report.run_id.to_string()
    };
    let mut revised = registry;
    revised
        .analyze_hooks
        .add_post(SkepticVerifierPostHook::new(SelectiveSkepticVerifier {
            dismiss_rule: RuleId::parse("triage.static-lint/no-unwrap")?,
        }));
    let job = triage_runtime::review(&format!("review/{id}"), &Arc::new(revised));
    let runtime = LocalRuntime::builder()
        .name("branch")
        .stores(open()?)
        .director(job)
        .build()?;
    let source = runtime.open(&id).await?;
    let events = source.events().await?;
    let through = events
        .iter()
        .find(|event| event.kind() == "input.signal")
        .ok_or("missing analysis boundary")?
        .seq
        .saturating_sub(1);
    let branch = source.fork(through).await?;
    let report = triage_runtime::finish::<PrDomain>(&branch).await?;
    assert_eq!(report.analyze.findings.len(), 1);
    assert!(report.brief.is_some());
    assert_eq!(source.output::<Output>().await??.analyze.findings.len(), 2);
    assert_eq!(gathered.load(Ordering::SeqCst), 1);
    assert_eq!(analyzed.load(Ordering::SeqCst), 1);
    runtime.shutdown().await;
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
