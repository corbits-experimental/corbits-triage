//! Declarative analyzer specifications, security path matching, and the 7 default review lenses.

use std::path::Path;

use triage_git::artifacts::{ChangedFilesArtifact, DiffArtifact};
use triage_git::domain::{PrSeverity, PrSignalKind};
use triage_llm::client::ReasoningEffort;
use triage_proto::artifact::{ArtifactSpec, ContextScope};
use triage_proto::keys::{ArtifactKey, KeyError};

pub const PLUGIN_ID_ARCHITECTURE: &str = "triage.review.architecture";
pub const PLUGIN_ID_BUSYWORK: &str = "triage.review.busywork";
pub const PLUGIN_ID_CONTRACTS: &str = "triage.review.contracts";
pub const PLUGIN_ID_INTENT: &str = "triage.review.intent";
pub const PLUGIN_ID_LOGIC: &str = "triage.review.logic";
pub const PLUGIN_ID_SECURITY: &str = "triage.review.security";
pub const PLUGIN_ID_SIMPLICITY: &str = "triage.review.simplicity";

const SECURITY_PATH_SEGMENTS: &str = "acl auth authn authz cookie cookies cors credential \
    credentials crypt crypto csp csrf env iam jwt migration migrations oauth oauth2 oidc perm \
    permission permissions perms pii privacy rbac redact redaction sandbox sandboxing sanitize \
    sanitizer secret secrets security session sessions sql ssl tls token tokens webhook webhooks";

const INTENT_INSTRUCTIONS: &str = "\
### Intent, Necessity & Scope
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Emit `kind: \"intent_drift\"` when the implementation diverges from stated requirements, explicit constraints, or negative and invariance claims in the pull request or linked specs (for example, claiming an existing deployment, API, or behavior is unchanged while forcing environment or config overrides such as single-user flags that alter shared state or defaults).
2. Emit `kind: \"intent_drift\"` for undeclared behavioral changes or unfulfilled spec goals, and emit `kind: \"product_risk\"` when the diff introduces user-facing, UX, or operational behavior regressions.
3. Inspect full changed files, callers, configs, and `git log` history in the workspace when needed to confirm concrete intent drift or product risk. Place minor scope or documentation remarks in `notes`.
4. Record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const ARCHITECTURE_INSTRUCTIONS: &str = "\
### Architecture, Patterns & Ownership Boundaries
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Inspect full changed modules, migrations, schemas, and sibling implementations in the workspace to verify layer boundaries, data migrations, and single sources of truth for state or policy.
2. Emit `kind: \"product_risk\"` for breaking migrations, deleted or mutated tables without safe replay or backfill, boundary violations, coupling or ownership drift, broken public exports, or resource teardown bugs.
3. Emit `kind: \"intent_drift\"` when code changes leave documented invariants, schemas, or module contracts stale.
4. Record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const LOGIC_INSTRUCTIONS: &str = "\
### Line-by-Line Logic & Edge-Case Audit
Review changed production code line by line for concrete correctness defects:
1. Read full changed functions and callers in the workspace to verify null, empty, zero, and boundary handling on realistic inputs from callers or external data.
2. Verify loop bounds, arithmetic, operators, variable references, branch conditions, and reachability.
3. Verify error propagation, partial failure recovery, and resource cleanup paths, using concise read-only runtime checks via `shell` when helpful to confirm behavior. Verify strict runtime schema or validator decoders (for example, rejecting extra fields) against actual producer payloads, and check env or config overrides injected into child processes against shared state and defaults.
4. Emit `kind: \"defect\"` for concrete correctness bugs (or `kind: \"product_risk\"` when altered defaults or overrides silently shift user-facing behavior), and record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const CONTRACTS_INSTRUCTIONS: &str = "\
### Cross-File Contracts, State & Concurrency
Review changed code for concrete cross-file contract, state-transition, and concurrency defects:
1. Inspect callers, callees, sibling modules, and tests in the workspace to verify signatures, types, serialization formats, and shared invariants across modules. Verify strict runtime schema or validator decoders (for example, rejecting extra fields) against actual producer payloads, and check env or config overrides injected into child processes against shared state and defaults.
2. Verify state-machine transitions, call-ordering assumptions, idempotency, caching, and retry behavior.
3. Verify shared mutable state, lock ordering, transaction atomicity, and concurrent execution safety.
4. Emit `kind: \"defect\"` for concrete cross-file contract or concurrency defects (or `kind: \"product_risk\"` when wire or data contract shifts break existing deployments or callers), and record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const SECURITY_INSTRUCTIONS: &str = "\
### Systems & Security Audit
Review changed code and surrounding handlers, controllers, views, and callers in the workspace for concrete exploitable security vulnerabilities and auth/default shifts:
1. Verify effective authentication, authorization, auth-mode reachability before versus after the diff, tenant isolation, session management, OAuth/JWT, CORS, and permission checks along the full request path.
2. Verify protections against SQL, command, template, and header injection, XSS, CSRF, SSRF, path traversal, and unsafe deserialization.
3. Verify secret handling, cryptography, constant-time secret comparisons, sandbox boundaries, repo-wide lint or architecture boundary exemptions, and CI or deployment workflow safety.
4. Emit `kind: \"defect\"` for concrete security vulnerabilities and `kind: \"product_risk\"` when authentication, authorization, or security defaults silently shift for users or deployments. Record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const SIMPLICITY_INSTRUCTIONS: &str = "\
### Simplicity & Deletion Discipline
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Inspect sibling modules and existing helpers to identify duplicate mechanisms or parallel wrappers reimplementing existing repository primitives or upstream library APIs.
2. Flag speculative single-caller abstractions, unnecessary indirection layers, and compatibility shims that add complexity without a real second caller or contract requirement.
3. Flag dead exports, dead code, obsolete helpers, or superseded paths left behind instead of being deleted when a replacement path is introduced.
4. Emit `kind: \"churn_bloat\"` for concrete duplication or deletion burdens backed by exact code evidence, and record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const BUSYWORK_INSTRUCTIONS: &str = "\
### Busywork & Maintenance Drag
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Flag unrequested helper scripts, speculative configuration knobs, test-only production hooks, or feature flags that no requirement or caller asks for.
2. Flag defensive boilerplate around impossible states already prevented by types, schemas, or upstream invariants.
3. Flag ceremonial documentation, internal memos, redundant comments restating obvious code, and non-load-bearing test scaffolding that does not protect real behavior.
4. Emit `kind: \"churn_bloat\"` for concrete agent busywork or maintenance drag backed by exact code evidence, and record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

/// Declarative specification parameterizing a [`crate::ShellAgentAnalyzer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzerSpec {
    pub plugin_id: &'static str,
    pub name: &'static str,
    pub scope: ContextScope,
    pub instructions: &'static str,
    pub requires: Vec<ArtifactKey>,
    pub only_when_security_paths: bool,
    pub max_turns: Option<usize>,
    pub max_severity: Option<PrSeverity>,
}

impl AnalyzerSpec {
    /// Returns the adaptive `(primary, routine)` [`ReasoningEffort`] pair for this lens.
    #[must_use]
    pub fn adaptive_reasoning_effort(&self) -> (ReasoningEffort, Option<ReasoningEffort>) {
        if self.only_when_security_paths || self.plugin_id == PLUGIN_ID_SECURITY {
            (ReasoningEffort::High, Some(ReasoningEffort::Medium))
        } else {
            (ReasoningEffort::Medium, None)
        }
    }
}

/// Returns the default [`PrSignalKind`] used when a lens omits `"kind"` in its JSON output.
#[must_use]
pub fn default_signal_kind_for_plugin(plugin_id: &str) -> PrSignalKind {
    match plugin_id {
        PLUGIN_ID_INTENT => PrSignalKind::IntentDrift,
        PLUGIN_ID_ARCHITECTURE => PrSignalKind::ProductRisk,
        PLUGIN_ID_SIMPLICITY | PLUGIN_ID_BUSYWORK => PrSignalKind::ChurnBloat,
        _ => PrSignalKind::Defect,
    }
}

/// Reports whether a single repository-relative `path` touches a security-sensitive surface.
#[must_use]
pub fn is_security_sensitive_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.starts_with(".github/workflows/")
        || lower.contains("/.github/workflows/")
        || Path::new(path).extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("sql")
                || ext.eq_ignore_ascii_case("tf")
                || ext.eq_ignore_ascii_case("tfvars")
        })
        || lower
            .split(['/', '\\', '.', '_', '-'])
            .any(|seg| SECURITY_PATH_SEGMENTS.split(' ').any(|s| s == seg))
}

/// Reports whether any file in `diff` touches a security-sensitive path.
#[must_use]
pub fn has_security_sensitive_paths(diff: &DiffArtifact) -> bool {
    diff.diff.files.iter().any(|f| {
        f.new_path
            .as_deref()
            .is_some_and(is_security_sensitive_path)
            || f.old_path
                .as_deref()
                .is_some_and(is_security_sensitive_path)
    })
}

/// Returns the 7 default review analyzer specifications.
///
/// # Errors
/// Returns [`KeyError`] if any static artifact key fails validation.
pub fn default_analyzer_specs() -> Result<Vec<AnalyzerSpec>, KeyError> {
    let (diff, files) = (DiffArtifact::key()?, ChangedFilesArtifact::key()?);
    Ok(vec![
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_INTENT,
            name: "Intent, Necessity & Scope",
            scope: ContextScope::Full,
            instructions: INTENT_INSTRUCTIONS,
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: None,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_ARCHITECTURE,
            name: "Architecture, Patterns & Ownership",
            scope: ContextScope::Full,
            instructions: ARCHITECTURE_INSTRUCTIONS,
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: None,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_LOGIC,
            name: "Line-by-Line Logic & Edge Cases",
            scope: ContextScope::Full,
            instructions: LOGIC_INSTRUCTIONS,
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: None,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_CONTRACTS,
            name: "Cross-File Contracts, State & Concurrency",
            scope: ContextScope::Full,
            instructions: CONTRACTS_INSTRUCTIONS,
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: None,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_SECURITY,
            name: "Systems & Security Audit",
            scope: ContextScope::LeanOnly,
            instructions: SECURITY_INSTRUCTIONS,
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: None,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_SIMPLICITY,
            name: "Simplicity & Deletion Discipline",
            scope: ContextScope::Full,
            instructions: SIMPLICITY_INSTRUCTIONS,
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: Some(PrSeverity::Low),
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_BUSYWORK,
            name: "Busywork & Maintenance Drag",
            scope: ContextScope::Full,
            instructions: BUSYWORK_INSTRUCTIONS,
            requires: vec![diff, files],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: Some(PrSeverity::Low),
        },
    ])
}
