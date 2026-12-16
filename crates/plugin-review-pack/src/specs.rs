//! Declarative analyzer specifications, security path matching, and the 7 default review lenses.

use std::collections::BTreeSet;
use std::path::Path;

use triage_git::artifacts::{ChangedFilesArtifact, DiffArtifact};
use triage_git::domain::{PrSeverity, PrSignalKind};
use triage_llm::client::ReasoningEffort;
use triage_proto::artifact::{ArtifactSpec, ContextScope};
use triage_proto::keys::{ArtifactKey, KeyError};

const PLUGIN_ID_PREFIX: &str = "triage.review.";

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
2. When a launcher or sidecar injects mode or auth environment overrides while inheriting a shared data directory, trace startup hooks on a stopped existing install (not only a running lock holder) to verify whether existing user data or auth routes are mutated against invariance claims.
3. Emit `kind: \"intent_drift\"` for undeclared behavioral changes or unfulfilled spec goals, and emit `kind: \"product_risk\"` when the diff introduces user-facing, UX, or operational behavior regressions. Inspect full changed files, callers, configs, and `git log` history in the workspace when needed to confirm concrete intent drift or product risk. Place minor scope or documentation remarks in `notes`.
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
Review changed production code line by line strictly for concrete correctness defects (`kind: \"defect\"`):
1. Read full changed functions and callers in the workspace to verify null, empty, zero, and boundary handling on realistic inputs from callers or external data.
2. Verify loop bounds, arithmetic, operators, variable references, branch conditions, and reachability.
3. Never treat changed `decode*`, `parse*`, or `validate*` helpers as black boxes: open the actual schema definition (checking strict or reject-unknown-key rules) and compare it against real producer and caller payload shapes.
4. Verify error propagation, partial failure recovery, and resource cleanup paths, using concise read-only runtime checks via `shell` when helpful to confirm behavior.
5. Emit strictly `kind: \"defect\"` for concrete correctness bugs (leave dead code and bloat to `simplicity`/`busywork`, and leave migrations to `architecture`). Record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const CONTRACTS_INSTRUCTIONS: &str = "\
### Cross-File Contracts, State & Concurrency
Review changed code strictly for concrete cross-file contract, state-transition, and concurrency defects (`kind: \"defect\"`):
1. Inspect callers, callees, sibling modules, and tests in the workspace to verify signatures, types, serialization formats, and shared invariants across modules. Never treat changed `decode*`, `parse*`, or `validate*` helpers as black boxes: open the actual schema definition (checking strict or reject-unknown-key rules) and compare it against real producer and caller payload shapes.
2. Check coupled cross-process timeouts and wait budgets (for example, a waiter timeout shorter than the owner's startup budget) and duplicated, unshared cross-process wire or stdout contracts.
3. Verify state-machine transitions, call-ordering assumptions, idempotency, caching, retry behavior, shared mutable state, lock ordering, transaction atomicity, and concurrent execution safety.
4. Emit strictly `kind: \"defect\"` for concrete cross-file contract or concurrency defects (leave dead code and bloat to `simplicity`/`busywork`, and leave migrations to `architecture`). Record up to 3 checked and dismissed concerns in `ruled_out` with exact file locations and reasons.";

const SECURITY_INSTRUCTIONS: &str = "\
### Systems & Security Audit
Review changed code and surrounding handlers, controllers, views, and callers in the workspace for concrete exploitable security vulnerabilities and auth/default shifts:
1. Verify effective authentication, authorization, auth-mode reachability before versus after the diff, tenant isolation, session management, OAuth/JWT, CORS, and permission checks along the full request path. When a launcher or sidecar injects mode or auth environment overrides while inheriting a shared data directory, trace startup hooks on a stopped existing install (not only a running lock holder) to check whether existing user data or auth routes are mutated against invariance claims.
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

fn lens_short_name(plugin_id: &str) -> &str {
    plugin_id
        .strip_prefix(PLUGIN_ID_PREFIX)
        .unwrap_or(plugin_id)
}

fn resolve_lens_plugin_id(specs: &[AnalyzerSpec], raw: &str) -> Result<&'static str, String> {
    let token = raw.trim();
    if let Some(spec) = specs.iter().find(|spec| {
        token.eq_ignore_ascii_case(spec.plugin_id)
            || token.eq_ignore_ascii_case(lens_short_name(spec.plugin_id))
    }) {
        return Ok(spec.plugin_id);
    }
    let valid = specs
        .iter()
        .map(|spec| lens_short_name(spec.plugin_id))
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "unknown review lens '{token}'; valid lenses: {valid}"
    ))
}

/// Filters analyzer specifications by optional allowlist (`include`) and denylist (`exclude`).
///
/// Each lens token matches either its short name (`intent`, `architecture`, `logic`, `contracts`,
/// `security`, `simplicity`, `busywork`) or its full `plugin_id` (`triage.review.logic`),
/// case-insensitively.
///
/// # Errors
/// Returns an error if any requested lens name is unknown or if filtering leaves zero lenses.
pub fn filter_analyzer_specs(
    specs: Vec<AnalyzerSpec>,
    include: Option<&[String]>,
    exclude: &[String],
) -> Result<Vec<AnalyzerSpec>, String> {
    let include_ids = match include {
        Some(tokens) => {
            let mut ids = BTreeSet::new();
            for token in tokens {
                ids.insert(resolve_lens_plugin_id(&specs, token)?);
            }
            Some(ids)
        }
        None => None,
    };
    let mut exclude_ids = BTreeSet::new();
    for token in exclude {
        exclude_ids.insert(resolve_lens_plugin_id(&specs, token)?);
    }

    let filtered: Vec<AnalyzerSpec> = specs
        .into_iter()
        .filter(|spec| {
            include_ids
                .as_ref()
                .is_none_or(|allowed| allowed.contains(spec.plugin_id))
                && !exclude_ids.contains(spec.plugin_id)
        })
        .collect();
    if filtered.is_empty() {
        return Err("at least one review lens must remain enabled".to_owned());
    }
    Ok(filtered)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn filter_analyzer_specs_supports_short_names_full_ids_and_exclusions()
    -> Result<(), Box<dyn std::error::Error>> {
        let included = filter_analyzer_specs(
            default_analyzer_specs()?,
            Some(&to_strings(&["logic", "contracts", "security"])),
            &[],
        )?;
        let included_ids: Vec<&str> = included.iter().map(|spec| spec.plugin_id).collect();
        assert_eq!(
            included_ids,
            vec![PLUGIN_ID_LOGIC, PLUGIN_ID_CONTRACTS, PLUGIN_ID_SECURITY]
        );

        let full_and_mixed_case = filter_analyzer_specs(
            default_analyzer_specs()?,
            Some(&to_strings(&["SECURITY", "Triage.Review.Logic"])),
            &[],
        )?;
        let mixed_ids: Vec<&str> = full_and_mixed_case
            .iter()
            .map(|spec| spec.plugin_id)
            .collect();
        assert_eq!(mixed_ids, vec![PLUGIN_ID_LOGIC, PLUGIN_ID_SECURITY]);

        let excluded = filter_analyzer_specs(
            default_analyzer_specs()?,
            None,
            &to_strings(&["simplicity", "busywork"]),
        )?;
        let excluded_ids: Vec<&str> = excluded.iter().map(|spec| spec.plugin_id).collect();
        assert_eq!(
            excluded_ids,
            vec![
                PLUGIN_ID_INTENT,
                PLUGIN_ID_ARCHITECTURE,
                PLUGIN_ID_LOGIC,
                PLUGIN_ID_CONTRACTS,
                PLUGIN_ID_SECURITY,
            ]
        );
        Ok(())
    }

    #[test]
    fn filter_analyzer_specs_rejects_unknown_lens_and_empty_selection()
    -> Result<(), Box<dyn std::error::Error>> {
        let unknown = filter_analyzer_specs(
            default_analyzer_specs()?,
            Some(&to_strings(&["logic", "nonexistent"])),
            &[],
        );
        assert!(matches!(
            unknown,
            Err(msg) if msg.contains("nonexistent") && msg.contains("intent") && msg.contains("busywork")
        ));

        let unknown_exclude =
            filter_analyzer_specs(default_analyzer_specs()?, None, &to_strings(&["bogus"]));
        assert!(matches!(
            unknown_exclude,
            Err(msg) if msg.contains("bogus") && msg.contains("logic")
        ));

        let empty_include = filter_analyzer_specs(default_analyzer_specs()?, Some(&[]), &[]);
        assert_eq!(
            empty_include,
            Err("at least one review lens must remain enabled".to_owned())
        );

        let cancelled_out = filter_analyzer_specs(
            default_analyzer_specs()?,
            Some(&to_strings(&["logic"])),
            &to_strings(&["triage.review.logic"]),
        );
        assert_eq!(
            cancelled_out,
            Err("at least one review lens must remain enabled".to_owned())
        );
        Ok(())
    }
}
