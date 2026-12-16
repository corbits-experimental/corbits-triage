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
1. Verify that the implementation satisfies every stated requirement, explicit constraint, and invariance claim in the pull request and linked specs.
2. Inspect full changed files, callers, and `git log` history in the workspace when needed to confirm concrete functional defects where code fails to meet stated requirements (`defect`), intent or spec drift (`intent_drift`), or user-facing behavioral regressions (`product_risk`).
3. Place minor scope observations, cosmetic notes, or documentation remarks in `notes`, and reserve `findings` for concrete behavioral, requirement, or intent issues.";

const ARCHITECTURE_INSTRUCTIONS: &str = "\
### Architecture, Patterns & Ownership Boundaries
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Inspect full changed modules, migrations, schemas, and sibling implementations in the workspace to verify layer boundaries, repository conventions, data migrations, and single sources of truth for state or policy.
2. Report concrete defects or risks (`defect` or `product_risk`) such as logic placed in the wrong layer, duplicated control paths, breaking migrations, broken public exports, leaky abstractions, or resource teardown bugs.
3. Report code changes that leave documented invariants, schemas, or module contracts stale (`intent_drift`).";

const LOGIC_INSTRUCTIONS: &str = "\
### Line-by-Line Logic & Edge-Case Audit
Review changed production code line by line for concrete correctness defects (`kind: \"defect\"`):
1. Read full changed functions and callers in the workspace to verify null, empty, zero, and boundary handling on realistic inputs, including falsy-zero guards (truthiness checks where `0` or `0.0` is a valid value).
2. Verify loop bounds, arithmetic, operators, variable references, branch conditions, parsing or validation coercions, asymmetric case normalization or duplicate handling on allowlist, blacklist, or token lookups, and reachability.
3. Verify error propagation, partial failure recovery, and resource cleanup paths, using concise read-only runtime checks via `shell` when helpful to confirm behavior.
4. Focus strictly on concrete correctness defects in `findings`.";

const CONTRACTS_INSTRUCTIONS: &str = "\
### Cross-File Contracts, State & Concurrency
Review changed code for concrete cross-file contract, state-transition, and concurrency defects (`kind: \"defect\"`):
1. Inspect callers, callees, sibling modules, and tests in the workspace to verify signatures, types, serialization formats, and shared invariants across modules.
2. Verify state-machine transitions, call-ordering assumptions, idempotency, caching, and retry behavior.
3. Verify shared mutable state, lock ordering, transaction atomicity, and concurrent execution safety.";

const SECURITY_INSTRUCTIONS: &str = "\
### Systems & Security Audit
Review changed code and surrounding handlers, controllers, views, and callers in the workspace for concrete exploitable security vulnerabilities (`kind: \"defect\"`):
1. Verify authentication, authorization, tenant isolation, session management, OAuth/JWT, CORS, and permission checks along the full request path.
2. Verify protections against SQL, command, template, and header injection, XSS (including unescaped template or HTML interpolation inside `<script>` tags), unsafe `postMessage` target origins, CSRF, SSRF, path traversal, and unsafe deserialization.
3. Verify secret handling, cryptography, constant-time secret comparisons, atomic consumption of single-use tokens or credentials (preventing read-modify-write TOCTOU races), sandbox boundaries, and CI or deployment workflow safety.";

const SIMPLICITY_INSTRUCTIONS: &str = "\
### Simplicity & Deletion Discipline
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Inspect sibling modules and existing helpers to identify duplicate mechanisms or parallel wrappers reimplementing existing repository primitives or upstream library APIs.
2. Flag speculative single-caller abstractions, unnecessary indirection layers, and compatibility shims that add complexity without a real second caller or contract requirement.
3. Flag dead exports, dead code, obsolete helpers, or superseded paths left behind instead of being deleted when a replacement path is introduced.
4. Emit `kind: \"churn_bloat\"` for concrete duplication or deletion burdens backed by exact code evidence.";

const BUSYWORK_INSTRUCTIONS: &str = "\
### Busywork & Maintenance Drag
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Flag unrequested helper scripts, speculative configuration knobs, test-only production hooks, or feature flags that no requirement or caller asks for.
2. Flag defensive boilerplate around impossible states already prevented by types, schemas, or upstream invariants.
3. Flag ceremonial documentation, internal memos, redundant comments restating obvious code, and non-load-bearing test scaffolding that does not protect real behavior.
4. Emit `kind: \"churn_bloat\"` for concrete agent busywork or maintenance drag backed by exact code evidence.";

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
            scope: ContextScope::LeanOnly,
            instructions: LOGIC_INSTRUCTIONS,
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: None,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_CONTRACTS,
            name: "Cross-File Contracts, State & Concurrency",
            scope: ContextScope::LeanOnly,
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
            max_severity: None,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_BUSYWORK,
            name: "Busywork & Maintenance Drag",
            scope: ContextScope::Full,
            instructions: BUSYWORK_INSTRUCTIONS,
            requires: vec![diff, files],
            only_when_security_paths: false,
            max_turns: None,
            max_severity: None,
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
