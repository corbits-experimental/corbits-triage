//! Declarative analyzer specifications, security path matching, and the review lenses.
//! The words of each lens are a file in `prompts/lenses/`.

use std::collections::BTreeSet;
use std::path::Path;

use triage_git::artifacts::{ChangedFilesArtifact, DiffArtifact};
use triage_git::domain::PrSignalKind;
use triage_llm::client::ReasoningEffort;
use triage_proto::artifact::{ArtifactSpec as _, ContextScope};
use triage_proto::keys::{ArtifactKey, KeyError};

const PLUGIN_ID_PREFIX: &str = "triage.review.";

pub const PLUGIN_ID_ARCHITECTURE: &str = "triage.review.architecture";
pub const PLUGIN_ID_ATTACKER: &str = "triage.review.attacker";
pub const PLUGIN_ID_BRUTAL: &str = "triage.review.brutal";
pub const PLUGIN_ID_BUGS: &str = "triage.review.bugs";
pub const PLUGIN_ID_BUSYWORK: &str = "triage.review.busywork";
pub const PLUGIN_ID_CONTRACTS: &str = "triage.review.contracts";
pub const PLUGIN_ID_DESIGN: &str = "triage.review.design";
pub const PLUGIN_ID_VISUAL: &str = "triage.review.visual";
pub const PLUGIN_ID_DIFFERENTIAL: &str = "triage.review.differential";
pub const PLUGIN_ID_ENGINEER: &str = "triage.review.engineer";
pub const PLUGIN_ID_INTENT: &str = "triage.review.intent";
pub const PLUGIN_ID_LOGIC: &str = "triage.review.logic";
pub const PLUGIN_ID_PRESSURE: &str = "triage.review.pressure";
pub const PLUGIN_ID_PRODUCT: &str = "triage.review.product";
pub const PLUGIN_ID_QA: &str = "triage.review.qa";
pub const PLUGIN_ID_REGRESSION: &str = "triage.review.regression";
pub const PLUGIN_ID_RESEARCH: &str = "triage.review.research";
pub const PLUGIN_ID_SECURITY: &str = "triage.review.security";
pub const PLUGIN_ID_SIMPLICITY: &str = "triage.review.simplicity";
pub const PLUGIN_ID_STAKEHOLDERS: &str = "triage.review.stakeholders";

const SECURITY_PATH_SEGMENTS: &str = "acl auth authn authz cookie cookies cors credential \
    credentials crypt crypto csp csrf env iam jwt migration migrations oauth oauth2 oidc perm \
    permission permissions perms pii privacy rbac redact redaction sandbox sandboxing sanitize \
    sanitizer secret secrets security session sessions sql ssl tls token tokens webhook webhooks";

/// Declarative specification parameterizing a [`crate::ShellAgentAnalyzer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzerSpec {
    pub plugin_id: &'static str,
    pub name: &'static str,
    pub scope: ContextScope,
    pub instructions: &'static str,
    pub requires: Vec<ArtifactKey>,
    pub only_when_security_paths: bool,
    /// The lens gets a diff that does not fit whole in one prompt in parts, one conversation for
    /// each part. Without it the lens has one conversation, and its prompt holds the smallest
    /// files of such a diff whole and the others cut or by name only.
    pub in_parts: bool,
}

impl AnalyzerSpec {
    /// A lens with the full context that runs on each change, in one conversation.
    #[must_use]
    pub const fn new(
        plugin_id: &'static str,
        name: &'static str,
        instructions: &'static str,
        requires: Vec<ArtifactKey>,
    ) -> Self {
        Self {
            plugin_id,
            name,
            scope: ContextScope::Full,
            instructions,
            requires,
            only_when_security_paths: false,
            in_parts: false,
        }
    }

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
        PLUGIN_ID_INTENT | PLUGIN_ID_STAKEHOLDERS | PLUGIN_ID_BRUTAL => PrSignalKind::IntentDrift,
        PLUGIN_ID_ARCHITECTURE
        | PLUGIN_ID_QA
        | PLUGIN_ID_PRODUCT
        | PLUGIN_ID_ENGINEER
        | PLUGIN_ID_DESIGN
        | PLUGIN_ID_VISUAL
        | PLUGIN_ID_DIFFERENTIAL
        | PLUGIN_ID_REGRESSION => PrSignalKind::ProductRisk,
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

/// Makes the lens `name` from words that a person wrote in a file.
///
/// The first heading of the text is the lens title. A name that a built-in lens has is that lens
/// with other words, so a prompt can be tried without a build.
///
/// # Errors
/// Returns a message if the name is not lower-case letters and digits, the text is empty, or an
/// artifact key cannot be built.
pub fn lens_from_text(name: &str, text: &str) -> Result<AnalyzerSpec, String> {
    let named = name
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    if name.is_empty() || !named {
        return Err(format!(
            "lens file name '{name}' must be lower-case letters and digits"
        ));
    }
    let text = text.trim();
    let title = title_of(text);
    if title.is_empty() {
        return Err(format!("lens file '{name}' is empty"));
    }
    let key = |key: Result<ArtifactKey, KeyError>| key.map_err(|err| err.to_string());
    // A lens lives as long as the process, like the built-in ones.
    let forever = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
    Ok(AnalyzerSpec::new(
        forever(format!("{PLUGIN_ID_PREFIX}{name}")),
        forever(title.to_owned()),
        forever(text.to_owned()),
        vec![key(DiffArtifact::key())?, key(ChangedFilesArtifact::key())?],
    ))
}

/// The title of a lens: the first heading of its words.
fn title_of(words: &str) -> &str {
    let heading = words.lines().next().unwrap_or_default();
    heading.trim_start_matches('#').trim()
}

/// Returns review lenses that run only when requested by name, never by default.
///
/// # Errors
/// Returns an error if an artifact key cannot be built.
pub fn optional_analyzer_specs() -> Result<Vec<AnalyzerSpec>, KeyError> {
    let requires = vec![DiffArtifact::key()?, ChangedFilesArtifact::key()?];
    let lens = |id, words| AnalyzerSpec::new(id, title_of(words), words, requires.clone());
    Ok(vec![
        lens(PLUGIN_ID_STAKEHOLDERS, prompt!("lenses/stakeholders.md")),
        lens(PLUGIN_ID_QA, prompt!("lenses/qa.md")),
        lens(PLUGIN_ID_PRODUCT, prompt!("lenses/product.md")),
        lens(PLUGIN_ID_ENGINEER, prompt!("lenses/engineer.md")),
        lens(PLUGIN_ID_DIFFERENTIAL, prompt!("lenses/differential.md")),
        lens(PLUGIN_ID_PRESSURE, prompt!("lenses/pressure.md")),
        lens(PLUGIN_ID_RESEARCH, prompt!("lenses/research.md")),
        lens(PLUGIN_ID_BRUTAL, prompt!("lenses/brutal.md")),
        lens(PLUGIN_ID_DESIGN, prompt!("lenses/design.md")),
        lens(PLUGIN_ID_VISUAL, prompt!("lenses/visual.md")),
        lens(PLUGIN_ID_ATTACKER, prompt!("lenses/attacker.md")),
        lens(PLUGIN_ID_REGRESSION, prompt!("lenses/regression.md")),
        lens(PLUGIN_ID_BUGS, prompt!("lenses/bugs.md")),
    ])
}

/// Returns the 7 default review analyzer specifications.
///
/// # Errors
/// Returns [`KeyError`] if any static artifact key fails validation.
pub fn default_analyzer_specs() -> Result<Vec<AnalyzerSpec>, KeyError> {
    let (diff, files) = (DiffArtifact::key()?, ChangedFilesArtifact::key()?);
    Ok(vec![
        AnalyzerSpec::new(
            PLUGIN_ID_INTENT,
            "Intent, Necessity & Scope",
            prompt!("lenses/intent.md"),
            vec![diff.clone(), files.clone()],
        ),
        AnalyzerSpec::new(
            PLUGIN_ID_ARCHITECTURE,
            "Architecture, Patterns & Ownership",
            prompt!("lenses/architecture.md"),
            vec![diff.clone(), files.clone()],
        ),
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_LOGIC,
            name: "Line-by-Line Logic & Edge Cases",
            scope: ContextScope::LeanOnly,
            instructions: prompt!("lenses/logic.md"),
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            in_parts: false,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_CONTRACTS,
            name: "Cross-File Contracts, State & Concurrency",
            scope: ContextScope::LeanOnly,
            instructions: prompt!("lenses/contracts.md"),
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            in_parts: false,
        },
        AnalyzerSpec {
            plugin_id: PLUGIN_ID_SECURITY,
            name: "Systems & Security Audit",
            scope: ContextScope::LeanOnly,
            instructions: prompt!("lenses/security.md"),
            requires: vec![diff.clone(), files.clone()],
            only_when_security_paths: false,
            in_parts: false,
        },
        AnalyzerSpec::new(
            PLUGIN_ID_SIMPLICITY,
            "Simplicity & Deletion Discipline",
            prompt!("lenses/simplicity.md"),
            vec![diff.clone(), files.clone()],
        ),
        AnalyzerSpec::new(
            PLUGIN_ID_BUSYWORK,
            "Busywork & Maintenance Drag",
            prompt!("lenses/busywork.md"),
            vec![diff, files],
        ),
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

/// Marks the lenses that get a large diff in parts (see [`AnalyzerSpec::in_parts`]). A name is
/// a lens name as in [`filter_analyzer_specs`], and `all` names every lens.
///
/// # Errors
/// Returns an error if a name is not one of `specs`.
pub fn lenses_in_parts(specs: &mut [AnalyzerSpec], names: &[String]) -> Result<(), String> {
    for name in names {
        if name.trim().eq_ignore_ascii_case("all") {
            for spec in specs.iter_mut() {
                spec.in_parts = true;
            }
            continue;
        }
        let id = resolve_lens_plugin_id(specs, name)?;
        for spec in specs.iter_mut().filter(|spec| spec.plugin_id == id) {
            spec.in_parts = true;
        }
    }
    Ok(())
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
