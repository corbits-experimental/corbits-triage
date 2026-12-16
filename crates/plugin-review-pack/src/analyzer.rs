//! Data-driven Stage 3 [`Analyzer`] executing a KV-cache-preserving shell agent loop.

use std::sync::Arc;

use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::{CodeAnchor, PrFindingExt, PrSeverity};
use triage_llm::agent::{AgentLoopConfig, decode_or_repair_json, run_shell_agent_loop};
use triage_llm::client::LlmClient;
use triage_llm::error::LlmError;
use triage_proto::artifact::{ArtifactReader, ContextScope};
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, Finding, RuledOut};
use triage_proto::hooks::StageError;
use triage_proto::isolation::Isolation;
use triage_proto::keys::{ArtifactKey, Fingerprint, KeyError, PluginId, PluginVersion, RuleId};
use triage_proto::stages::{Analyzer, RunMeta};

use crate::response::{StructuredFinding, decode_analyzer_response};
use crate::sections::{build_full_system_prompt, build_lean_system_prompt};
use crate::specs::{AnalyzerSpec, default_signal_kind_for_plugin, has_security_sensitive_paths};
use crate::{PLUGIN_VERSION, SYSTEM_BASE_PROMPT, apply_derived_max_turns};

const ANALYZER_OUTPUT_INSTRUCTIONS: &str = "\
Stop exploring once your evidence converges to confirm or rule out findings, and return your final JSON immediately.
Return one valid JSON object matching this exact schema:
{\"findings\":[{\"kind\":\"defect|intent_drift|product_risk|churn_bloat\",\"rule\":\"<short-kebab-rule>\",\"title\":\"<short title>\",\"summary\":\"<concise explanation>\",\"severity\":\"info|low|medium|high|critical\",\"confidence_bps\":8500,\"anchor\":{\"path\":\"<repo-relative-path>\",\"start_line\":1,\"end_line\":1},\"evidence\":\"<concrete code, diff, or spec quote>\",\"fixes\":[{\"description\":\"<what fix changes>\",\"replacement\":\"<code replacement>\"}]}],\"ruled_out\":[],\"notes\":[]}
Return an empty `findings` array when every checked path is sound.";
const ANALYZER_SCHEMA_HINT: &str = "{\"findings\":[...],\"ruled_out\":[...],\"notes\":[...]} (use empty arrays when there are no confirmed findings)";
const FALLBACK_RULE_NAME: &str = "finding";
const FALLBACK_USER_PROMPT: &str =
    "Inspect the pull request diff and return a structured JSON review response.";

/// Reusable data-driven Stage 3 [`Analyzer`] backed by [`run_shell_agent_loop`].
#[derive(Debug, Clone)]
pub struct ShellAgentAnalyzer {
    plugin_id: PluginId,
    version: PluginVersion,
    spec: AnalyzerSpec,
    system_base: String,
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    config: AgentLoopConfig,
}

impl ShellAgentAnalyzer {
    /// Constructs a validated [`ShellAgentAnalyzer`] from `spec`, `client`, `isolation`, and `config`.
    ///
    /// # Errors
    /// Returns [`KeyError`] if `spec.plugin_id` or [`PLUGIN_VERSION`] fails key validation.
    pub fn new(
        spec: AnalyzerSpec,
        client: Arc<dyn LlmClient>,
        isolation: Arc<dyn Isolation>,
        mut config: AgentLoopConfig,
    ) -> Result<Self, KeyError> {
        let effective = effective_max_turns(config.max_turns, spec.max_turns);
        apply_derived_max_turns(&mut config, effective);
        Ok(Self {
            plugin_id: PluginId::parse(spec.plugin_id)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            spec,
            system_base: SYSTEM_BASE_PROMPT.to_owned(),
            client,
            isolation,
            config,
        })
    }

    #[must_use]
    pub fn with_system_base(mut self, system_base: impl Into<String>) -> Self {
        self.system_base = system_base.into();
        self
    }

    #[must_use]
    pub fn with_version(mut self, version: PluginVersion) -> Self {
        self.version = version;
        self
    }

    #[must_use]
    pub fn spec(&self) -> &AnalyzerSpec {
        &self.spec
    }
    fn build_system_prompt(
        &self,
        diff: &DiffArtifact,
        artifacts: ArtifactReader<'_>,
    ) -> Result<String, StageError> {
        if self.spec.scope == ContextScope::Full {
            return build_full_system_prompt(&self.system_base, diff, artifacts);
        }
        build_lean_system_prompt(&self.system_base, diff, artifacts)
    }
}

impl Analyzer<CodePrDomain> for ShellAgentAnalyzer {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Agentic
    }
    fn context_scope(&self) -> ContextScope {
        self.spec.scope
    }
    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError> {
        Ok(self.spec.requires.clone())
    }

    fn analyze(
        &self,
        meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let diff = artifacts.get_required::<DiffArtifact>()?;
        if self.spec.only_when_security_paths && !has_security_sensitive_paths(&diff.payload) {
            return Ok(AnalyzerOutput {
                plugin_id: self.id(),
                plugin_version: self.version(),
                execution_mode: ExecutionMode::Agentic,
                findings: Vec::new(),
                ruled_out: Vec::new(),
                notes: vec![format!(
                    "{}: skipped (no security-sensitive paths changed)",
                    self.spec.name
                )],
                skipped: true,
            });
        }
        let system_prompt = self.build_system_prompt(&diff.payload, artifacts)?;

        let base_prompt = if self.spec.instructions.trim().is_empty() {
            FALLBACK_USER_PROMPT
        } else {
            self.spec.instructions
        };
        let round = meta.review.review_round;
        let user_prompt = if round > 1 {
            format!(
                "{base_prompt}\n\n{ANALYZER_OUTPUT_INSTRUCTIONS}\n\nFollow-up review round {round}: verify fixes for prior findings and report only concrete regressions introduced in this revision. Do not report speculative edge cases on newly added defensive code."
            )
        } else {
            format!("{base_prompt}\n\n{ANALYZER_OUTPUT_INSTRUCTIONS}")
        };
        let agent_result = run_shell_agent_loop(
            self.client.as_ref(),
            self.isolation.as_ref(),
            &system_prompt,
            &user_prompt,
            &self.config,
        )
        .map_err(|err| map_analyzer_llm_error(&self.plugin_id, "loop failed", &err))?;

        let (decoded, _) = decode_or_repair_json(
            self.client.as_ref(),
            &agent_result.messages,
            &agent_result.content,
            &self.config,
            ANALYZER_SCHEMA_HINT,
            |raw| decode_analyzer_response(raw).map_err(|e| e.to_string()),
        )
        .map_err(|err| map_analyzer_llm_error(&self.plugin_id, "returned invalid JSON", &err))?;

        let findings = decoded
            .findings
            .into_iter()
            .map(|item| map_finding(&self.plugin_id, item, self.spec.max_severity))
            .collect::<Result<Vec<_>, _>>()?;
        let ruled_out = decoded
            .ruled_out
            .into_iter()
            .map(|item| {
                Ok::<_, KeyError>(RuledOut {
                    rule_id: normalize_rule_id(&self.plugin_id, &item.rule)?,
                    anchor: item.anchor,
                    reason: item.reason,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut notes = vec![format!(
            "{}: {} turn(s), {} shell command(s), {} finding(s)",
            self.spec.name,
            agent_result.turns,
            agent_result.commands.len(),
            findings.len()
        )];
        notes.extend(decoded.notes);
        Ok(AnalyzerOutput {
            plugin_id: self.id(),
            plugin_version: self.version(),
            execution_mode: ExecutionMode::Agentic,
            findings,
            ruled_out,
            notes,
            skipped: false,
        })
    }
}

const fn is_fatal_llm_error(err: &LlmError) -> bool {
    matches!(
        err,
        LlmError::InvalidEndpoint { .. }
            | LlmError::InvalidRequest { .. }
            | LlmError::SandboxViolation { .. }
            | LlmError::SandboxUnavailable { .. }
            | LlmError::ApprovalRequired { .. }
            | LlmError::Io { .. }
            | LlmError::ApiError {
                status_code: Some(401 | 403),
                ..
            }
    )
}

fn map_analyzer_llm_error(plugin_id: &PluginId, context: &str, err: &LlmError) -> StageError {
    let msg = format!("analyzer '{plugin_id}' {context}: {err}");
    if is_fatal_llm_error(err) {
        StageError::fatal("analyze", msg)
    } else {
        StageError::execution("analyze", msg)
    }
}

fn effective_max_turns(config_limit: Option<usize>, spec_limit: Option<usize>) -> Option<usize> {
    match (config_limit, spec_limit) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn map_finding(
    plugin_id: &PluginId,
    item: StructuredFinding,
    max_severity: Option<PrSeverity>,
) -> Result<Finding<CodePrDomain>, KeyError> {
    let rule_id = normalize_rule_id(plugin_id, &item.rule)?;
    let severity = max_severity.map_or(item.severity, |cap| item.severity.min(cap));
    let (scope, location) = match &item.anchor {
        Some(CodeAnchor {
            path,
            start_line,
            end_line,
        }) => (
            path.as_str(),
            format!("{start_line}..={end_line}:{}", item.title),
        ),
        None => ("<unanchored>", item.title.clone()),
    };
    let kind = item
        .kind
        .unwrap_or_else(|| default_signal_kind_for_plugin(plugin_id.as_str()));
    Ok(Finding {
        fingerprint: Fingerprint::derive(&rule_id, scope, &location),
        rule_id,
        title: item.title,
        summary: item.summary,
        anchor: item.anchor,
        confidence_bps: item.confidence_bps,
        ext: PrFindingExt {
            kind,
            severity,
            evidence: item.evidence,
            fixes: item.fixes,
        },
    })
}

/// Normalizes an LLM-emitted rule name into a valid `<plugin_id>/<rule>` [`RuleId`].
pub(crate) fn normalize_rule_id(plugin_id: &PluginId, raw_rule: &str) -> Result<RuleId, KeyError> {
    let prefix = format!("{}/", plugin_id.as_str());
    let candidate = raw_rule
        .trim()
        .strip_prefix(&prefix)
        .unwrap_or_else(|| raw_rule.trim().rsplit('/').next().unwrap_or(""));
    let (mut sanitized, mut prev_sep) = (String::with_capacity(candidate.len()), false);
    for ch in candidate.chars().map(|c| c.to_ascii_lowercase()) {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            sanitized.push(ch);
            prev_sep = false;
        } else if !sanitized.is_empty() && !prev_sep {
            sanitized.push(if ch == '_' { '_' } else { '-' });
            prev_sep = true;
        }
    }
    let trimmed = sanitized.trim_matches(['-', '_', '.']);
    RuleId::from_parts(
        plugin_id,
        if trimmed.is_empty() {
            FALLBACK_RULE_NAME
        } else {
            trimmed
        },
    )
}
