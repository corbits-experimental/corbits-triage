//! Data-driven Stage 3 [`Analyzer`] executing a KV-cache-preserving shell agent loop.

use std::sync::Arc;

use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::{CodeAnchor, PrFindingExt};
use triage_llm::agent::{
    AgentLoopConfig, AgentRunResult, decode_or_repair_json, run_shell_agent_loop,
};
use triage_llm::client::LlmClient;
use triage_llm::error::LlmError;
use triage_proto::artifact::{ArtifactReader, ContextScope};
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, Finding, RuledOut};
use triage_proto::hooks::StageError;
use triage_proto::isolation::Isolation;
use triage_proto::keys::{ArtifactKey, Fingerprint, KeyError, PluginId, PluginVersion, RuleId};
use triage_proto::stages::{Analyzer, RunMeta};

use crate::response::{StructuredAnalyzerResponse, StructuredFinding, decode_analyzer_response};
use crate::seat::{self, Seat};
use crate::sections::{self, build_full_system_prompt, build_lean_system_prompt};
use crate::specs::{AnalyzerSpec, default_signal_kind_for_plugin, has_security_sensitive_paths};
use crate::{PLUGIN_VERSION, at_the_same_time, system_base_prompt};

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
        config: AgentLoopConfig,
    ) -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(spec.plugin_id)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            spec,
            system_base: system_base_prompt().to_owned(),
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
    pub const fn spec(&self) -> &AnalyzerSpec {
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

impl ShellAgentAnalyzer {
    /// Has the conversation of this lens, and gives its findings and its work in words.
    fn converse(
        &self,
        meta: &RunMeta<CodePrDomain>,
        diff: &DiffArtifact,
        artifacts: ArtifactReader<'_>,
    ) -> Result<(StructuredAnalyzerResponse, String), StageError> {
        let base_prompt = if self.spec.instructions.trim().is_empty() {
            FALLBACK_USER_PROMPT
        } else {
            self.spec.instructions
        };
        let round = meta.review.review_round;
        let follow_up = if round > 1 {
            format!(
                "\n\nFollow-up review round {round}: verify fixes for prior findings and report only concrete regressions introduced in this revision. Do not report speculative edge cases on newly added defensive code."
            )
        } else {
            String::new()
        };
        // A diff that does not fit whole in one prompt comes in parts, one conversation each.
        let parts = sections::parts_of(diff, self.spec.in_parts);
        let mut talks = Vec::with_capacity(parts.len());
        for (part, number) in parts.iter().zip(1_usize..) {
            let seat = seat::open(&self.plugin_id, number);
            let output = seat
                .as_ref()
                .map_or_else(|| prompt!("analyzer-output.md").to_owned(), Seat::words);
            let mut user_prompt = format!("{base_prompt}\n\n{output}{follow_up}");
            if parts.len() > 1 {
                user_prompt.push_str("\n\n");
                user_prompt.push_str(&sections::part_words(number, parts.len(), part));
            }
            talks.push((
                self.build_system_prompt(part, artifacts)?,
                user_prompt,
                seat,
            ));
        }
        let runs = at_the_same_time(&talks, |(system_prompt, user_prompt, seat)| {
            let run = run_shell_agent_loop(
                self.client.as_ref(),
                self.isolation.as_ref(),
                system_prompt,
                user_prompt,
                &self.config,
            );
            self.decode(seat.as_ref(), run)
        });
        let mut all = StructuredAnalyzerResponse::default();
        let mut works = Vec::with_capacity(parts.len());
        for (run, part) in runs.into_iter().zip(&parts) {
            // The files of a part that failed had no review, so the lens has failed.
            let (decoded, work) = run
                .unwrap_or_else(|| {
                    Err(StageError::execution("analyze", "the conversation stopped"))
                })
                .map_err(|why| {
                    if parts.len() > 1 {
                        not_reviewed(part, why)
                    } else {
                        why
                    }
                })?;
            all.findings.extend(decoded.findings);
            all.ruled_out.extend(decoded.ruled_out);
            all.notes.extend(decoded.notes);
            works.push(work);
        }
        Ok((all, works.join("; ")))
    }

    /// The findings of one conversation, and its work in words.
    fn decode(
        &self,
        seat: Option<&Seat>,
        run: Result<AgentRunResult, LlmError>,
    ) -> Result<(StructuredAnalyzerResponse, String), StageError> {
        let run = match run {
            Ok(run) => run,
            Err(err) => {
                // A lens that said it was done has covered the change, also when its agent then
                // ended badly. One that stopped before that has failed; its seat keeps what it filed.
                return seat
                    .filter(|seat| seat.is_done())
                    .map(|seat| (seat.read(""), format!("ended badly after its work ({err})")))
                    .ok_or_else(|| map_analyzer_llm_error(&self.plugin_id, "loop failed", &err));
            }
        };
        let work = format!(
            "{} turn(s), {} shell command(s)",
            run.turns,
            run.commands.len()
        );
        if let Some(seat) = seat {
            let filed = seat.read(&run.content);
            if filed.findings.is_empty() && !seat.is_done() {
                return Err(StageError::execution(
                    "analyze",
                    format!(
                        "lens '{}' ended with nothing filed and without `triage done`, so it did not use its seat",
                        self.spec.name
                    ),
                ));
            }
            return Ok((filed, work));
        }
        let (decoded, _) = decode_or_repair_json(
            self.client.as_ref(),
            &run.messages,
            &run.content,
            &self.config,
            ANALYZER_SCHEMA_HINT,
            |raw| decode_analyzer_response(raw).map_err(|e| e.to_string()),
        )
        .map_err(|err| map_analyzer_llm_error(&self.plugin_id, "returned invalid JSON", &err))?;
        Ok((decoded, work))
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
        let (decoded, work) = match seat::earlier(&self.plugin_id)? {
            Some(filed) => {
                // No conversation builds the prompt, and the gathered context reaches its files
                // (`--context-dir`, `--seat-dir`) when the prompt is built.
                self.build_system_prompt(&diff.payload, artifacts)?;
                (filed, "read from an earlier review".to_owned())
            }
            None => self.converse(meta, &diff.payload, artifacts)?,
        };

        let findings = decoded
            .findings
            .into_iter()
            .map(|item| map_finding(&self.plugin_id, item))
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
            "{}: {work}, {} finding(s)",
            self.spec.name,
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

/// The error of a part that failed, with the folders whose files had no review.
fn not_reviewed(part: &DiffArtifact, why: StageError) -> StageError {
    let words = |message| {
        format!(
            "the changed files in {} had no review: {message}",
            sections::folders_of(part)
        )
    };
    match why {
        StageError::Fatal { stage, message } => StageError::fatal(stage, words(message)),
        StageError::Execution { stage, message } => StageError::execution(stage, words(message)),
        other => other,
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

fn map_finding(
    plugin_id: &PluginId,
    item: StructuredFinding,
) -> Result<Finding<CodePrDomain>, KeyError> {
    let rule_id = normalize_rule_id(plugin_id, &item.rule)?;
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
            severity: item.severity,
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
