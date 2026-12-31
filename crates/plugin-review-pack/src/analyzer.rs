//! Data-driven Stage 3 [`Analyzer`] executing a KV-cache-preserving shell agent loop.

use std::sync::Arc;

use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::{CodeAnchor, CodeFix, PrFindingExt};
use triage_llm::client::LlmClient;
use triage_llm::error::LlmError;
use triage_llm::{AgentLoopConfig, agent_cli};
use triage_proto::artifact::{ArtifactReader, ContextScope};
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, Finding, RuledOut};
use triage_proto::hooks::StageError;
use triage_proto::isolation::Isolation;
use triage_proto::keys::{ArtifactKey, Fingerprint, KeyError, PluginId, PluginVersion, RuleId};
use triage_proto::stages::{Analyzer, RunMeta};

use crate::sections::{build_full_system_prompt, build_lean_system_prompt};
use crate::specs::{AnalyzerSpec, has_security_sensitive_paths};
use crate::{PLUGIN_VERSION, SYSTEM_BASE_PROMPT};

#[derive(Debug)]
struct Filings(AnalyzerOutput<CodePrDomain>);

// Command and required fields, excluding optional fix advice.
const FINDING_ARITY: usize = 10;

impl agent_cli::Commands for Filings {
    fn help(&self) -> &'static str {
        "finding PATH LINE KIND SEVERITY CONFIDENCE_PERCENT RULE 'TITLE' 'IMPACT' 'EVIDENCE' ['HOW TO FIX' [--replace 'REPLACEMENT CODE']]...
ruled-out RULE [PATH LINE] 'REASON'
note 'TEXT'"
    }

    fn retry_target(&self, args: &[&str]) -> Option<String> {
        match args {
            ["finding", ..] if args.len() < FINDING_ARITY => Some("finding".into()),
            ["finding", ..] => {
                let [path, line, rule, title] = self.key(args);
                Some(format!(
                    "finding {} {} KIND SEVERITY CONFIDENCE_PERCENT {} '{}'",
                    path.as_deref().unwrap_or("PATH"),
                    line.as_deref().unwrap_or("LINE"),
                    rule.as_deref().unwrap_or("RULE"),
                    title.as_deref().unwrap_or("TITLE")
                ))
            }
            ["ruled-out", rule, ..] if !rule.trim().is_empty() => Some(match ruled_out_at(args) {
                Some([path, line]) => format!("ruled-out {rule} {path} {line}"),
                None => format!("ruled-out {rule}"),
            }),
            [cmd @ ("ruled-out" | "note"), ..] => Some((*cmd).to_owned()),
            _ => None,
        }
    }
    fn corrects(&self, original: &[&str], args: &[&str]) -> bool {
        if original.first() != args.first() {
            return false;
        }
        match original.first() {
            // A missing positional field shifts everything after it. Accept
            // insertion of the missing fields without substituting a new issue.
            Some(&"finding") if original.len() < FINDING_ARITY => {
                let mut corrected = args.iter().take(FINDING_ARITY);
                original
                    .iter()
                    .filter(|arg| !arg.trim().is_empty())
                    .all(|field| corrected.any(|value| value == field))
            }
            Some(&"finding") => self
                .key(original)
                .into_iter()
                .zip(self.key(args))
                .all(|(old, new)| old.is_none() || old == new),
            Some(&"ruled-out") => {
                original
                    .get(1)
                    .is_none_or(|rule| rule.trim().is_empty() || args.get(1) == Some(rule))
                    && ruled_out_at(original).is_none_or(|at| ruled_out_at(args) == Some(at))
            }
            _ => true,
        }
    }
    fn submit(&mut self, args: &[&str]) -> Result<(), String> {
        use triage_git::domain::{PrSeverity, PrSignalKind};
        if args.iter().any(|arg| arg.trim().is_empty()) {
            return Err("Supply every field.".into());
        }
        match args {
            [
                "finding",
                path,
                line,
                kind,
                severity,
                confidence,
                rule,
                title,
                summary,
                evidence,
                fix @ ..,
            ] => {
                let anchor = parse_anchor(path, line)?;
                let kind = match *kind {
                    "defect" => PrSignalKind::Defect,
                    "intent_drift" => PrSignalKind::IntentDrift,
                    "product_risk" => PrSignalKind::ProductRisk,
                    "churn_bloat" => PrSignalKind::ChurnBloat,
                    _ => {
                        return Err("Use defect, intent_drift, product_risk or churn_bloat.".into());
                    }
                };
                let severity = match *severity {
                    "info" => PrSeverity::Info,
                    "low" => PrSeverity::Low,
                    "medium" => PrSeverity::Medium,
                    "high" => PrSeverity::High,
                    "critical" => PrSeverity::Critical,
                    _ => return Err("Use info, low, medium, high or critical.".into()),
                };
                let confidence_bps = confidence
                    .parse::<u16>()
                    .ok()
                    .filter(|n| *n <= 100)
                    .map(|n| n.saturating_mul(100))
                    .ok_or("Use a whole confidence percentage from 0 to 100.")?;
                let rule_id =
                    normalize_rule_id(&self.0.plugin_id, rule).map_err(|err| err.to_string())?;
                let fingerprint = match &anchor {
                    Some(at) => Fingerprint::derive(
                        &rule_id,
                        &at.path,
                        &format!("{}..={}:{title}", at.start_line, at.end_line),
                    ),
                    None => Fingerprint::derive(&rule_id, "<unanchored>", title),
                };
                let fixes = parse_fixes(fix)?;
                self.0.findings.push(Finding {
                    rule_id,
                    fingerprint,
                    title: (*title).into(),
                    summary: (*summary).into(),
                    confidence_bps,
                    anchor,
                    ext: PrFindingExt {
                        kind,
                        severity,
                        evidence: (*evidence).into(),
                        fixes,
                    },
                });
            }
            ["ruled-out", rule, at @ .., reason] => {
                let anchor = match at {
                    [] => None,
                    [path, line] => parse_anchor(path, line)?,
                    _ => return Err(self.help().into()),
                };
                self.0.ruled_out.push(RuledOut {
                    rule_id: normalize_rule_id(&self.0.plugin_id, rule)
                        .map_err(|err| err.to_string())?,
                    anchor,
                    reason: (*reason).into(),
                });
            }
            ["note", text] => self.0.notes.push((*text).into()),
            ["finding", ..] => {
                return Err(format!(
                    "Insert missing fields in order. Include the rule slug between confidence and title. Keep the evidence and fix in separate arguments.\n{}",
                    self.help()
                ));
            }
            _ => return Err(self.help().into()),
        }
        Ok(())
    }
}

fn parse_fixes(mut fields: &[&str]) -> Result<Vec<CodeFix>, &'static str> {
    let mut fixes = Vec::new();
    while let [description, rest @ ..] = fields {
        if *description == "--replace" {
            return Err(
                "Missing fix description. After RULE supply four separate arguments: 'TITLE' 'IMPACT' 'EVIDENCE' 'HOW TO FIX' before --replace 'CODE'. Each additional edit needs its own description.",
            );
        }
        let (replacement, remaining) = match rest {
            ["--replace", text, tail @ ..] => (*text, tail),
            _ => ("", rest),
        };
        fields = remaining;
        fixes.push(CodeFix {
            description: (*description).into(),
            replacement: replacement.into(),
        });
    }
    Ok(fixes)
}

fn repo_path(raw: &str) -> Option<&str> {
    let path = raw.trim().trim_start_matches("./");
    (!path.is_empty() && !path.starts_with('/') && path.split('/').all(|part| part != ".."))
        .then_some(path)
}

// LINE is one positive line or an inclusive START-END range.
fn line_range(raw: &str) -> Option<(u32, u32)> {
    let (start, end) = raw.split_once('-').unwrap_or((raw, raw));
    let (start, end): (u32, u32) = (start.parse().ok()?, end.parse().ok()?);
    (0 < start && start <= end).then_some((start, end))
}

// `- -` as PATH LINE files without an anchor.
fn parse_anchor(path: &str, line: &str) -> Result<Option<CodeAnchor>, &'static str> {
    if (path, line) == ("-", "-") {
        return Ok(None);
    }
    let path = repo_path(path).ok_or("Use a repository-relative path.")?;
    let (start_line, end_line) =
        line_range(line).ok_or("Use a positive line number or START-END range.")?;
    Ok(Some(CodeAnchor {
        path: path.into(),
        start_line,
        end_line,
    }))
}

// Canonical PATH and LINE for retry matching. An invalid field is None.
fn anchor_key(path: &str, line: &str) -> [Option<String>; 2] {
    [
        repo_path(path).map(str::to_owned),
        match line_range(line) {
            Some((start, end)) if start == end => Some(start.to_string()),
            Some((start, end)) => Some(format!("{start}-{end}")),
            None => ((path, line) == ("-", "-")).then(|| line.to_owned()),
        },
    ]
}

// A valid anchor identifies a rejected ruled-out. Otherwise the words may
// belong to an unquoted reason, so they stay editable.
fn ruled_out_at(args: &[&str]) -> Option<[String; 2]> {
    let [_, _, path, line, _] = args else {
        return None;
    };
    let [Some(path), Some(line)] = anchor_key(path, line) else {
        return None;
    };
    Some([path, line])
}

impl Filings {
    // Match the same fields as the saved fingerprint. Absent or invalid
    // fields stay editable, e.g. line zero can be replaced by a real line.
    fn key(&self, args: &[&str]) -> [Option<String>; 4] {
        let field = |i: usize| args.get(i).copied().filter(|s| !s.trim().is_empty());
        let [path, line] = anchor_key(field(1).unwrap_or_default(), field(2).unwrap_or_default());
        [
            path,
            line,
            field(6)
                .and_then(|s| normalize_rule_id(&self.0.plugin_id, s).ok())
                .map(|r| r.to_string()),
            field(7).map(str::to_owned),
        ]
    }
}

const ANALYZER_OUTPUT_INSTRUCTIONS: &str = "Review the numbered patch in the map. If absent, combine the map's git diff, relevant numbered source and caller search in the same shell command.
Use your assigned lens. For a self-contained change, your first shell command should submit confirmed findings or run triage done if none apply. Investigate further whenever you can name missing evidence that could change that decision. Do not rediscover the checkout or repeat supplied checks.
KIND is defect, intent_drift, product_risk or churn_bloat. SEVERITY is info, low, medium, high or critical. After the confidence number include a short RULE slug and four quoted arguments: 'TITLE' 'IMPACT' 'EVIDENCE' 'HOW TO FIX'. Evidence explains what proves the problem. Put the suggested action in HOW TO FIX, even for a prose-only fix.
LINE is a number or START-END in the checked-out file. Use - - for no location. When the fix fits one contiguous span, include --replace with the exact indented lines to insert. This overwrites the entire span.
If replacing line 12 alone, use 12. Leave enclosing declarations outside the edit.
If rewriting a block on lines 12 through 18, use 12-18 even when the new block has a different length. Using 12 would leave lines 13 through 18 running again. Check the result with the untouched lines above and below. If unsure, describe the fix without --replace.
Example for changing only line 12 inside a function:
triage finding src/unit.rs 12 defect high 95 wrong-unit 'Wait uses seconds' 'The job waits 1000 times too long' 'wait_ms is passed to from_secs' 'Use milliseconds' --replace '    sleep(Duration::from_millis(wait_ms));' && triage done";
const FALLBACK_RULE_NAME: &str = "finding";
const FALLBACK_USER_PROMPT: &str =
    "Inspect the pull request diff and file confirmed findings with triage.";

/// Reusable data-driven Stage 3 [`Analyzer`] backed by [`agent_cli::run`].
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
                incomplete: None,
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
        let (Filings(mut output), stopped) = agent_cli::run(
            Arc::clone(&self.client),
            Arc::clone(&self.isolation),
            &system_prompt,
            &user_prompt,
            &self.config,
            Filings(AnalyzerOutput {
                plugin_id: self.id(),
                plugin_version: self.version(),
                execution_mode: ExecutionMode::Agentic,
                findings: Vec::new(),
                ruled_out: Vec::new(),
                notes: Vec::new(),
                skipped: false,
                incomplete: None,
            }),
        )
        .map_err(|err| map_analyzer_llm_error(&self.plugin_id, "CLI failed", &err))?;
        if let Some(error) = stopped {
            if output.findings.is_empty() {
                return Err(map_analyzer_llm_error(
                    &self.plugin_id,
                    "did not complete",
                    &error,
                ));
            }
            output.incomplete = Some(format!(
                "Review interrupted after {} filing(s). Recheck this analyzer. {error}",
                output.findings.len()
            ));
        }

        Ok(output)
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
