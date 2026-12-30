//! Data-driven Stage 3 [`Analyzer`] executing a KV-cache-preserving shell agent loop.

use std::collections::BTreeMap;
use std::sync::Arc;

use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::{CodeAnchor, Evidence, PrFindingExt};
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
struct Filings {
    host: Option<std::sync::Weak<triage_llm::agent::ReviewHost>>,
    output: AnalyzerOutput<CodePrDomain>,
}

const FLAGS: [&str; 8] = [
    "--path",
    "--line",
    "--kind",
    "--severity",
    "--confidence",
    "--rule",
    "--title",
    "--impact",
];

enum Observation {
    Value(Evidence),
    File(String, agent_cli::Upload),
}

fn fields<'a>(
    mut args: &'a [&str],
) -> Result<(BTreeMap<&'a str, &'a str>, Vec<Observation>), String> {
    let mut values = BTreeMap::new();
    let mut evidence = Vec::new();
    while let [flag, rest @ ..] = args {
        match *flag {
            "--evidence" if rest.get(1).is_none_or(|v| v.starts_with("--")) => {
                let [text, tail @ ..] = rest else {
                    return Err("Quote the observation after --evidence.".into());
                };
                if text.starts_with("--") {
                    return Err("Include a value after --evidence.".into());
                }
                evidence.push(Observation::Value(Evidence {
                    kind: "text".into(),
                    data: (*text).into(),
                }));
                args = tail;
            }
            "--evidence" | "--evidence-json" | "--evidence-file" => {
                let [kind, value, tail @ ..] = rest else {
                    return Err(format!("Use {flag} KIND 'VALUE'."));
                };
                if kind.starts_with("--") || value.starts_with("--") {
                    return Err(format!("Supply the kind and value after {flag}."));
                }
                if *flag != "--evidence" && *kind == "text" {
                    return Err("Choose a label other than text for JSON or files.".into());
                }
                let kind = (*kind).to_owned();
                if *flag == "--evidence-file" {
                    evidence.push(Observation::File(kind, agent_cli::Upload::parse(value)?));
                } else {
                    let data = if *flag == "--evidence-json" {
                        serde_json::from_str(value).map_err(|e| {
                            format!(
                                "Invalid JSON ({e}). Quote the JSON or use --evidence for text."
                            )
                        })?
                    } else {
                        (*value).into()
                    };
                    evidence.push(Observation::Value(Evidence { kind, data }));
                }
                args = tail;
            }
            flag if FLAGS.contains(&flag) => {
                let [value, tail @ ..] = rest else {
                    return Err(format!("Supply a value after {flag}."));
                };
                if value.starts_with("--") {
                    return Err(format!("Supply a value after {flag}."));
                }
                if values.insert(flag, *value).is_some() {
                    return Err(format!("Supply {flag} only once."));
                }
                args = tail;
            }
            _ => {
                return Err(format!(
                    "Unexpected argument {flag}. Use named flags and quote values. Run triage finding --help."
                ));
            }
        }
    }
    if evidence.is_empty() {
        return Err("Include --evidence 'OBSERVATION' or attach JSON or a file.".into());
    }
    Ok((values, evidence))
}

impl agent_cli::Commands for Filings {
    fn help(&self) -> &'static str {
        "finding [--path PATH --line LINE] --kind KIND --severity SEVERITY [--confidence PERCENT] [--rule RULE] --title 'TITLE' --impact 'IMPACT' --evidence 'OBSERVATION'
finding --append F1 EVIDENCE_FLAGS
Repeat --evidence KIND 'TEXT', --evidence-json KIND 'JSON' or --evidence-file KIND PATH. Only the first observation, if labeled text, is published.
ruled-out RULE [PATH LINE] 'REASON'
note 'TEXT'"
    }

    fn receipt(&self, args: &[&str]) -> Option<String> {
        match args {
            ["finding", "--append", id, ..] => Some((*id).to_owned()),
            ["finding", ..] => Some(format!("F{}", self.output.findings.len())),
            _ => None,
        }
    }

    fn identifiable(&self, args: &[&str]) -> bool {
        match args {
            ["finding", "--append", id, ..] => self.index(id).is_ok(),
            ["finding", ..] => matches!(self.key(args), [Some(_), Some(_), _, Some(_)]),
            _ => false,
        }
    }

    fn retry_target(&self, args: &[&str]) -> Option<String> {
        match args {
            ["finding", "--append", id, ..] if self.index(id).is_ok() => {
                Some(format!("finding --append {id}"))
            }
            ["finding", "--append", ..] => Some("finding --append".into()),
            ["finding", ..] => Some("finding".into()),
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
        if let ["finding", "--append", rest @ ..] = original {
            return matches!(args, ["finding", "--append", id, ..] if
                rest.first().is_none_or(|old| self.index(old).is_err() || old == id));
        }
        // A duplicate filing can be corrected by adding evidence to that exact finding.
        if let ["finding", "--append", id, ..] = args {
            let Ok(index) = self.index(id) else {
                return false;
            };
            let Some(saved) = self.output.findings.get(index) else {
                return false;
            };
            let [path, line, rule, title] = self.key(original);
            let anchor = match (path, line) {
                (Some(path), Some(line)) => parse_anchor(&path, &line).ok(),
                (None, None) if !original.contains(&"--path") && !original.contains(&"--line") => {
                    Some(None)
                }
                _ => None,
            };
            return anchor.as_ref() == Some(&saved.anchor)
                && title.as_ref() == Some(&saved.title)
                && rule.as_deref() == Some(saved.rule_id.as_str());
        }
        match original.first() {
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
        if args.iter().any(|arg| arg.trim().is_empty()) {
            return Err("Supply every field.".into());
        }
        match args {
            ["finding", "--append", id, flags @ ..] => self.append(id, flags)?,
            ["finding", "--append"] => {
                return Err("Use triage finding --append F1 --evidence 'OBSERVATION'.".into());
            }
            ["finding", flags @ ..] => self.file(flags)?,
            ["ruled-out", rule, at @ .., reason] => {
                let anchor = match at {
                    [] => None,
                    [path, line] => parse_anchor(path, line)?,
                    _ => return Err(self.help().into()),
                };
                self.output.ruled_out.push(RuledOut {
                    rule_id: normalize_rule_id(&self.output.plugin_id, rule)
                        .map_err(|err| err.to_string())?,
                    anchor,
                    reason: (*reason).into(),
                });
            }
            ["note", text] => self.output.notes.push((*text).into()),
            _ => return Err(self.help().into()),
        }
        Ok(())
    }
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
    fn file(&mut self, flags: &[&str]) -> Result<(), String> {
        use triage_git::domain::{PrSeverity, PrSignalKind};
        let (fields, evidence) = fields(flags)?;
        let field = |name: &str| {
            fields
                .get(name)
                .copied()
                .ok_or_else(|| format!("Include {name} and its value."))
        };
        let anchor = match (fields.get("--path"), fields.get("--line")) {
            (None, None) => None,
            (Some(path), Some(line)) => parse_anchor(path, line)?,
            _ => return Err("Supply --path and --line together or omit both.".into()),
        };
        let title = field("--title")?;
        let summary = field("--impact")?;
        let rule = fields.get("--rule").copied().unwrap_or(FALLBACK_RULE_NAME);
        let kind = match field("--kind")? {
            "defect" => PrSignalKind::Defect,
            "intent_drift" => PrSignalKind::IntentDrift,
            "product_risk" => PrSignalKind::ProductRisk,
            "churn_bloat" => PrSignalKind::ChurnBloat,
            _ => {
                return Err("Use defect, intent_drift, product_risk or churn_bloat.".into());
            }
        };
        let severity = match field("--severity")? {
            "info" => PrSeverity::Info,
            "low" => PrSeverity::Low,
            "medium" => PrSeverity::Medium,
            "high" => PrSeverity::High,
            "critical" => PrSeverity::Critical,
            _ => return Err("Use info, low, medium, high or critical.".into()),
        };
        let confidence_bps = fields
            .get("--confidence")
            .map(|confidence| {
                confidence
                    .parse::<u16>()
                    .ok()
                    .filter(|n| *n <= 100)
                    .map(|n| n.saturating_mul(100))
                    .ok_or("Use a whole confidence percentage from 0 to 100.")
            })
            .transpose()?;
        let rule_id =
            normalize_rule_id(&self.output.plugin_id, rule).map_err(|err| err.to_string())?;
        let fingerprint = match &anchor {
            Some(at) => Fingerprint::derive(
                &rule_id,
                &at.path,
                &format!("{}..={}:{title}", at.start_line, at.end_line),
            ),
            None => Fingerprint::derive(&rule_id, "<unanchored>", title),
        };
        if let Some(index) = self
            .output
            .findings
            .iter()
            .position(|item| item.fingerprint == fingerprint)
        {
            return Err(format!(
                "Already filed. Add evidence with triage finding --append F{}.",
                index.saturating_add(1)
            ));
        }
        self.output.findings.push(Finding {
            rule_id,
            fingerprint,
            title: title.into(),
            summary: summary.into(),
            confidence_bps,
            anchor,
            ext: PrFindingExt {
                kind,
                severity,
                evidence: self.save(evidence)?,
            },
        });
        Ok(())
    }

    fn index(&self, id: &str) -> Result<usize, String> {
        id.strip_prefix('F')
            .and_then(|n| n.parse::<usize>().ok())
            .and_then(|n| n.checked_sub(1))
            .filter(|i| *i < self.output.findings.len())
            .ok_or_else(|| "Use a finding ID returned by this agent, such as F1.".into())
    }

    fn append(&mut self, id: &str, flags: &[&str]) -> Result<(), String> {
        let index = self.index(id)?;
        let (metadata, observations) = fields(flags)?;
        if !metadata.is_empty() {
            return Err("Append only evidence. The original finding stays unchanged.".into());
        }
        let evidence = self.save(observations)?;
        let target = &mut self
            .output
            .findings
            .get_mut(index)
            .ok_or("Unknown finding.")?
            .ext
            .evidence;
        for item in evidence {
            if !target.contains(&item) {
                target.push(item);
            }
        }
        Ok(())
    }

    fn save(&self, items: Vec<Observation>) -> Result<Vec<Evidence>, String> {
        items
            .into_iter()
            .map(|item| match item {
                Observation::Value(value) => Ok(value),
                Observation::File(kind, file) => Ok(Evidence {
                    kind,
                    data: file.save(self.host.as_ref())?,
                }),
            })
            .collect()
    }

    // Match the same fields as the saved fingerprint. Absent or invalid
    // fields stay editable, e.g. line zero can be replaced by a real line.
    fn key(&self, args: &[&str]) -> [Option<String>; 4] {
        let field = |flag: &str| {
            args.windows(2).find_map(|pair| match pair {
                [name, value]
                    if *name == flag && !value.starts_with("--") && !value.trim().is_empty() =>
                {
                    Some(*value)
                }
                _ => None,
            })
        };
        let [path, line] = anchor_key(
            field("--path").unwrap_or_default(),
            field("--line").unwrap_or_default(),
        );
        [
            path,
            line,
            normalize_rule_id(
                &self.output.plugin_id,
                field("--rule").unwrap_or(FALLBACK_RULE_NAME),
            )
            .ok()
            .map(|r| r.to_string()),
            field("--title").map(str::to_owned),
        ]
    }
}

const ANALYZER_OUTPUT_INSTRUCTIONS: &str = "Review the numbered patch in the map. If absent, combine the map's git diff, relevant numbered source and caller search in the same shell command.
Use your assigned lens. For a self-contained change, your first shell command should submit confirmed findings or run triage done if none apply. Investigate further whenever you can name missing evidence that could change that decision. Do not rediscover the checkout or repeat supplied checks.
KIND is defect, intent_drift, product_risk or churn_bloat. SEVERITY is info, low, medium, high or critical. LINE is a number or START-END in the checked-out file. Include the faulty operation itself in the range, even when it is outside the diff. Omit --path and --line for no location.
File each issue once. Give concrete evidence. Skip patch generation.
triage finding --path src/unit.rs --line 12 --kind defect --severity high --title 'Wait uses seconds' --impact 'The job waits 1000 times too long' --evidence 'wait_ms is passed to from_secs' --done
Add any other evidence to the same command with --evidence KIND 'TEXT', --evidence-json KIND 'JSON' or --evidence-file KIND PATH. If new evidence arrives later use triage finding --append F1 --evidence 'OBSERVATION' with the saved ID.";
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
        let (Filings { mut output, .. }, stopped) = agent_cli::run(
            Arc::clone(&self.client),
            Arc::clone(&self.isolation),
            &system_prompt,
            &user_prompt,
            &AgentLoopConfig {
                gathered_from: Some(self.system_base.trim_end_matches('\n').len()),
                map_details: self.config.render_map_details(artifacts)?,
                ..self.config.clone()
            },
            Filings {
                host: self.config.host.clone(),
                output: AnalyzerOutput {
                    plugin_id: self.id(),
                    plugin_version: self.version(),
                    execution_mode: ExecutionMode::Agentic,
                    findings: Vec::new(),
                    ruled_out: Vec::new(),
                    notes: Vec::new(),
                    skipped: false,
                    incomplete: None,
                },
            },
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
