//! Structured JSON response schema and codec for [`triage_git::CodePrDomain`] analyzers.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use triage_git::domain::{CodeAnchor, CodeFix, PrSeverity, PrSignalKind};
use triage_llm::error::LlmError;

const DEFAULT_CONFIDENCE_BPS: u16 = 8_000;
const DEFAULT_RULED_OUT_RULE: &str = "ruled-out";
const MAX_CONFIDENCE_BPS: u16 = 10_000;

/// Strongly typed finding decoded from a structured LLM analyzer JSON response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredFinding {
    pub kind: Option<PrSignalKind>,
    pub rule: String,
    pub title: String,
    pub summary: String,
    pub severity: PrSeverity,
    pub confidence_bps: u16,
    pub anchor: Option<CodeAnchor>,
    pub evidence: String,
    pub fixes: Vec<CodeFix>,
}

/// Candidate issue explicitly dismissed by an LLM analyzer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StructuredRuledOut {
    pub rule: String,
    pub anchor: Option<CodeAnchor>,
    pub reason: String,
}

/// Top-level structured JSON payload returned by an L2 agentic code-review analyzer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StructuredAnalyzerResponse {
    pub findings: Vec<StructuredFinding>,
    pub ruled_out: Vec<StructuredRuledOut>,
    pub notes: Vec<String>,
}

#[derive(Serialize)]
struct OutFinding<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
    rule: &'a str,
    title: &'a str,
    summary: &'a str,
    severity: &'static str,
    confidence_bps: u16,
    anchor: Option<&'a CodeAnchor>,
    evidence: &'a str,
    fixes: &'a [CodeFix],
}

#[derive(Serialize)]
struct OutResponse<'a> {
    findings: Vec<OutFinding<'a>>,
    ruled_out: &'a [StructuredRuledOut],
    notes: &'a [String],
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
struct RawResponse {
    findings: Vec<RawFinding>,
    ruled_out: Option<Value>,
    notes: Option<OneOrMany>,
}

#[derive(Deserialize)]
struct RawFinding {
    kind: Option<String>,
    rule: String,
    title: String,
    summary: String,
    severity: String,
    confidence_bps: Option<Number>,
    anchor: Option<RawAnchor>,
    evidence: Option<String>,
    fixes: Option<Vec<RawFix>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawFix {
    Structured {
        description: Option<String>,
        replacement: Option<String>,
    },
    Plain(String),
}

#[derive(Deserialize)]
struct RawAnchor {
    path: String,
    start_line: Option<u32>,
    line: Option<u32>,
    end_line: Option<u32>,
}

/// Serializes a [`StructuredAnalyzerResponse`] into canonical compact JSON.
#[must_use]
pub fn encode_analyzer_response(response: &StructuredAnalyzerResponse) -> String {
    let view = OutResponse {
        findings: response
            .findings
            .iter()
            .map(|f| OutFinding {
                kind: f.kind.map(PrSignalKind::as_str),
                rule: &f.rule,
                title: &f.title,
                summary: &f.summary,
                severity: f.severity.as_str(),
                confidence_bps: f.confidence_bps,
                anchor: f.anchor.as_ref(),
                evidence: &f.evidence,
                fixes: &f.fixes,
            })
            .collect(),
        ruled_out: &response.ruled_out,
        notes: &response.notes,
    };
    serde_json::to_string(&view)
        .unwrap_or_else(|_| "{\"findings\":[],\"ruled_out\":[],\"notes\":[]}".to_owned())
}

/// Decodes a structured LLM analyzer JSON string into a [`StructuredAnalyzerResponse`].
///
/// # Errors
/// Returns [`LlmError::JsonParse`] if `raw` is not valid JSON or violates the analyzer schema.
pub fn decode_analyzer_response(raw: &str) -> Result<StructuredAnalyzerResponse, LlmError> {
    let wire: RawResponse =
        serde_json::from_str(raw).map_err(|e| LlmError::json_parse(0, e.to_string()))?;
    let findings = wire
        .findings
        .into_iter()
        .map(convert_finding)
        .collect::<Result<Vec<_>, _>>()?;
    let ruled_out = wire.ruled_out.map_or_else(Vec::new, convert_ruled_out);
    Ok(StructuredAnalyzerResponse {
        findings,
        ruled_out,
        notes: wire.notes.map_or_else(Vec::new, OneOrMany::into_vec),
    })
}

fn convert_ruled_out(value: Value) -> Vec<StructuredRuledOut> {
    match value {
        Value::Array(items) => items
            .into_iter()
            .filter_map(convert_ruled_out_item)
            .collect(),
        other => convert_ruled_out_item(other).into_iter().collect(),
    }
}

fn convert_ruled_out_item(value: Value) -> Option<StructuredRuledOut> {
    match value {
        Value::String(reason) => {
            let trimmed = reason.trim();
            (!trimmed.is_empty()).then(|| StructuredRuledOut {
                rule: DEFAULT_RULED_OUT_RULE.to_owned(),
                anchor: None,
                reason: trimmed.to_owned(),
            })
        }
        Value::Object(mut map) => {
            let explicit_rule = take_non_empty_str(&mut map, "rule");
            let anchor = map
                .remove("anchor")
                .and_then(|v| serde_json::from_value::<RawAnchor>(v).ok())
                .and_then(|raw| convert_anchor(&raw).ok());
            let reason = take_non_empty_str(&mut map, "reason")
                .or_else(|| take_non_empty_str(&mut map, "summary"))
                .or_else(|| take_non_empty_str(&mut map, "title"))
                .unwrap_or_default();
            if explicit_rule.is_none() && anchor.is_none() && reason.is_empty() {
                return None;
            }
            Some(StructuredRuledOut {
                rule: explicit_rule.unwrap_or_else(|| DEFAULT_RULED_OUT_RULE.to_owned()),
                anchor,
                reason,
            })
        }
        _ => None,
    }
}

fn take_non_empty_str(map: &mut Map<String, Value>, key: &str) -> Option<String> {
    let Value::String(raw) = map.remove(key)? else {
        return None;
    };
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn parse_signal_kind(raw: Option<&str>) -> Option<PrSignalKind> {
    let raw = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let normalized = raw.to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "defect" | "bug" | "security" | "correctness" => Some(PrSignalKind::Defect),
        "intent_drift" | "drift" | "intent" => Some(PrSignalKind::IntentDrift),
        "product_risk" | "risk" | "ux" | "migration" => Some(PrSignalKind::ProductRisk),
        "churn_bloat" | "churn" | "bloat" | "busywork" | "simplicity" => {
            Some(PrSignalKind::ChurnBloat)
        }
        _ => None,
    }
}

/// The severity that a model named, or `None` for a word that is no severity.
pub(crate) fn severity_named(word: &str) -> Option<PrSeverity> {
    match word.trim().to_ascii_lowercase().as_str() {
        "info" => Some(PrSeverity::Info),
        "low" => Some(PrSeverity::Low),
        "medium" | "warn" | "warning" => Some(PrSeverity::Medium),
        "high" | "error" => Some(PrSeverity::High),
        "critical" => Some(PrSeverity::Critical),
        _ => None,
    }
}

fn convert_finding(raw: RawFinding) -> Result<StructuredFinding, LlmError> {
    let kind = parse_signal_kind(raw.kind.as_deref());
    let Some(severity) = severity_named(&raw.severity) else {
        return Err(LlmError::json_parse(
            0,
            format!(
                "invalid severity '{}'; expected info, low, medium, high, or critical",
                raw.severity
            ),
        ));
    };
    let confidence_bps = match raw.confidence_bps {
        Some(num) => parse_confidence_bps(&num)?,
        None => DEFAULT_CONFIDENCE_BPS,
    };
    let anchor = raw.anchor.as_ref().map(convert_anchor).transpose()?;
    let fixes = raw
        .fixes
        .unwrap_or_default()
        .into_iter()
        .filter_map(|f| {
            let (d, r) = match f {
                RawFix::Structured {
                    description,
                    replacement,
                } => (
                    description.unwrap_or_default(),
                    replacement.unwrap_or_default(),
                ),
                RawFix::Plain(description) => (description, String::new()),
            };
            (!d.trim().is_empty() || !r.trim().is_empty()).then_some(CodeFix {
                description: d,
                replacement: r,
            })
        })
        .collect();
    Ok(StructuredFinding {
        kind,
        rule: raw.rule,
        title: raw.title,
        summary: raw.summary,
        severity,
        confidence_bps,
        anchor,
        evidence: raw.evidence.unwrap_or_default(),
        fixes,
    })
}

/// Trims surrounding whitespace and repeated leading `./` prefixes while preserving leading `/`
/// so absolute paths remain rejected by downstream relative-path validation.
#[must_use]
pub(crate) fn normalize_anchor_path(path: &str) -> &str {
    let mut trimmed = path.trim();
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    trimmed
}

fn convert_anchor(raw: &RawAnchor) -> Result<CodeAnchor, LlmError> {
    let normalized = normalize_anchor_path(&raw.path);
    if normalized.is_empty() {
        return Err(LlmError::json_parse(0, "anchor.path must not be empty"));
    }
    let start_line = raw
        .start_line
        .or(raw.line)
        .ok_or_else(|| LlmError::json_parse(0, "missing required field 'start_line'"))?;
    if start_line == 0 {
        return Err(LlmError::json_parse(
            0,
            "invalid anchor start_line 0; line numbers are 1-based",
        ));
    }
    Ok(CodeAnchor {
        path: normalized.to_owned(),
        start_line,
        end_line: raw.end_line.map_or(start_line, |e| e.max(start_line)),
    })
}

fn parse_confidence_bps(num: &Number) -> Result<u16, LlmError> {
    if let Some(n) = num.as_u64() {
        return u16::try_from(n)
            .ok()
            .filter(|&bps| bps <= MAX_CONFIDENCE_BPS)
            .ok_or_else(|| {
                LlmError::json_parse(
                    0,
                    format!("confidence_bps {n} exceeds 0..={MAX_CONFIDENCE_BPS}"),
                )
            });
    }
    let f = num
        .as_f64()
        .filter(|f| f.is_finite() && (0.0..=1.0).contains(f))
        .ok_or_else(|| LlmError::json_parse(0, format!("invalid confidence_bps '{num}'")))?;
    format!("{:.0}", (f * f64::from(MAX_CONFIDENCE_BPS)).round().abs())
        .parse()
        .map_err(|_| LlmError::json_parse(0, format!("invalid confidence_bps '{num}'")))
}

#[cfg(test)]
mod tests {
    use triage_llm::json::strip_json_code_fence;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn structured_analyzer_response_round_trips_losslessly() -> TestResult {
        let original = StructuredAnalyzerResponse {
            findings: vec![StructuredFinding {
                kind: Some(PrSignalKind::Defect),
                rule: "triage.security/sql-injection".to_owned(),
                title: "Unsanitized query interpolation".to_owned(),
                summary: "User input reaches SQL format string directly.".to_owned(),
                severity: PrSeverity::Critical,
                confidence_bps: 9250,
                anchor: Some(CodeAnchor {
                    path: "src/db/query.rs".to_owned(),
                    start_line: 42,
                    end_line: 45,
                }),
                evidence: "format!(\"SELECT * FROM t WHERE id = {}\", user_id)".to_owned(),
                fixes: vec![CodeFix {
                    description: "Use bound parameter".to_owned(),
                    replacement: "sqlx::query(\"SELECT * FROM t WHERE id = $1\").bind(user_id)"
                        .to_owned(),
                }],
            }],
            ruled_out: vec![StructuredRuledOut {
                rule: "triage.security/path-traversal".to_owned(),
                anchor: Some(CodeAnchor::single_line("src/fs.rs", 10)),
                reason: "Path is validated against canonical root.".to_owned(),
            }],
            notes: vec!["Checked 3 hunks with 100% KV-cache hit".to_owned()],
        };

        let encoded = encode_analyzer_response(&original);
        let decoded = decode_analyzer_response(&encoded)?;
        assert_eq!(decoded, original);
        Ok(())
    }

    #[test]
    fn rejects_invalid_analyzer_fields() {
        let bad_confidence = r#"{"findings":[{"rule":"r","title":"t","summary":"s","severity":"high","confidence_bps":10001}]}"#;
        assert!(decode_analyzer_response(bad_confidence).is_err());

        let bad_severity = r#"{"findings":[{"rule":"r","title":"t","summary":"s","severity":"urgent","confidence_bps":5000}]}"#;
        assert!(decode_analyzer_response(bad_severity).is_err());

        let bad_anchor = r#"{"findings":[{"rule":"r","title":"t","summary":"s","severity":"low","confidence_bps":5000,"anchor":{"path":"a.rs","start_line":0,"end_line":2}}]}"#;
        assert!(decode_analyzer_response(bad_anchor).is_err());

        let bad_float_confidence = r#"{"findings":[{"rule":"r","title":"t","summary":"s","severity":"low","confidence_bps":1.5}]}"#;
        assert!(decode_analyzer_response(bad_float_confidence).is_err());
    }

    #[test]
    fn normalizes_signal_kind_synonyms_and_falls_back_on_unknown_kind() -> TestResult {
        let raw = r#"{"findings":[
            {"kind":"bug","rule":"r1","title":"t1","summary":"s1","severity":"high"},
            {"kind":"drift","rule":"r2","title":"t2","summary":"s2","severity":"medium"},
            {"kind":"migration","rule":"r3","title":"t3","summary":"s3","severity":"medium"},
            {"kind":"simplicity","rule":"r4","title":"t4","summary":"s4","severity":"low"},
            {"kind":"nitpick","rule":"r5","title":"t5","summary":"s5","severity":"low"}
        ]}"#;
        let decoded = decode_analyzer_response(raw)?;
        let kinds: Vec<Option<PrSignalKind>> = decoded.findings.iter().map(|f| f.kind).collect();
        assert_eq!(
            kinds,
            vec![
                Some(PrSignalKind::Defect),
                Some(PrSignalKind::IntentDrift),
                Some(PrSignalKind::ProductRisk),
                Some(PrSignalKind::ChurnBloat),
                None,
            ]
        );
        Ok(())
    }

    #[test]
    fn decode_analyzer_response_defaults_harmless_omitted_subfields() -> TestResult {
        let raw = r#"{
            "findings": [
                {
                    "rule": "correctness/nil-check",
                    "title": "Unchecked nil dereference",
                    "summary": "Value may be nil before field access.",
                    "severity": "Warning",
                    "anchor": {"path": "src/handler.rs", "start_line": 12},
                    "fixes": [
                        {"description": "Return early when missing"},
                        {"description": "", "replacement": ""},
                        {"replacement": "if let Some(v) = val { ... }"}
                    ]
                },
                {
                    "rule": "security/auth",
                    "title": "Missing check",
                    "summary": "Endpoint omits permission guard.",
                    "severity": "ERROR",
                    "confidence_bps": 0.9,
                    "anchor": {"path": "src/auth.rs", "line": 40, "end_line": 35}
                }
            ]
        }"#;

        let decoded = decode_analyzer_response(raw)?;
        assert_eq!(decoded.ruled_out, Vec::new());
        assert_eq!(decoded.notes, Vec::<String>::new());
        assert_eq!(decoded.findings.len(), 2);

        let first = decoded.findings.first().ok_or("missing first finding")?;
        assert_eq!(first.kind, None);
        assert_eq!(first.severity, PrSeverity::Medium);
        assert_eq!(first.confidence_bps, DEFAULT_CONFIDENCE_BPS);
        assert_eq!(first.evidence, "");
        assert_eq!(
            first.anchor,
            Some(CodeAnchor {
                path: "src/handler.rs".to_owned(),
                start_line: 12,
                end_line: 12,
            })
        );
        assert_eq!(
            first.fixes,
            vec![
                CodeFix {
                    description: "Return early when missing".to_owned(),
                    replacement: String::new(),
                },
                CodeFix {
                    description: String::new(),
                    replacement: "if let Some(v) = val { ... }".to_owned(),
                },
            ]
        );

        let second = decoded.findings.get(1).ok_or("missing second finding")?;
        assert_eq!(second.severity, PrSeverity::High);
        assert_eq!(second.confidence_bps, 9_000);
        assert_eq!(second.fixes, Vec::new());
        assert_eq!(
            second.anchor,
            Some(CodeAnchor {
                path: "src/auth.rs".to_owned(),
                start_line: 40,
                end_line: 40,
            })
        );

        let single_note = decode_analyzer_response(
            r#"{"findings":[],"ruled_out":["Verified caller sanitizes path"],"notes":"checked all callers"}"#,
        )?;
        assert_eq!(single_note.notes, vec!["checked all callers"]);
        assert_eq!(single_note.ruled_out.len(), 1);
        assert_eq!(
            single_note.ruled_out.first().map(|r| r.reason.as_str()),
            Some("Verified caller sanitizes path")
        );

        assert!(decode_analyzer_response(r#"{"notes":["only notes"]}"#).is_err());

        let with_preamble = "Here are my findings:\n```json\n{\"findings\":[],\"ruled_out\":[],\"notes\":[\"clean\"]}\n```\nDone.";
        let parsed = decode_analyzer_response(strip_json_code_fence(with_preamble))?;
        assert_eq!(parsed.notes, vec!["clean"]);

        let typed = decode_analyzer_response(
            r#"{"findings":[{"kind":"intent_drift","rule":"drift","title":"t","summary":"s","severity":"high"},{"kind":"product-risk","rule":"risk","title":"t2","summary":"s2","severity":"medium"},{"kind":"churn_bloat","rule":"bloat","title":"t3","summary":"s3","severity":"low"}]}"#,
        )?;
        let kinds: Vec<Option<PrSignalKind>> = typed.findings.iter().map(|f| f.kind).collect();
        assert_eq!(
            kinds,
            vec![
                Some(PrSignalKind::IntentDrift),
                Some(PrSignalKind::ProductRisk),
                Some(PrSignalKind::ChurnBloat),
            ]
        );
        Ok(())
    }

    #[test]
    fn convert_anchor_normalizes_dot_slash_and_preserves_leading_slash() -> TestResult {
        let raw = r#"{
            "findings": [
                {
                    "rule": "logic/check",
                    "title": "Dot-slash path",
                    "summary": "Leading ./ should normalize cleanly.",
                    "severity": "medium",
                    "anchor": {"path": "  ././src/lib.rs  ", "start_line": 7}
                },
                {
                    "rule": "security/abs",
                    "title": "Absolute path",
                    "summary": "Leading / must not be stripped.",
                    "severity": "high",
                    "anchor": {"path": "  /etc/passwd  ", "start_line": 1}
                }
            ]
        }"#;
        let decoded = decode_analyzer_response(raw)?;
        assert_eq!(
            decoded
                .findings
                .first()
                .and_then(|f| f.anchor.as_ref())
                .map(|a| a.path.as_str()),
            Some("src/lib.rs")
        );
        assert_eq!(
            decoded
                .findings
                .get(1)
                .and_then(|f| f.anchor.as_ref())
                .map(|a| a.path.as_str()),
            Some("/etc/passwd")
        );
        assert!(
            decode_analyzer_response(
                r#"{"findings":[{"rule":"r","title":"t","summary":"s","severity":"low","anchor":{"path":"  ./  ","start_line":1}}]}"#,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn decode_analyzer_response_tolerates_flexible_and_malformed_ruled_out_entries() -> TestResult {
        let raw = r#"{
            "findings": [
                {
                    "kind": "churn_bloat",
                    "rule": "dead-wrapper",
                    "title": "Single-caller pass-through wrapper",
                    "summary": "Wrapper only forwards arguments once.",
                    "severity": "medium",
                    "anchor": {"path": "src/lib.rs", "start_line": 12}
                }
            ],
            "ruled_out": [
                {
                    "anchor": {"path": "src/helper.rs", "start_line": 8},
                    "reason": "Helper is shared across three handlers."
                },
                {
                    "anchor": "src/adapter.rs:42",
                    "summary": "Adapter isolates third-party trait bounds."
                },
                {
                    "title": "Explicit error enum",
                    "anchor": {"path": "src/error.rs", "start_line": 0}
                },
                {"unexpected": 123},
                42,
                null
            ]
        }"#;

        let decoded = decode_analyzer_response(raw)?;
        assert_eq!(decoded.findings.len(), 1);
        assert_eq!(
            decoded.ruled_out,
            vec![
                StructuredRuledOut {
                    rule: DEFAULT_RULED_OUT_RULE.to_owned(),
                    anchor: Some(CodeAnchor::single_line("src/helper.rs", 8)),
                    reason: "Helper is shared across three handlers.".to_owned(),
                },
                StructuredRuledOut {
                    rule: DEFAULT_RULED_OUT_RULE.to_owned(),
                    anchor: None,
                    reason: "Adapter isolates third-party trait bounds.".to_owned(),
                },
                StructuredRuledOut {
                    rule: DEFAULT_RULED_OUT_RULE.to_owned(),
                    anchor: None,
                    reason: "Explicit error enum".to_owned(),
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn decode_analyzer_response_accepts_plain_string_and_object_fixes() -> TestResult {
        let raw = r#"{
            "findings": [
                {
                    "rule": "logic/fix-shapes",
                    "title": "Mixed fix entries",
                    "summary": "Supports both plain strings and structured fix objects.",
                    "severity": "medium",
                    "fixes": [
                        "Use the shared validator instead of duplicating the check",
                        "   ",
                        {"description": "Replace inline check", "replacement": "validate(input)?;"}
                    ]
                }
            ]
        }"#;
        let decoded = decode_analyzer_response(raw)?;
        let finding = decoded.findings.first().ok_or("missing finding")?;
        assert_eq!(
            finding.fixes,
            vec![
                CodeFix {
                    description: "Use the shared validator instead of duplicating the check"
                        .to_owned(),
                    replacement: String::new(),
                },
                CodeFix {
                    description: "Replace inline check".to_owned(),
                    replacement: "validate(input)?;".to_owned(),
                },
            ]
        );
        Ok(())
    }
}
