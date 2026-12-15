//! Deterministic scripted [`LlmClient`] for offline `--mock` CLI smoke runs.

use plugin_review_pack::response::{
    StructuredAnalyzerResponse, StructuredFinding, encode_analyzer_response,
};
use serde_json::json;
use triage_git::diff::{DiffLineKind, ParsedDiff};
use triage_git::domain::{CodeAnchor, PrSeverity};
use triage_llm::client::{ChatRequest, ChatResponse, LlmClient, TokenUsage};
use triage_llm::error::LlmError;

pub(crate) const MOCK_MODEL_NAME: &str = "mock-triage-model";

const ANALYZER_USAGE: TokenUsage = TokenUsage {
    input_tokens: 1_200,
    output_tokens: 120,
    cached_input_tokens: 960,
};
const BRIEF_JSON: &str = r#"{"summary":"Review completed across active analyzers with verified findings.","open_questions":[]}"#;
const BRIEF_USAGE: TokenUsage = TokenUsage {
    input_tokens: 600,
    output_tokens: 60,
    cached_input_tokens: 300,
};
const VERIFIER_USAGE: TokenUsage = TokenUsage {
    input_tokens: 900,
    output_tokens: 80,
    cached_input_tokens: 600,
};

#[derive(Debug)]
pub(crate) struct ScriptedMockClient {
    logic_content: String,
    empty_content: String,
}

impl ScriptedMockClient {
    pub(crate) fn for_diff(diff: &ParsedDiff) -> Self {
        let (anchor, evidence) = first_added_anchor(diff).map_or_else(
            || (None, "diff change detected".to_owned()),
            |(anchor, line)| (Some(anchor), line.trim().to_owned()),
        );
        let logic_payload = StructuredAnalyzerResponse {
            findings: vec![StructuredFinding {
                rule: "mock-edge-case".to_owned(),
                title: "Verify boundary handling on modified path".to_owned(),
                summary: "Mock logic analyzer flagged the changed hunk for verification."
                    .to_owned(),
                severity: PrSeverity::Medium,
                confidence_bps: 8_500,
                anchor,
                evidence,
                fixes: Vec::new(),
            }],
            ruled_out: Vec::new(),
            notes: vec!["mock logic pass".to_owned()],
        };
        Self {
            logic_content: encode_analyzer_response(&logic_payload),
            empty_content: encode_analyzer_response(&StructuredAnalyzerResponse::default()),
        }
    }
}

impl LlmClient for ScriptedMockClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        request.validate()?;
        let system = request.messages.first().map_or("", |m| m.content.as_str());
        let user = request.messages.get(1).map_or("", |m| m.content.as_str());

        if system.starts_with("You are the Triage Skeptic Verifier.") {
            let verdicts: Vec<_> = user
                .lines()
                .filter_map(|line| line.strip_prefix("- id: "))
                .filter_map(|id| id.trim().parse::<u64>().ok())
                .map(|id| json!({ "id": id, "decision": "keep" }))
                .collect();
            return Ok(text_response(
                json!({ "verdicts": verdicts }).to_string(),
                VERIFIER_USAGE,
            ));
        }
        if system.starts_with("You are the Triage Brief Synthesizer.") {
            return Ok(text_response(BRIEF_JSON.to_owned(), BRIEF_USAGE));
        }
        let content = if user
            .lines()
            .take(10)
            .any(|line| line.contains("Line-by-Line Logic"))
        {
            self.logic_content.clone()
        } else {
            self.empty_content.clone()
        };
        Ok(text_response(content, ANALYZER_USAGE))
    }
}

fn text_response(content: String, usage: TokenUsage) -> ChatResponse {
    ChatResponse {
        content,
        tool_calls: Vec::new(),
        usage,
    }
}

fn first_added_anchor(diff: &ParsedDiff) -> Option<(CodeAnchor, String)> {
    diff.files.iter().find_map(|file| {
        let path = file.new_path.as_deref()?;
        file.hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .find_map(|line| match (line.kind, line.new_line) {
                (DiffLineKind::Added, Some(line_no)) => {
                    Some((CodeAnchor::single_line(path, line_no), line.content.clone()))
                }
                _ => None,
            })
    })
}
