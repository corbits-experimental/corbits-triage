//! Deterministic scripted [`LlmClient`] for offline `--mock` CLI smoke runs.

use plugin_review_pack::response::{
    StructuredAnalyzerResponse, StructuredFinding, encode_analyzer_response,
};
use serde_json::json;
use triage_git::diff::{DiffLineKind, ParsedDiff};
use triage_git::domain::{CodeAnchor, PrSeverity};
use triage_llm::client::{ChatRequest, ChatResponse, LlmClient, MockLlmClient, TokenUsage};
use triage_llm::error::LlmError;

pub(crate) const MOCK_MODEL_NAME: &str = "mock-triage-model";

#[derive(Debug)]
pub(crate) struct ScriptedMockClient {
    logic: MockLlmClient,
    clean: MockLlmClient,
    brief: MockLlmClient,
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
        let empty = encode_analyzer_response(&StructuredAnalyzerResponse::default());
        let usage = TokenUsage {
            input_tokens: 1_200,
            output_tokens: 120,
            cached_input_tokens: 960,
        };
        Self {
            logic: MockLlmClient::new(vec![ChatResponse {
                content: encode_analyzer_response(&logic_payload),
                tool_calls: Vec::new(),
                usage,
            }]),
            clean: MockLlmClient::new(
                (0..8)
                    .map(|_| ChatResponse {
                        content: empty.clone(),
                        tool_calls: Vec::new(),
                        usage,
                    })
                    .collect(),
            ),
            brief: MockLlmClient::new(vec![ChatResponse {
                content: json!({
                    "summary": "Review completed across active analyzers with verified findings.",
                    "open_questions": [],
                })
                .to_string(),
                tool_calls: Vec::new(),
                usage: TokenUsage {
                    input_tokens: 600,
                    output_tokens: 60,
                    cached_input_tokens: 300,
                },
            }]),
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
            return Ok(ChatResponse {
                content: json!({ "verdicts": verdicts }).to_string(),
                tool_calls: Vec::new(),
                usage: TokenUsage {
                    input_tokens: 900,
                    output_tokens: 80,
                    cached_input_tokens: 600,
                },
            });
        }
        if system.starts_with("You are the Triage Brief Synthesizer.") {
            return self.brief.complete(request);
        }
        if user
            .lines()
            .take(10)
            .any(|line| line.contains("Line-by-Line Logic"))
        {
            return self.logic.complete(request);
        }
        self.clean.complete(request)
    }
}

fn first_added_anchor(diff: &ParsedDiff) -> Option<(CodeAnchor, String)> {
    for file in &diff.files {
        let Some(path) = file.new_path.as_deref() else {
            continue;
        };
        for hunk in &file.hunks {
            for line in &hunk.lines {
                if line.kind == DiffLineKind::Added
                    && let Some(line_no) = line.new_line
                {
                    return Some((CodeAnchor::single_line(path, line_no), line.content.clone()));
                }
            }
        }
    }
    None
}
