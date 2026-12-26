//! Keeps what each model call saw and answered.
//!
//! One folder for each conversation (a lens, a verifier pass, the brief), named by its heading.
//! One file for each model call, in order. A file is an OTLP/JSON document with one `chat` span
//! in the OpenTelemetry `GenAI` conventions, so a tool that reads those (`ceval record`) can show a
//! step, or ask for it again with other words.

use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use triage_llm::LlmError;
use triage_llm::client::{ChatMessage, ChatRequest, ChatResponse, ChatRole, LlmClient, ToolCall};

/// An [`LlmClient`] that writes each call of `inner` to a folder.
#[derive(Debug)]
pub(crate) struct TracingLlmClient {
    inner: Arc<dyn LlmClient>,
    folder: PathBuf,
}

impl TracingLlmClient {
    pub(crate) const fn new(inner: Arc<dyn LlmClient>, folder: PathBuf) -> Self {
        Self { inner, folder }
    }

    fn keep(&self, request: &ChatRequest, response: &ChatResponse, started: u128) {
        let (system, turns) = match request.messages.split_first() {
            Some((first, rest)) if first.role == ChatRole::System => (first.content.as_str(), rest),
            _ => ("", request.messages.as_slice()),
        };
        let first_words = turns.first().map_or("", |message| message.content.as_str());
        let mut hasher = DefaultHasher::new();
        (system, first_words).hash(&mut hasher);
        let conversation = hasher.finish();
        let step = turns
            .iter()
            .filter(|message| message.role == ChatRole::Assistant)
            .count()
            .saturating_add(1);
        let answer = json!([{
            "role": "assistant",
            "parts": parts(&response.content, &response.tool_calls),
        }]);
        let text = |key: &str, value: String| json!({"key": key, "value": {"stringValue": value}});
        let count =
            |key: &str, value: u64| json!({"key": key, "value": {"intValue": value.to_string()}});
        let span = json!({
            "traceId": format!("{conversation:032x}"),
            "spanId": format!("{step:016x}"),
            "name": "chat",
            "startTimeUnixNano": started.to_string(),
            "endTimeUnixNano": now().to_string(),
            "attributes": [
                text("gen_ai.operation.name", "chat".to_owned()),
                text("gen_ai.provider.name", "openai-chat".to_owned()),
                text("gen_ai.request.model", request.model.clone()),
                text("gen_ai.system_instructions", system.to_owned()),
                text("gen_ai.input.messages", turns.iter().map(message).collect::<Value>().to_string()),
                text("gen_ai.output.messages", answer.to_string()),
                count("gen_ai.usage.input_tokens", response.usage.input_tokens),
                count("gen_ai.usage.output_tokens", response.usage.output_tokens),
            ],
        });
        let document = json!({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]});
        let folder = self.folder.join(format!(
            "{}-{:08x}",
            heading(first_words),
            conversation >> 32
        ));
        // A trace that cannot be written must not stop the review.
        if fs::create_dir_all(&folder).is_err() {
            return;
        }
        // Two agents with the same words (two verifier groups) share a folder: the second gets "-2".
        for copy in 1..=64 {
            let name = if copy == 1 {
                format!("{step:03}.json")
            } else {
                format!("{step:03}-{copy}.json")
            };
            if let Ok(mut file) = File::create_new(folder.join(name)) {
                let _ = file.write_all(document.to_string().as_bytes());
                return;
            }
        }
    }
}

impl LlmClient for TracingLlmClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        let started = now();
        let response = self.inner.complete(request)?;
        self.keep(request, &response, started);
        Ok(response)
    }
}

fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos())
}

/// The folder name of a conversation: its first heading, in lower-case letters, digits and "-".
fn heading(first_words: &str) -> String {
    let line = first_words
        .lines()
        .find_map(|line| line.strip_prefix("### "))
        .unwrap_or("conversation");
    let mut name = String::new();
    for letter in line.chars().take(40) {
        if letter.is_ascii_alphanumeric() {
            name.push(letter.to_ascii_lowercase());
        } else if !name.ends_with('-') {
            name.push('-');
        }
    }
    name.trim_matches('-').to_owned()
}

fn message(message: &ChatMessage) -> Value {
    let parts = if message.role == ChatRole::Tool {
        json!([{
            "type": "tool_call_response",
            "id": message.tool_call_id.as_deref().unwrap_or_default(),
            "name": "shell",
            "response": message.content,
        }])
    } else {
        parts(&message.content, &message.tool_calls)
    };
    json!({"role": message.role.as_str(), "parts": parts})
}

fn parts(content: &str, tool_calls: &[ToolCall]) -> Value {
    let words = (!content.is_empty()).then(|| json!({"type": "text", "content": content}));
    let calls = tool_calls.iter().map(|call| {
        let arguments = call
            .raw_arguments
            .clone()
            .unwrap_or_else(|| json!({"command": call.command}).to_string());
        json!({"type": "tool_call", "id": call.id, "name": call.name, "arguments": arguments})
    });
    words.into_iter().chain(calls).collect()
}

#[cfg(test)]
mod tests {
    use triage_llm::client::{MockLlmClient, TokenUsage};

    use super::*;

    #[test]
    fn each_model_call_is_kept_as_one_file_in_the_folder_of_its_conversation()
    -> Result<(), Box<dyn std::error::Error>> {
        let folder = std::env::temp_dir().join(format!("triage-trace-{}", std::process::id()));
        let answer = ChatResponse {
            content: "{\"findings\":[]}".to_owned(),
            tool_calls: Vec::new(),
            usage: TokenUsage {
                input_tokens: 7,
                ..TokenUsage::default()
            },
        };
        let client = TracingLlmClient::new(
            Arc::new(MockLlmClient::new(vec![answer.clone(), answer])),
            folder.clone(),
        );
        let request = ChatRequest {
            model: "a-model".to_owned(),
            messages: vec![
                ChatMessage::system("You are Triage.".to_owned()),
                ChatMessage::user("### QA Engineer: Break It\nFind the case.".to_owned()),
            ],
            temperature_milli: 0,
            max_output_tokens: None,
            json_mode: true,
            enable_shell_tool: true,
            reasoning_effort: None,
        };
        client.complete(&request)?;
        client.complete(&request)?;

        let conversations: Vec<_> = fs::read_dir(&folder)?.collect::<Result<_, _>>()?;
        let [conversation] = conversations.as_slice() else {
            return Err("expected one conversation folder".into());
        };
        let name = conversation.file_name().to_string_lossy().into_owned();
        let second = fs::read_to_string(conversation.path().join("001-2.json"));
        let kept: Value =
            serde_json::from_str(&fs::read_to_string(conversation.path().join("001.json"))?)?;
        fs::remove_dir_all(&folder)?;

        assert!(name.starts_with("qa-engineer-break-it-"), "{name}");
        assert!(
            second.is_ok(),
            "the same step of a second agent is kept too"
        );
        let attribute = |key: &str| {
            kept.pointer("/resourceSpans/0/scopeSpans/0/spans/0/attributes")
                .and_then(Value::as_array)
                .and_then(|all| all.iter().find(|one| one.get("key") == Some(&json!(key))))
                .and_then(|one| one.pointer("/value/stringValue"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        assert_eq!(
            attribute("gen_ai.system_instructions").as_deref(),
            Some("You are Triage.")
        );
        // The messages are JSON in a string. Compare them as values: the order of the keys is
        // not part of the format.
        let messages = |key: &str| {
            let text = attribute(key)?;
            serde_json::from_str::<Value>(&text).ok()
        };
        assert_eq!(
            messages("gen_ai.input.messages"),
            Some(json!([{"role": "user", "parts": [
                {"type": "text", "content": "### QA Engineer: Break It\nFind the case."},
            ]}]))
        );
        assert_eq!(
            messages("gen_ai.output.messages"),
            Some(json!([{"role": "assistant", "parts": [
                {"type": "text", "content": "{\"findings\":[]}"},
            ]}]))
        );
        Ok(())
    }
}
