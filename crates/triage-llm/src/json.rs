//! Typed `serde_json` codecs for `OpenAI` chat completions, native tool calls,
//! and incremental SSE responses.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::client::{
    ChatMessage, ChatRequest, ChatResponse, ChatRole, SHELL_TOOL_NAME, TokenUsage, ToolCall,
};
use crate::error::LlmError;

const MAX_OBJECT_SCAN_ATTEMPTS: usize = 64;
const MAX_REASONING_ONLY_BYTES: usize = 512 * 1024;
const MAX_SSE_CHUNKS: usize = 250_000;
const MAX_SSE_LINES: usize = 1_000_000;
const MAX_SSE_TOOL_CALLS: usize = 64;
const SHELL_TOOLS_JSON: &str = "[{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"description\":\"Run a read-only shell command in the repository. Do not modify files or access the network.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"],\"additionalProperties\":false}}}]";

pub(crate) const EMPTY_SSE_STREAM_ERROR: &str =
    "SSE stream completed without content or tool_calls";

#[derive(Serialize)]
struct WireOutMessage<'a> {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireOutToolCall<'a>>,
}

#[derive(Serialize)]
struct WireOutToolCall<'a> {
    id: &'a str,
    r#type: &'static str,
    function: WireOutFnCall<'a>,
}

#[derive(Serialize)]
struct WireOutFnCall<'a> {
    name: &'a str,
    arguments: Cow<'a, str>,
}

#[derive(Serialize, Deserialize)]
struct ShellArgs<'a> {
    command: Cow<'a, str>,
}

#[derive(Deserialize)]
struct WireEnvelope {
    error: Option<Value>,
    choices: Option<Vec<WireChoice>>,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct WireChoice {
    message: Option<WireDelta>,
    delta: Option<WireDelta>,
}

#[derive(Deserialize)]
struct WireDelta {
    content: Option<String>,
    tool_calls: Option<Vec<WireToolDelta>>,
    reasoning_content: Option<Value>,
    reasoning: Option<Value>,
}

#[derive(Deserialize)]
struct WireToolDelta {
    index: Option<u64>,
    id: Option<String>,
    function: Option<WireFnDelta>,
}

#[derive(Deserialize)]
struct WireFnDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    prompt_tokens: Option<u64>,
    input_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    output_tokens: Option<u64>,
    prompt_tokens_details: Option<WirePromptDetails>,
    prompt_cache_hit_tokens: Option<u64>,
    cached_input_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct WirePromptDetails {
    cached_tokens: Option<u64>,
}

impl WireUsage {
    fn into_token_usage(self) -> TokenUsage {
        let nested = self.prompt_tokens_details.and_then(|d| d.cached_tokens);
        TokenUsage {
            input_tokens: self.prompt_tokens.or(self.input_tokens).unwrap_or(0),
            output_tokens: self.completion_tokens.or(self.output_tokens).unwrap_or(0),
            cached_input_tokens: nested
                .or(self.prompt_cache_hit_tokens)
                .or(self.cached_input_tokens)
                .unwrap_or(0),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum SseDecoderMode {
    #[default]
    Undecided,
    PlainJson,
    EventStream,
}

#[derive(Debug, Default)]
struct SseToolCallBuilder {
    id: String,
    name: String,
    arguments: String,
}

/// Incremental Server-Sent Events (`text/event-stream`) decoder for OpenAI-compatible
/// `/v1/chat/completions` streams.
#[derive(Debug, Default)]
pub struct SseStreamDecoder {
    max_payload_bytes: usize,
    mode: SseDecoderMode,
    plain_json_buf: String,
    content: String,
    payload_bytes: usize,
    reasoning_bytes: usize,
    chunk_count: usize,
    line_count: usize,
    saw_content: bool,
    saw_data_chunk: bool,
    done: bool,
    usage: TokenUsage,
    tool_call_builders: BTreeMap<u64, SseToolCallBuilder>,
}

impl SseStreamDecoder {
    /// Creates a new incremental decoder enforcing `max_payload_bytes` on retained output.
    #[must_use]
    pub const fn new(max_payload_bytes: usize) -> Self {
        Self {
            max_payload_bytes,
            mode: SseDecoderMode::Undecided,
            plain_json_buf: String::new(),
            content: String::new(),
            payload_bytes: 0,
            reasoning_bytes: 0,
            chunk_count: 0,
            line_count: 0,
            saw_content: false,
            saw_data_chunk: false,
            done: false,
            usage: TokenUsage {
                input_tokens: 0,
                output_tokens: 0,
                cached_input_tokens: 0,
            },
            tool_call_builders: BTreeMap::new(),
        }
    }

    #[cfg(any(feature = "native", test))]
    pub(crate) fn is_reasoning_only(&self) -> bool {
        self.reasoning_bytes > 0 && !self.saw_content && self.tool_call_builders.is_empty()
    }

    /// Processes a single line from an SSE stream or a plain JSON fallback response.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::ResponseLimitExceeded`], [`LlmError::ApiError`], or
    /// [`LlmError::JsonParse`] on limit, API error, or syntax/schema violations.
    pub fn push_line(&mut self, raw_line: &str) -> Result<(), LlmError> {
        if self.line_count >= MAX_SSE_LINES {
            return Err(LlmError::json_parse(
                0,
                format!("SSE stream exceeded maximum of {MAX_SSE_LINES} lines"),
            ));
        }
        self.line_count = self.line_count.saturating_add(1);
        if self.done {
            return Ok(());
        }
        if self.mode == SseDecoderMode::Undecided {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                return Ok(());
            }
            self.mode = if trimmed.starts_with('{') {
                SseDecoderMode::PlainJson
            } else {
                SseDecoderMode::EventStream
            };
        }
        if self.mode == SseDecoderMode::PlainJson {
            let sep = usize::from(!self.plain_json_buf.is_empty());
            if self
                .plain_json_buf
                .len()
                .saturating_add(sep)
                .saturating_add(raw_line.len())
                > self.max_payload_bytes
            {
                return Err(LlmError::ResponseLimitExceeded {
                    limit: self.max_payload_bytes,
                });
            }
            if sep > 0 {
                self.plain_json_buf.push('\n');
            }
            self.plain_json_buf.push_str(raw_line);
            return Ok(());
        }
        self.push_event_stream_line(raw_line)
    }

    /// Finalizes the stream and returns the assembled [`ChatResponse`].
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::ApiError`] or [`LlmError::JsonParse`] on empty or invalid streams.
    pub fn finish(self) -> Result<ChatResponse, LlmError> {
        match self.mode {
            SseDecoderMode::Undecided => Err(LlmError::json_parse(0, "empty SSE response body")),
            SseDecoderMode::PlainJson => decode_chat_response(self.plain_json_buf.trim()),
            SseDecoderMode::EventStream => {
                if !self.saw_data_chunk {
                    return Err(LlmError::json_parse(
                        0,
                        "SSE response contained no data chunks",
                    ));
                }
                let tool_calls = self
                    .tool_call_builders
                    .into_values()
                    .map(|b| build_tool_call(b.id, b.name, b.arguments))
                    .collect::<Result<Vec<_>, _>>()?;
                if !self.saw_content && tool_calls.is_empty() {
                    return Err(LlmError::json_parse(0, EMPTY_SSE_STREAM_ERROR));
                }
                Ok(ChatResponse {
                    content: self.content,
                    tool_calls,
                    usage: self.usage,
                })
            }
        }
    }

    fn push_event_stream_line(&mut self, raw_line: &str) -> Result<(), LlmError> {
        let Some(payload) = raw_line.trim().strip_prefix("data:").map(str::trim) else {
            return Ok(());
        };
        if payload.is_empty() {
            return Ok(());
        }
        if payload == "[DONE]" {
            self.done = true;
            return Ok(());
        }
        if self.chunk_count >= MAX_SSE_CHUNKS {
            return Err(LlmError::json_parse(
                0,
                format!("SSE stream exceeded maximum of {MAX_SSE_CHUNKS} data chunks"),
            ));
        }
        self.chunk_count = self.chunk_count.saturating_add(1);

        let env: WireEnvelope = serde_json::from_str(payload).map_err(|e| serde_parse_err(&e))?;
        if let Some(err_val) = env.error
            && env.choices.is_none()
        {
            return Err(LlmError::ApiError {
                status_code: None,
                body: extract_api_error_message(&err_val),
            });
        }
        self.saw_data_chunk = true;
        if let Some(usage) = env.usage {
            self.usage = usage.into_token_usage();
        }
        let Some(delta) = env
            .choices
            .and_then(|c| c.into_iter().next())
            .and_then(|c| c.delta)
        else {
            return Ok(());
        };
        if let Some(piece) = delta.content {
            self.record_payload_bytes(piece.len())?;
            self.content.push_str(&piece);
            self.saw_content |= !piece.is_empty();
        }
        if let Some(tool_calls) = delta.tool_calls {
            self.accumulate_sse_tool_calls(tool_calls)?;
        }
        if !self.saw_content
            && self.tool_call_builders.is_empty()
            && let Some(piece) = delta
                .reasoning_content
                .as_ref()
                .and_then(Value::as_str)
                .or_else(|| delta.reasoning.as_ref().and_then(Value::as_str))
        {
            self.reasoning_bytes = self.reasoning_bytes.saturating_add(piece.len());
            if self.reasoning_bytes > MAX_REASONING_ONLY_BYTES {
                return Err(LlmError::json_parse(0, EMPTY_SSE_STREAM_ERROR));
            }
        }
        Ok(())
    }

    const fn record_payload_bytes(&mut self, added: usize) -> Result<(), LlmError> {
        let next = self.payload_bytes.saturating_add(added);
        if next > self.max_payload_bytes {
            return Err(LlmError::ResponseLimitExceeded {
                limit: self.max_payload_bytes,
            });
        }
        self.payload_bytes = next;
        Ok(())
    }

    fn accumulate_sse_tool_calls(&mut self, items: Vec<WireToolDelta>) -> Result<(), LlmError> {
        for item in items {
            let index = item.index.unwrap_or(0);
            if !self.tool_call_builders.contains_key(&index)
                && self.tool_call_builders.len() >= MAX_SSE_TOOL_CALLS
            {
                return Err(LlmError::json_parse(
                    0,
                    format!("SSE response exceeded maximum of {MAX_SSE_TOOL_CALLS} tool calls"),
                ));
            }
            let (name_opt, args_opt) = item
                .function
                .map_or((None, None), |f| (f.name, f.arguments));
            let cur = self.tool_call_builders.get(&index);
            let id_set = item
                .id
                .filter(|s| !s.is_empty() && cur.is_none_or(|b| b.id.is_empty()));
            let name_set =
                name_opt.filter(|s| !s.is_empty() && cur.is_none_or(|b| b.name.is_empty()));
            let added = id_set
                .as_ref()
                .map_or(0, String::len)
                .saturating_add(name_set.as_ref().map_or(0, String::len))
                .saturating_add(args_opt.as_ref().map_or(0, String::len));
            self.record_payload_bytes(added)?;

            let builder = self.tool_call_builders.entry(index).or_default();
            if let Some(id) = id_set {
                builder.id = id;
            }
            if let Some(name) = name_set {
                builder.name = name;
            }
            if let Some(args) = args_opt {
                builder.arguments.push_str(&args);
            }
        }
        Ok(())
    }
}

/// Reports whether `err` represents an empty or reasoning-only SSE stream
/// that completed without emitting visible content or tool calls.
#[must_use]
pub fn is_empty_sse_stream_error(err: &LlmError) -> bool {
    matches!(err, LlmError::JsonParse { detail, .. } if detail == EMPTY_SSE_STREAM_ERROR)
}

pub(crate) fn parse_shell_command_args(raw: &str) -> Result<String, String> {
    serde_json::from_str::<ShellArgs<'_>>(raw)
        .map(|args| args.command.into_owned())
        .map_err(|err| err.to_string())
}

/// Serializes a [`ChatRequest`] into an OpenAI-compatible `/v1/chat/completions` JSON body.
///
/// # Errors
///
/// Returns [`LlmError::JsonParse`] if JSON serialization fails.
pub fn encode_chat_request(request: &ChatRequest, stream: bool) -> Result<String, LlmError> {
    let model = serde_json::to_string(&request.model).map_err(|e| serde_parse_err(&e))?;
    let msgs = request
        .messages
        .iter()
        .map(to_wire_message)
        .collect::<Result<Vec<_>, _>>()?;
    let msgs_json = serde_json::to_string(&msgs).map_err(|e| serde_parse_err(&e))?;
    let mut out = format!("{{\"model\":{model},\"messages\":{msgs_json},\"temperature\":");
    let (whole, frac) = (
        request.temperature_milli / 1000,
        request.temperature_milli % 1000,
    );
    if frac == 0 {
        let _ = write!(out, "{whole}");
    } else if frac.is_multiple_of(100) {
        let _ = write!(out, "{whole}.{}", frac / 100);
    } else if frac.is_multiple_of(10) {
        let _ = write!(out, "{whole}.{:02}", frac / 10);
    } else {
        let _ = write!(out, "{whole}.{frac:03}");
    }
    if let Some(max_tokens) = request.max_output_tokens {
        let _ = write!(out, ",\"max_tokens\":{max_tokens}");
    }
    if request.json_mode {
        out.push_str(",\"response_format\":{\"type\":\"json_object\"}");
    }
    if request.enable_shell_tool {
        out.push_str(",\"tools\":");
        out.push_str(SHELL_TOOLS_JSON);
    }
    if let Some(effort) = request.reasoning_effort {
        let _ = write!(out, ",\"reasoning_effort\":\"{}\"", effort.as_str());
    }
    if stream {
        out.push_str(",\"stream\":true,\"stream_options\":{\"include_usage\":true}");
    }
    out.push('}');
    Ok(out)
}

fn to_wire_message(msg: &ChatMessage) -> Result<WireOutMessage<'_>, LlmError> {
    let tool_calls = msg
        .tool_calls
        .iter()
        .map(|call| {
            let arguments = if let Some(raw) = &call.raw_arguments {
                Cow::Borrowed(raw.as_str())
            } else if call.name == SHELL_TOOL_NAME {
                Cow::Owned(encode_shell_args(&call.command)?)
            } else if call.command.is_empty() {
                Cow::Borrowed("{}")
            } else {
                Cow::Owned(encode_shell_args(&call.command)?)
            };
            Ok(WireOutToolCall {
                id: &call.id,
                r#type: "function",
                function: WireOutFnCall {
                    name: &call.name,
                    arguments,
                },
            })
        })
        .collect::<Result<Vec<_>, LlmError>>()?;
    let omit_content =
        msg.role == ChatRole::Assistant && !msg.tool_calls.is_empty() && msg.content.is_empty();
    Ok(WireOutMessage {
        role: msg.role.as_str(),
        tool_call_id: (msg.role == ChatRole::Tool)
            .then_some(msg.tool_call_id.as_deref())
            .flatten(),
        content: (!omit_content).then_some(msg.content.as_str()),
        tool_calls,
    })
}

fn encode_shell_args(command: &str) -> Result<String, LlmError> {
    serde_json::to_string(&ShellArgs {
        command: Cow::Borrowed(command),
    })
    .map_err(|e| serde_parse_err(&e))
}

/// Decodes an OpenAI-compatible `/v1/chat/completions` JSON body into a [`ChatResponse`].
///
/// # Errors
///
/// Returns [`LlmError::ApiError`] if the payload carries an API `error` object without
/// completion choices, or [`LlmError::JsonParse`] if syntax or required fields are invalid.
pub fn decode_chat_response(raw: &str) -> Result<ChatResponse, LlmError> {
    let env: WireEnvelope = serde_json::from_str(raw).map_err(|e| serde_parse_err(&e))?;
    if let Some(err_val) = env.error
        && env.choices.is_none()
    {
        return Err(LlmError::ApiError {
            status_code: None,
            body: extract_api_error_message(&err_val),
        });
    }
    let message = env
        .choices
        .ok_or_else(|| LlmError::json_parse(0, "missing required field 'choices'"))?
        .into_iter()
        .next()
        .ok_or_else(|| LlmError::json_parse(0, "'choices' array must not be empty"))?
        .message
        .ok_or_else(|| LlmError::json_parse(0, "missing required field 'choices[0].message'"))?;
    let tool_calls = message
        .tool_calls
        .unwrap_or_default()
        .into_iter()
        .map(decode_wire_tool_call)
        .collect::<Result<Vec<_>, _>>()?;
    let content = match message.content {
        Some(text) => text,
        None if !tool_calls.is_empty() => String::new(),
        None => {
            return Err(LlmError::json_parse(
                0,
                "missing required field 'choices[0].message.content'",
            ));
        }
    };
    Ok(ChatResponse {
        content,
        tool_calls,
        usage: env
            .usage
            .map_or_else(TokenUsage::default, WireUsage::into_token_usage),
    })
}

fn decode_wire_tool_call(tc: WireToolDelta) -> Result<ToolCall, LlmError> {
    let id = tc
        .id
        .ok_or_else(|| LlmError::json_parse(0, "missing required field 'id'"))?;
    let func = tc
        .function
        .ok_or_else(|| LlmError::json_parse(0, "missing required field 'tool_calls[].function'"))?;
    let name = func
        .name
        .ok_or_else(|| LlmError::json_parse(0, "missing required field 'name'"))?;
    let args = func
        .arguments
        .ok_or_else(|| LlmError::json_parse(0, "missing required field 'arguments'"))?;
    build_tool_call(id, name, args)
}

/// Decodes a complete Server-Sent Events (`text/event-stream`) `/v1/chat/completions` body,
/// falling back to [`decode_chat_response`] for plain JSON objects.
///
/// # Errors
///
/// Returns [`LlmError::ApiError`] or [`LlmError::JsonParse`] on invalid streams or payloads.
pub fn decode_sse_chat_response(body: &str) -> Result<ChatResponse, LlmError> {
    let mut decoder = SseStreamDecoder::new(usize::MAX);
    for raw_line in body.lines() {
        decoder.push_line(raw_line)?;
    }
    decoder.finish()
}

fn build_tool_call(id: String, name: String, arguments_str: String) -> Result<ToolCall, LlmError> {
    if id.trim().is_empty() {
        return Err(LlmError::json_parse(0, "tool_call.id must not be empty"));
    }
    if name.trim().is_empty() {
        return Err(LlmError::json_parse(
            0,
            "tool_calls[].function.name must not be empty",
        ));
    }
    if name == SHELL_TOOL_NAME {
        match serde_json::from_str::<ShellArgs<'_>>(&arguments_str) {
            Ok(args) => Ok(ToolCall {
                id,
                name,
                command: args.command.into_owned(),
                raw_arguments: None,
            }),
            // Preserve malformed shell arguments so the agent loop can return a tool error and let the model self-correct.
            Err(_) => Ok(ToolCall {
                id,
                name,
                command: String::new(),
                raw_arguments: Some(arguments_str),
            }),
        }
    } else {
        Ok(ToolCall {
            id,
            name,
            command: String::new(),
            raw_arguments: Some(arguments_str),
        })
    }
}

fn extract_api_error_message(val: &Value) -> String {
    val.get("message")
        .and_then(Value::as_str)
        .or_else(|| val.as_str())
        .unwrap_or("provider returned an error payload")
        .to_owned()
}

fn serde_parse_err(err: &serde_json::Error) -> LlmError {
    LlmError::json_parse(0, err.to_string())
}

fn is_valid_json(input: &str) -> bool {
    serde_json::from_str::<IgnoredAny>(input).is_ok()
}

struct ScannedJsonCandidates<'a> {
    tagged_valid: Vec<&'a str>,
    other_valid: Vec<&'a str>,
    objects: Vec<&'a str>,
    json_fallback: Option<&'a str>,
    any_fallback: Option<&'a str>,
}

fn scan_json_candidates(trimmed: &str) -> ScannedJsonCandidates<'_> {
    let mut out = ScannedJsonCandidates {
        tagged_valid: Vec::new(),
        other_valid: Vec::new(),
        objects: Vec::new(),
        json_fallback: None,
        any_fallback: None,
    };
    let mut offset = 0;
    let mut open_fence: Option<(usize, usize, bool)> = None;
    while let Some(rest) = trimmed.get(offset..).filter(|s| !s.is_empty()) {
        let (raw_line, next_offset) = match rest.split_once('\n') {
            Some((line, _)) => (line, offset.saturating_add(line.len()).saturating_add(1)),
            None => (rest, trimmed.len()),
        };
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line).trim();
        let tick_count = line.bytes().take_while(|&b| b == b'`').count();
        if let Some((body_start, open_len, is_json_tag)) = open_fence {
            if tick_count >= open_len && line.len() == tick_count {
                let body = trimmed.get(body_start..offset).map_or("", str::trim);
                if !body.is_empty() {
                    if is_valid_json(body) {
                        if is_json_tag {
                            out.tagged_valid.push(body);
                        } else {
                            out.other_valid.push(body);
                        }
                    } else {
                        if is_json_tag {
                            out.json_fallback = Some(body);
                        }
                        out.any_fallback = Some(body);
                    }
                }
                open_fence = None;
            }
        } else if tick_count >= 3
            && let Some(tag_raw) = line.get(tick_count..)
            && !tag_raw.contains('`')
        {
            open_fence = Some((
                next_offset,
                tick_count,
                tag_raw.trim().eq_ignore_ascii_case("json"),
            ));
        }
        offset = next_offset;
    }

    let mut prev_end = 0_usize;
    let mut attempts = 0_usize;
    for (start, _) in trimmed.match_indices('{') {
        if start < prev_end {
            continue;
        }
        if attempts >= MAX_OBJECT_SCAN_ATTEMPTS {
            break;
        }
        attempts = attempts.saturating_add(1);
        if let Some(slice) = trimmed.get(start..) {
            let mut stream = serde_json::Deserializer::from_str(slice).into_iter::<IgnoredAny>();
            if matches!(stream.next(), Some(Ok(_)))
                && let Some(found) = slice.get(..stream.byte_offset())
            {
                out.objects.push(found);
                prev_end = start.saturating_add(stream.byte_offset());
            }
        }
    }
    out
}

/// Returns valid JSON candidates extracted from `raw` in preference order.
///
/// Tiers are the whole response, `json`-tagged fenced blocks, other fenced blocks, then top-level
/// objects, ordered newest-first within each tier so final revisions win while trailing examples are skipped.
#[must_use]
pub fn extract_json_candidates(raw: &str) -> Vec<&str> {
    let trimmed = raw.trim();
    if (trimmed.starts_with('{') || trimmed.starts_with('[')) && is_valid_json(trimmed) {
        return vec![trimmed];
    }
    let scanned = scan_json_candidates(trimmed);
    let mut candidates = Vec::with_capacity(
        scanned
            .tagged_valid
            .len()
            .saturating_add(scanned.other_valid.len())
            .saturating_add(scanned.objects.len()),
    );
    for slice in scanned
        .tagged_valid
        .into_iter()
        .rev()
        .chain(scanned.other_valid.into_iter().rev())
        .chain(scanned.objects.into_iter().rev())
    {
        if !candidates.contains(&slice) {
            candidates.push(slice);
        }
    }
    candidates
}

/// Extracts the JSON payload from a model response that may wrap JSON in a markdown
/// code fence (3+ backticks) or surround it with preamble or postamble prose.
#[must_use]
pub fn strip_json_code_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if (trimmed.starts_with('{') || trimmed.starts_with('[')) && is_valid_json(trimmed) {
        return trimmed;
    }
    let scanned = scan_json_candidates(trimmed);
    if let Some(found) = scanned
        .tagged_valid
        .last()
        .copied()
        .or_else(|| scanned.other_valid.last().copied())
    {
        return found;
    }
    scanned
        .objects
        .last()
        .copied()
        .or(scanned.json_fallback)
        .or(scanned.any_fallback)
        .unwrap_or(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn chat_request_serialization_and_temperature_formatting() -> TestResult {
        let req = ChatRequest {
            model: "qwen2.5-coder-32b".to_owned(),
            messages: vec![
                ChatMessage::system("Line 1\n\"quoted\"\\path\t\x08\x0c\x01"),
                ChatMessage::user("Inspect unicode: 日本語 🚀"),
            ],
            temperature_milli: 250,
            max_output_tokens: Some(1024),
            json_mode: true,
            enable_shell_tool: false,
            reasoning_effort: None,
        };
        let encoded = encode_chat_request(&req, false)?;
        let parsed: Value = serde_json::from_str(&encoded)?;
        assert_eq!(
            parsed.pointer("/model").and_then(Value::as_str),
            Some("qwen2.5-coder-32b")
        );
        assert!(encoded.contains("\"temperature\":0.25"));
        assert!(encoded.contains("\"max_tokens\":1024"));
        assert!(encoded.contains("\"response_format\":{\"type\":\"json_object\"}"));
        assert!(parsed.get("tools").is_none());
        assert_eq!(
            parsed
                .pointer("/messages/0/content")
                .and_then(Value::as_str),
            Some("Line 1\n\"quoted\"\\path\t\u{0008}\u{000C}\u{0001}")
        );
        assert_eq!(
            parsed
                .pointer("/messages/1/content")
                .and_then(Value::as_str),
            Some("Inspect unicode: 日本語 🚀")
        );
        assert!(parsed.get("reasoning_effort").is_none());
        Ok(())
    }

    #[test]
    fn encode_chat_request_emits_reasoning_effort_only_when_some() -> TestResult {
        use crate::client::ReasoningEffort;

        let mut req = ChatRequest {
            model: "qwen4-35b-a3b".to_owned(),
            messages: vec![ChatMessage::user("review diff")],
            temperature_milli: 0,
            max_output_tokens: None,
            json_mode: false,
            enable_shell_tool: false,
            reasoning_effort: None,
        };
        let without = encode_chat_request(&req, false)?;
        assert!(!without.contains("reasoning_effort"));

        for (effort, expected) in [
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::XHigh, "xhigh"),
        ] {
            req.reasoning_effort = Some(effort);
            let encoded = encode_chat_request(&req, false)?;
            assert!(encoded.contains(&format!(",\"reasoning_effort\":\"{expected}\"")));
            let parsed: Value = serde_json::from_str(&encoded)?;
            assert_eq!(
                parsed.pointer("/reasoning_effort").and_then(Value::as_str),
                Some(expected)
            );
        }
        Ok(())
    }

    #[test]
    fn encode_chat_request_with_shell_tool_and_tool_messages_round_trips() -> TestResult {
        let call = ToolCall {
            id: "call_abc_1".to_owned(),
            name: "shell".to_owned(),
            command: "rg -n \"token\" src/auth.rs".to_owned(),
            raw_arguments: None,
        };
        let req = ChatRequest {
            model: "qwen2.5-coder-32b".to_owned(),
            messages: vec![
                ChatMessage::system("shared prefix"),
                ChatMessage::user("audit src/auth.rs"),
                ChatMessage::assistant_tool_calls(None, vec![call.clone()]),
                ChatMessage::tool_result("call_abc_1", "exit_code: 0\nstdout:\n12: token"),
            ],
            temperature_milli: 0,
            max_output_tokens: Some(2048),
            json_mode: false,
            enable_shell_tool: true,
            reasoning_effort: None,
        };
        req.validate()?;

        let encoded = encode_chat_request(&req, false)?;
        let parsed: Value = serde_json::from_str(&encoded)?;
        assert!(encoded.contains(SHELL_TOOLS_JSON));
        assert_eq!(
            parsed.pointer("/tools/0/type").and_then(Value::as_str),
            Some("function")
        );
        assert_eq!(
            parsed
                .pointer("/tools/0/function/name")
                .and_then(Value::as_str),
            Some("shell")
        );
        assert_eq!(
            parsed
                .pointer("/tools/0/function/description")
                .and_then(Value::as_str),
            Some(
                "Run a read-only shell command in the repository. Do not modify files or access the network."
            )
        );
        assert_eq!(
            parsed
                .pointer("/tools/0/function/parameters/required/0")
                .and_then(Value::as_str),
            Some("command")
        );

        let msgs = parsed
            .get("messages")
            .and_then(Value::as_array)
            .ok_or("missing messages")?;
        assert_eq!(msgs.len(), 4);
        assert_eq!(
            parsed.pointer("/messages/2/role").and_then(Value::as_str),
            Some("assistant")
        );
        assert!(
            parsed
                .pointer("/messages/2/content")
                .is_some_and(Value::is_null)
        );
        let tc_val = parsed
            .pointer("/messages/2/tool_calls")
            .cloned()
            .ok_or("missing tool_calls")?;
        let decoded_wire: Vec<WireToolDelta> = serde_json::from_value(tc_val)?;
        let decoded_calls = decoded_wire
            .into_iter()
            .map(decode_wire_tool_call)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(decoded_calls, vec![call]);

        assert_eq!(
            parsed.pointer("/messages/3/role").and_then(Value::as_str),
            Some("tool")
        );
        assert_eq!(
            parsed
                .pointer("/messages/3/tool_call_id")
                .and_then(Value::as_str),
            Some("call_abc_1")
        );
        assert_eq!(
            parsed
                .pointer("/messages/3/content")
                .and_then(Value::as_str),
            Some("exit_code: 0\nstdout:\n12: token")
        );
        Ok(())
    }

    #[test]
    fn decode_chat_response_parses_native_openai_tool_calls() -> TestResult {
        let raw = r#"{
            "id": "chatcmpl-123",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {
                                "id": "call_shell_01",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": "{\"command\": \"git diff --stat && sed -n '1,20p' src/lib.rs\"}"
                                }
                            },
                            {
                                "id": "call_shell_02",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": "{\"command\":\"ls -la\"}"
                                }
                            }
                        ]
                    },
                    "finish_reason": "tool_calls"
                }
            ],
            "usage": {
                "prompt_tokens": 4096,
                "completion_tokens": 64,
                "prompt_tokens_details": {
                    "cached_tokens": 3900
                }
            }
        }"#;

        let decoded = decode_chat_response(raw)?;
        assert_eq!(decoded.content, "");
        assert_eq!(
            decoded.tool_calls,
            vec![
                ToolCall {
                    id: "call_shell_01".to_owned(),
                    name: "shell".to_owned(),
                    command: "git diff --stat && sed -n '1,20p' src/lib.rs".to_owned(),
                    raw_arguments: None,
                },
                ToolCall {
                    id: "call_shell_02".to_owned(),
                    name: "shell".to_owned(),
                    command: "ls -la".to_owned(),
                    raw_arguments: None,
                },
            ]
        );
        assert_eq!(
            decoded.usage,
            TokenUsage {
                input_tokens: 4096,
                output_tokens: 64,
                cached_input_tokens: 3900,
            }
        );

        let bad_args = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_bad",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": "{\"wrong_key\": \"ls\"}"
                        }
                    }]
                }
            }]
        }"#;
        let bad_decoded = decode_chat_response(bad_args)?;
        assert_eq!(
            bad_decoded.tool_calls,
            vec![ToolCall {
                id: "call_bad".to_owned(),
                name: "shell".to_owned(),
                command: String::new(),
                raw_arguments: Some("{\"wrong_key\": \"ls\"}".to_owned()),
            }]
        );
        Ok(())
    }

    #[test]
    fn non_shell_tool_call_preserves_raw_arguments_for_recovery() -> TestResult {
        let raw = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_read_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"src/lib.rs\"}"
                        }
                    }]
                }
            }]
        }"#;

        let decoded = decode_chat_response(raw)?;
        assert_eq!(
            decoded.tool_calls,
            vec![ToolCall {
                id: "call_read_1".to_owned(),
                name: "read_file".to_owned(),
                command: String::new(),
                raw_arguments: Some("{\"path\":\"src/lib.rs\"}".to_owned()),
            }]
        );

        let req = ChatRequest {
            model: "qwen2.5-coder-32b".to_owned(),
            messages: vec![
                ChatMessage::system("sys"),
                ChatMessage::assistant_tool_calls(None, decoded.tool_calls.clone()),
                ChatMessage::tool_result(
                    "call_read_1",
                    "Error: unsupported tool 'read_file'; only 'shell' is available.",
                ),
            ],
            temperature_milli: 0,
            max_output_tokens: None,
            json_mode: false,
            enable_shell_tool: true,
            reasoning_effort: None,
        };
        let encoded = encode_chat_request(&req, false)?;
        let parsed: Value = serde_json::from_str(&encoded)?;
        let tc_val = parsed
            .pointer("/messages/1/tool_calls")
            .cloned()
            .ok_or("missing tool_calls")?;
        let decoded_wire: Vec<WireToolDelta> = serde_json::from_value(tc_val)?;
        let round_tripped = decoded_wire
            .into_iter()
            .map(decode_wire_tool_call)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(round_tripped, decoded.tool_calls);
        Ok(())
    }

    #[test]
    fn chat_response_decodes_usage_and_unicode_surrogates() -> TestResult {
        let raw = r#"{
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "OK \u0041 \uD83D\uDE80 \u65E5\u672C\u8A9E \/ \\ \" \b \f \n \r \t"
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 2048,
                "completion_tokens": 128,
                "prompt_tokens_details": {
                    "cached_tokens": 1920
                }
            }
        }"#;
        let decoded = decode_chat_response(raw)?;
        assert_eq!(
            decoded.content,
            "OK A 🚀 日本語 / \\ \" \u{0008} \u{000C} \n \r \t"
        );
        assert_eq!(decoded.tool_calls, Vec::new());
        assert_eq!(
            decoded.usage,
            TokenUsage {
                input_tokens: 2048,
                output_tokens: 128,
                cached_input_tokens: 1920,
            }
        );
        Ok(())
    }

    #[test]
    fn rejects_malformed_json_and_bad_escapes() {
        let bad_cases = [
            "",
            "{",
            "{\"choices\": []}",
            "{\"choices\": [{\"message\": {\"content\": \"ok\"}}]} trailing",
            "{\"choices\": [{\"message\": {\"content\": \"bad\nnewline\"}}]}",
            "{\"choices\": [{\"message\": {\"content\": \"\\x20\"}}]}",
            "{\"choices\": [{\"message\": {\"content\": \"\\uD83D\"}}]}",
            "{\"choices\": [{\"message\": {\"content\": \"\\uDE80\"}}]}",
            "{\"choices\": [{\"message\": {\"content\": \"\\uD83D\\u0041\"}}]}",
            "{\"choices\": [{\"message\": {\"content\": \"\\u+041\"}}]}",
            "{\"choices\": [{\"message\": {\"content\": \"\\u-041\"}}]}",
            "{\"choices\": [{\"message\": {\"content\": \"ok\"}},]}",
            "{\"choices\": [{\"message\": {\"content\": \"ok\"}}], \"usage\": {\"prompt_tokens\": 01}}",
            "{\"choices\": [{\"message\": {\"content\": \"ok\"}}], \"usage\": {\"prompt_tokens\": -5}}",
        ];
        for raw in bad_cases {
            assert!(
                decode_chat_response(raw).is_err(),
                "expected malformed JSON to be rejected: {raw}"
            );
        }
    }

    #[test]
    fn rejects_deeply_nested_json_without_stack_overflow() {
        let deeply_nested = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(decode_chat_response(&deeply_nested).is_err());
    }

    #[test]
    fn decodes_provider_error_object() {
        let err_json = r#"{"error":{"message":"rate limit exceeded","type":"rate_limit_error"}}"#;
        assert!(matches!(
            decode_chat_response(err_json),
            Err(LlmError::ApiError { body, .. }) if body == "rate limit exceeded"
        ));
    }

    #[test]
    fn strip_json_code_fence_and_bool_values_parse_cleanly() -> TestResult {
        let fenced = "```json\n{\"ok\":true,\"skip\":false}\n```";
        let parsed: Value = serde_json::from_str(strip_json_code_fence(fenced))?;
        assert_eq!(parsed.pointer("/ok").and_then(Value::as_bool), Some(true));
        assert_eq!(
            parsed.pointer("/skip").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(strip_json_code_fence("  {\"plain\":1}  "), "{\"plain\":1}");
        Ok(())
    }

    #[test]
    fn strip_json_code_fence_extracts_fenced_and_raw_json_with_prose() -> TestResult {
        let with_preamble = "Here are my findings:\n```json\n{\"notes\":[\"clean\"]}\n```\nDone.";
        let parsed: Value = serde_json::from_str(strip_json_code_fence(with_preamble))?;
        assert_eq!(
            parsed.pointer("/notes/0").and_then(Value::as_str),
            Some("clean")
        );

        let raw_with_prose = "Summary (see fn foo() { bar }):\n{\"notes\":[\"raw\"]}\nAll set.";
        let raw_parsed: Value = serde_json::from_str(strip_json_code_fence(raw_with_prose))?;
        assert_eq!(
            raw_parsed.pointer("/notes/0").and_then(Value::as_str),
            Some("raw")
        );

        let inline_backticks = "{\"notes\":[\"```rs fn ok() {} ```\"]}";
        let inline_parsed: Value = serde_json::from_str(strip_json_code_fence(inline_backticks))?;
        assert_eq!(
            inline_parsed.pointer("/notes/0").and_then(Value::as_str),
            Some("```rs fn ok() {} ```")
        );

        // 4-backtick fence containing inner 3-backtick code examples.
        let four_ticks = "Analysis:\n````json\n{\"notes\":[\"```rs\\nfn x() {}\\n```\"]}\n````\n";
        let four_parsed: Value = serde_json::from_str(strip_json_code_fence(four_ticks))?;
        assert_eq!(
            four_parsed.pointer("/notes/0").and_then(Value::as_str),
            Some("```rs\nfn x() {}\n```")
        );

        // Prefer the last valid JSON block/object when preamble prose contains an inline JSON snippet.
        let preamble_snippet =
            "Checked {\"probe\":true} earlier.\nFinal output:\n{\"findings\":[{\"id\":1}]}\n";
        let last_obj: Value = serde_json::from_str(strip_json_code_fence(preamble_snippet))?;
        assert_eq!(
            last_obj.pointer("/findings/0/id").and_then(Value::as_u64),
            Some(1)
        );

        let multi_fence =
            "First:\n```json\n{\"draft\":1}\n```\nFinal:\n```json\n{\"final\":2}\n```";
        let last_fence: Value = serde_json::from_str(strip_json_code_fence(multi_fence))?;
        assert_eq!(
            last_fence.pointer("/final").and_then(Value::as_u64),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn extract_json_candidates_prefers_last_matching_block_and_skips_trailing_example() {
        #[derive(serde::Deserialize, Debug, PartialEq, Eq)]
        struct ReviewOutput {
            findings: Vec<String>,
        }

        let pick_matching = |raw: &str| -> Option<ReviewOutput> {
            extract_json_candidates(raw)
                .into_iter()
                .find_map(|c| serde_json::from_str::<ReviewOutput>(c).ok())
        };

        // Draft matching block followed by a revised matching block must select the LAST block.
        let draft_then_final = "\
Draft:
```json
{\"findings\":[\"draft-bug\"]}
```
Revised final output:
```json
{\"findings\":[\"final-bug\"]}
```";
        assert_eq!(
            pick_matching(draft_then_final),
            Some(ReviewOutput {
                findings: vec!["final-bug".to_owned()],
            })
        );

        // Matching block followed by a trailing non-matching example skips the trailing example.
        let matching_then_example = "\
Review output:
```json
{\"findings\":[\"real-bug\"]}
```
Example config:
```json
{\"port\":8080}
```";
        assert_eq!(
            pick_matching(matching_then_example),
            Some(ReviewOutput {
                findings: vec!["real-bug".to_owned()],
            })
        );
    }

    #[test]
    fn encode_chat_request_streaming_emits_stream_and_include_usage() -> TestResult {
        let req = ChatRequest {
            model: "qwen3-coder".to_owned(),
            messages: vec![ChatMessage::user("hello")],
            temperature_milli: 0,
            max_output_tokens: Some(512),
            json_mode: true,
            enable_shell_tool: false,
            reasoning_effort: None,
        };
        let encoded = encode_chat_request(&req, true)?;
        assert!(encoded.contains(",\"stream\":true,\"stream_options\":{\"include_usage\":true}"));
        let parsed: Value = serde_json::from_str(&encoded)?;
        assert_eq!(
            parsed.pointer("/stream").and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            parsed
                .pointer("/stream_options/include_usage")
                .and_then(Value::as_bool),
            Some(true)
        );
        Ok(())
    }

    #[test]
    fn decode_sse_chat_response_assembles_text_and_usage_with_keepalives() -> TestResult {
        let sse = "\
: keepalive comment

data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null}}]}

data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"findings\\\":\"}}]}
: proxy heartbeat
data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[]}\"}}]}

data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}
data: {\"id\":\"chatcmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":8192,\"completion_tokens\":42,\"prompt_tokens_details\":{\"cached_tokens\":7680}}}
data: [DONE]
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ignored-after-done\"}}]}
";

        let decoded = decode_sse_chat_response(sse)?;
        assert_eq!(decoded.content, "{\"findings\":[]}");
        assert_eq!(decoded.tool_calls, Vec::new());
        assert_eq!(
            decoded.usage,
            TokenUsage {
                input_tokens: 8192,
                output_tokens: 42,
                cached_input_tokens: 7680,
            }
        );
        Ok(())
    }

    #[test]
    fn decode_sse_chat_response_assembles_multi_chunk_parallel_tool_calls() -> TestResult {
        let sse = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"type\":\"function\",\"function\":{\"name\":\"shell\",\"arguments\":\"{\\\"comm\"}}]}}]}
data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"shell\",\"arguments\":\"{\\\"command\\\":\"}}]}}]}
data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"and\\\":\\\"git \"}}]}}]}
data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"ls -la\\\"}\"}}]}}]}
data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"status\\\"}\"}}]}}]}
data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":2,\"id\":\"call_2\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]}}]}
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1024,\"completion_tokens\":33,\"prompt_tokens_details\":{\"cached_tokens\":900}}}
data: [DONE]
";

        let decoded = decode_sse_chat_response(sse)?;
        assert_eq!(decoded.content, "");
        assert_eq!(
            decoded.tool_calls,
            vec![
                ToolCall {
                    id: "call_0".to_owned(),
                    name: "shell".to_owned(),
                    command: "git status".to_owned(),
                    raw_arguments: None,
                },
                ToolCall {
                    id: "call_1".to_owned(),
                    name: "shell".to_owned(),
                    command: "ls -la".to_owned(),
                    raw_arguments: None,
                },
                ToolCall {
                    id: "call_2".to_owned(),
                    name: "read_file".to_owned(),
                    command: String::new(),
                    raw_arguments: Some("{\"path\":\"a.rs\"}".to_owned()),
                },
            ]
        );
        assert_eq!(
            decoded.usage,
            TokenUsage {
                input_tokens: 1024,
                output_tokens: 33,
                cached_input_tokens: 900,
            }
        );
        Ok(())
    }

    #[test]
    fn decode_sse_chat_response_falls_back_to_plain_json_object() -> TestResult {
        let plain_json = r#"  {
            "choices": [{"message": {"role": "assistant", "content": "plain fallback"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 80}}
        }  "#;
        let decoded = decode_sse_chat_response(plain_json)?;
        assert_eq!(decoded.content, "plain fallback");
        assert_eq!(
            decoded.usage,
            TokenUsage {
                input_tokens: 100,
                output_tokens: 10,
                cached_input_tokens: 80,
            }
        );
        assert!(decode_sse_chat_response("").is_err());
        assert!(decode_sse_chat_response(": only comment\n\n").is_err());
        Ok(())
    }

    #[test]
    fn sse_stream_decoder_discards_large_reasoning_envelopes_under_tight_payload_cap() -> TestResult
    {
        let mut decoder = SseStreamDecoder::new(4 * 1024);
        let reasoning_frame = concat!(
            "data: {\"id\":\"chatcmpl-long-reason\",\"object\":\"chat.completion.chunk\",",
            "\"created\":1730000000,\"model\":\"Qwen4-35B-A3B\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"checking calls. \"",
            "},\"finish_reason\":null}]}"
        );
        let total_wire_bytes = reasoning_frame.len() * 27_000;
        assert!(total_wire_bytes > 5 * 1024 * 1024);
        for _ in 0..27_000 {
            decoder.push_line(reasoning_frame)?;
            decoder.push_line("")?;
        }
        decoder.push_line(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"findings\\\":[]}\"}}]}",
        )?;
        decoder.push_line(
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":16000,\"completion_tokens\":27005,\"prompt_tokens_details\":{\"cached_tokens\":14000}}}",
        )?;
        decoder.push_line("data: [DONE]")?;

        let response = decoder.finish()?;
        assert_eq!(response.content, "{\"findings\":[]}");
        assert_eq!(response.tool_calls, Vec::new());
        assert_eq!(
            response.usage,
            TokenUsage {
                input_tokens: 16_000,
                output_tokens: 27_005,
                cached_input_tokens: 14_000,
            }
        );

        let mut capped = SseStreamDecoder::new(16);
        let err = capped.push_line(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"0123456789abcdefX\"}}]}",
        );
        assert!(matches!(
            err,
            Err(LlmError::ResponseLimitExceeded { limit: 16 })
        ));
        Ok(())
    }

    #[test]
    fn sse_stream_decoder_aborts_runaway_reasoning_only_stream_and_allows_normal_reasoning()
    -> TestResult {
        let chunk_text = "x".repeat(1024);
        let reasoning_frame = format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{chunk_text}\"}}}}]}}"
        );

        let mut runaway = SseStreamDecoder::new(4 * 1024 * 1024);
        let mut aborted_err = None;
        for _ in 0..=(MAX_REASONING_ONLY_BYTES / chunk_text.len()) {
            if let Err(err) = runaway.push_line(&reasoning_frame) {
                aborted_err = Some(err);
                break;
            }
        }
        let err = aborted_err.ok_or("expected runaway reasoning-only stream to abort")?;
        assert!(
            is_empty_sse_stream_error(&err),
            "expected EMPTY_SSE_STREAM_ERROR, got: {err}"
        );
        assert!(runaway.is_reasoning_only());

        let mut normal = SseStreamDecoder::new(4 * 1024 * 1024);
        for _ in 0..16 {
            normal.push_line(&reasoning_frame)?;
        }
        assert!(normal.is_reasoning_only());
        normal.push_line(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"findings\\\":[]}\"}}]}",
        )?;
        assert!(!normal.is_reasoning_only());
        for _ in 0..=(MAX_REASONING_ONLY_BYTES / chunk_text.len()) {
            normal.push_line(&reasoning_frame)?;
        }
        normal.push_line("data: [DONE]")?;
        let response = normal.finish()?;
        assert_eq!(response.content, "{\"findings\":[]}");
        Ok(())
    }
}
