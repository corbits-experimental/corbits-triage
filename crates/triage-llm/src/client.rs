//! Typed LLM chat inference contract, native `OpenAI` tool calls, deterministic mock,
//! and synchronous OpenAI-compatible `ureq` HTTP client.

use std::collections::VecDeque;
use std::fmt;
#[cfg(feature = "native")]
use std::fs;
#[cfg(feature = "native")]
use std::io::{self, BufRead as _, Read as _};
#[cfg(feature = "native")]
use std::path::{Path, PathBuf};
#[cfg(feature = "native")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
#[cfg(feature = "native")]
use std::thread;
#[cfg(feature = "native")]
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(feature = "native")]
use ureq::tls::{Certificate, PemItem, RootCerts, TlsConfig, parse_pem};

use crate::error::LlmError;
#[cfg(feature = "native")]
use crate::json::{
    EMPTY_SSE_STREAM_ERROR, SseStreamDecoder, decode_chat_response, encode_chat_request,
    is_empty_sse_stream_error,
};

/// Default TCP/TLS connect timeout in seconds for [`OpenAiCompatClient`].
#[cfg(feature = "native")]
pub const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 15;
/// Default maximum response payload size in bytes (4 MiB) for [`OpenAiCompatClient`].
#[cfg(feature = "native")]
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum number of bounded retries on transient transport or HTTP errors.
#[cfg(feature = "native")]
pub const DEFAULT_MAX_RETRIES: u32 = 2;
/// Default request timeout in seconds for [`OpenAiCompatClient`].
#[cfg(feature = "native")]
pub const DEFAULT_TIMEOUT_SECS: u64 = 300;

#[cfg(feature = "native")]
const MAX_CA_CERT_BYTES: usize = 1024 * 1024;
#[cfg(feature = "native")]
const MAX_EMPTY_SSE_RETRIES: u32 = 1;
#[cfg(feature = "native")]
const MAX_ERROR_PREVIEW_BYTES: usize = 16 * 1024;
#[cfg(feature = "native")]
const MAX_RETRY_AFTER_SECS: u64 = 30;
#[cfg(feature = "native")]
const MAX_RETRY_JITTER_MS: u64 = 250;
#[cfg(feature = "native")]
const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;
const MAX_TEMPERATURE_MILLI: u16 = 2_000;
pub(crate) const SHELL_TOOL_NAME: &str = "shell";

#[cfg(feature = "native")]
static RETRY_JITTER_SEQ: AtomicU64 = AtomicU64::new(0);

/// Participant role for a single [`ChatMessage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Optional provider reasoning effort hint for OpenAI-compatible chat completions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// Parses a case-insensitive reasoning effort string (`low`, `medium`, `high`, or `xhigh`).
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if `raw` is not recognized.
    pub fn parse(raw: &str) -> Result<Self, LlmError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            _ => Err(LlmError::invalid_request(format!(
                "invalid reasoning_effort '{raw}'; expected low, medium, high, or xhigh"
            ))),
        }
    }
}

impl std::str::FromStr for ReasoningEffort {
    type Err = LlmError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse(raw)
    }
}

/// Typed `OpenAI` native function tool call for the single `shell` tool schema.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "native",
    derive(serde::Serialize, serde::Deserialize, corbits_core::Shaped)
)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub command: String,
    pub raw_arguments: Option<String>,
}

/// Single chat message in a [`ChatRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
    }

    #[must_use]
    pub fn assistant_tool_calls(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.unwrap_or_default(),
            tool_calls,
            tool_call_id: None,
        }
    }

    #[must_use]
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// Typed chat completion request dispatched through [`LlmClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature_milli: u16,
    pub max_output_tokens: Option<u32>,
    pub json_mode: bool,
    pub enable_shell_tool: bool,
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl ChatRequest {
    /// Validates request invariants before serialization or dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if any required field or tool invariant fails.
    pub fn validate(&self) -> Result<(), LlmError> {
        let bad = |msg: &str| Err(LlmError::invalid_request(msg));
        if self.model.trim().is_empty() {
            return bad("model must not be empty");
        }
        if self.messages.is_empty() {
            return bad("messages must contain at least one turn");
        }
        if self.temperature_milli > MAX_TEMPERATURE_MILLI {
            return bad("temperature_milli must be within 0..=2000");
        }
        if self.max_output_tokens == Some(0) {
            return bad("max_output_tokens must be None or >= 1");
        }
        for msg in &self.messages {
            let valid_id = msg
                .tool_call_id
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            if msg.role == ChatRole::Tool && !valid_id {
                return bad("tool message must have a non-empty tool_call_id");
            }
            if msg.role != ChatRole::Tool && msg.tool_call_id.is_some() {
                return bad("only tool messages may specify tool_call_id");
            }
            if !msg.tool_calls.is_empty() && msg.role != ChatRole::Assistant {
                return bad("only assistant messages may contain tool_calls");
            }
            for call in &msg.tool_calls {
                if call.id.trim().is_empty() {
                    return bad("tool_call.id must not be empty");
                }
                if call.name.trim().is_empty() {
                    return bad("tool_call.name must not be empty");
                }
            }
        }
        Ok(())
    }
}

/// Token accounting reported by a completion provider.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
}

/// Typed completion response returned by [`LlmClient::complete`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: TokenUsage,
}

/// Domain-neutral synchronous chat inference port consumed by L2 agentic plugins.
pub trait LlmClient: fmt::Debug + Send + Sync {
    /// Sends `request` to the configured LLM backend and returns the decoded response.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError`] if validation, transport, HTTP status, bounds, or decoding fails.
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError>;
}

#[derive(Debug)]
struct MockState {
    scripted: VecDeque<Result<ChatResponse, LlmError>>,
    recorded: Vec<ChatRequest>,
}

/// Deterministic scripted [`LlmClient`] for offline tests.
#[derive(Debug)]
pub struct MockLlmClient {
    state: Mutex<MockState>,
}

impl MockLlmClient {
    #[must_use]
    pub fn new(responses: Vec<ChatResponse>) -> Self {
        Self::from_results(responses.into_iter().map(Ok).collect())
    }

    #[must_use]
    pub fn from_results(results: Vec<Result<ChatResponse, LlmError>>) -> Self {
        Self {
            state: Mutex::new(MockState {
                scripted: results.into_iter().collect(),
                recorded: Vec::new(),
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, MockState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[must_use]
    pub fn recorded_requests(&self) -> Vec<ChatRequest> {
        self.lock().recorded.clone()
    }

    #[must_use]
    pub fn remaining_responses(&self) -> usize {
        self.lock().scripted.len()
    }
}

impl LlmClient for MockLlmClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        request.validate()?;
        let mut guard = self.lock();
        guard.recorded.push(request.clone());
        guard
            .scripted
            .pop_front()
            .unwrap_or(Err(LlmError::MockExhausted))
    }
}

#[cfg(feature = "native")]
struct AttemptError {
    error: LlmError,
    retry_cap: Option<u32>,
    retry_after: Option<Duration>,
}

#[cfg(feature = "native")]
impl AttemptError {
    const fn fatal(error: LlmError) -> Self {
        Self {
            error,
            retry_cap: Some(0),
            retry_after: None,
        }
    }
}

#[cfg(feature = "native")]
enum SseReadOutcome {
    Completed(SseStreamDecoder),
    DecoderError(LlmError),
    DeadlineExceeded { reasoning_only: bool },
}

/// Live synchronous OpenAI-compatible `/v1/chat/completions` client backed by `ureq`.
#[cfg(feature = "native")]
pub struct OpenAiCompatClient {
    endpoint_url: String,
    api_key: Option<String>,
    timeout_secs: u64,
    max_response_bytes: usize,
    ca_cert: Option<PathBuf>,
    ca_certs: Option<Vec<Certificate<'static>>>,
    stream: bool,
    max_retries: u32,
    agent: ureq::Agent,
}

#[cfg(feature = "native")]
impl fmt::Debug for OpenAiCompatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatClient")
            .field("endpoint_url", &self.endpoint_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout_secs", &self.timeout_secs)
            .field("max_response_bytes", &self.max_response_bytes)
            .field("ca_cert", &self.ca_cert)
            .field("stream", &self.stream)
            .field("max_retries", &self.max_retries)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "native")]
impl OpenAiCompatClient {
    /// Creates an [`OpenAiCompatClient`] after validating `base_url` and `api_key`.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidEndpoint`] or [`LlmError::InvalidRequest`] on invalid input.
    pub fn new(base_url: &str, api_key: Option<&str>) -> Result<Self, LlmError> {
        let endpoint_url = validate_and_normalize_base_url(base_url)?;
        let api_key = match api_key {
            Some(k) if !k.is_empty() => {
                if k.chars().any(char::is_control) {
                    return Err(LlmError::invalid_request(
                        "api_key must not contain control characters",
                    ));
                }
                Some(k.to_owned())
            }
            _ => None,
        };
        let agent = build_agent(&endpoint_url, DEFAULT_TIMEOUT_SECS, None);
        Ok(Self {
            endpoint_url,
            api_key,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            ca_cert: None,
            ca_certs: None,
            stream: true,
            max_retries: DEFAULT_MAX_RETRIES,
            agent,
        })
    }

    /// Configures a custom PEM CA certificate bundle for `https://` endpoints.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if the endpoint is not `https://`, `path` is
    /// invalid or unreadable, or the file contains no valid PEM certificates.
    pub fn with_ca_cert(mut self, path: impl Into<PathBuf>) -> Result<Self, LlmError> {
        let path = path.into();
        if !self.endpoint_url.starts_with("https://") {
            return Err(LlmError::invalid_request(
                "ca_cert requires an https:// endpoint URL",
            ));
        }
        let certs = load_ca_certs(&path)?;
        self.agent = build_agent(&self.endpoint_url, self.timeout_secs, Some(&certs));
        self.ca_cert = Some(path);
        self.ca_certs = Some(certs);
        Ok(self)
    }

    #[must_use]
    pub fn ca_cert(&self) -> Option<&Path> {
        self.ca_cert.as_deref()
    }

    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs.max(1);
        self.agent = build_agent(
            &self.endpoint_url,
            self.timeout_secs,
            self.ca_certs.as_deref(),
        );
        self
    }

    #[must_use]
    pub fn with_max_response_bytes(mut self, max_response_bytes: usize) -> Self {
        self.max_response_bytes = max_response_bytes.max(1);
        self
    }

    #[must_use]
    pub const fn with_streaming(mut self, enabled: bool) -> Self {
        self.stream = enabled;
        self
    }

    #[must_use]
    pub const fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    #[must_use]
    pub const fn is_streaming(&self) -> bool {
        self.stream
    }

    #[must_use]
    pub const fn max_retries(&self) -> u32 {
        self.max_retries
    }

    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    fn execute_once(&self, body: &str) -> Result<ChatResponse, AttemptError> {
        let mut req = self
            .agent
            .post(&self.endpoint_url)
            .header("Content-Type", "application/json");
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }
        let response = req
            .send(body)
            .map_err(|err| self.classify_transport_error(&err))?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            let retry_after = matches!(status, 429 | 503)
                .then(|| {
                    response
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(parse_retry_after_header)
                })
                .flatten();
            // Expected: if an error body disconnects mid-read, preserve the HTTP status code.
            let error_bytes =
                read_capped(response.into_body().into_reader(), MAX_ERROR_PREVIEW_BYTES)
                    .unwrap_or_default();
            let trimmed = String::from_utf8_lossy(&error_bytes).trim().to_owned();
            let body_text = if trimmed.is_empty() {
                format!("HTTP {status}")
            } else {
                trimmed
            };
            let err = LlmError::ApiError {
                status_code: Some(status),
                body: body_text,
            };
            return Err(AttemptError {
                error: err,
                retry_cap: (!is_retryable_http_status(status)).then_some(0),
                retry_after,
            });
        }

        let reader = response.into_body().into_reader();
        if self.stream {
            self.read_streaming_response(reader)
        } else {
            self.read_buffered_response(reader)
        }
    }

    fn read_buffered_response<R: io::Read>(&self, reader: R) -> Result<ChatResponse, AttemptError> {
        let (bytes, exceeded) = read_bounded(reader, self.max_response_bytes)
            .map_err(|err| self.classify_transport_error(&ureq::Error::from(err)))?;
        if exceeded {
            return Err(AttemptError::fatal(LlmError::ResponseLimitExceeded {
                limit: self.max_response_bytes,
            }));
        }
        let raw = String::from_utf8(bytes).map_err(|_| {
            AttemptError::fatal(LlmError::json_parse(
                0,
                "LLM response body is not valid UTF-8",
            ))
        })?;
        decode_chat_response(&raw).map_err(AttemptError::fatal)
    }

    fn read_streaming_response<R: io::Read>(
        &self,
        reader: R,
    ) -> Result<ChatResponse, AttemptError> {
        let max_duration = Duration::from_secs(self.timeout_secs);
        match read_sse_stream_bounded(reader, self.max_response_bytes, max_duration) {
            Ok(SseReadOutcome::Completed(decoder)) => finish_sse_decoder(decoder),
            Ok(SseReadOutcome::DecoderError(err)) => Err(classify_sse_decode_error(err)),
            Ok(SseReadOutcome::DeadlineExceeded { reasoning_only }) => {
                if reasoning_only {
                    Err(classify_sse_decode_error(LlmError::json_parse(
                        0,
                        EMPTY_SSE_STREAM_ERROR,
                    )))
                } else {
                    Err(AttemptError {
                        error: LlmError::Transport {
                            context: format!("POST {}", self.endpoint_url),
                            detail: format!(
                                "streaming response exceeded {}s wall-clock deadline",
                                self.timeout_secs
                            ),
                        },
                        retry_cap: None,
                        retry_after: None,
                    })
                }
            }
            Err((io_err, reasoning_only)) => {
                let ureq_err = ureq::Error::from(io_err);
                if reasoning_only && matches!(ureq_err, ureq::Error::Timeout(_)) {
                    return Err(classify_sse_decode_error(LlmError::json_parse(
                        0,
                        EMPTY_SSE_STREAM_ERROR,
                    )));
                }
                Err(self.classify_transport_error(&ureq_err))
            }
        }
    }

    fn classify_transport_error(&self, err: &ureq::Error) -> AttemptError {
        let llm_err = LlmError::Transport {
            context: format!("POST {}", self.endpoint_url),
            detail: err.to_string(),
        };
        AttemptError {
            error: llm_err,
            retry_cap: (!is_retryable_transport_error(err)).then_some(0),
            retry_after: None,
        }
    }
}

#[cfg(feature = "native")]
impl LlmClient for OpenAiCompatClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        request.validate()?;
        let body = encode_chat_request(request, self.stream)?;
        retry_with_backoff(self.max_retries, || self.execute_once(&body), thread::sleep)
    }
}

#[cfg(feature = "native")]
fn build_agent(
    endpoint_url: &str,
    timeout_secs: u64,
    ca_certs: Option<&[Certificate<'static>]>,
) -> ureq::Agent {
    let is_https = endpoint_url.starts_with("https://");
    let mut builder = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .timeout_connect(Some(Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS)))
        .http_status_as_error(false)
        .https_only(is_https)
        .max_redirects(0);
    if !is_https {
        // Explicit loopback endpoints must connect directly and bypass ambient HTTP proxies.
        builder = builder.proxy(None);
    }
    if let Some(certs) = ca_certs {
        let tls_config = TlsConfig::builder()
            .root_certs(RootCerts::new_with_certs(certs))
            .build();
        builder = builder.tls_config(tls_config);
    }
    builder.build().into()
}

#[cfg(feature = "native")]
fn classify_sse_decode_error(err: LlmError) -> AttemptError {
    let limit = if is_empty_sse_stream_error(&err) {
        MAX_EMPTY_SSE_RETRIES
    } else {
        0
    };
    AttemptError {
        error: err,
        retry_cap: Some(limit),
        retry_after: None,
    }
}

#[cfg(feature = "native")]
fn finish_sse_decoder(decoder: SseStreamDecoder) -> Result<ChatResponse, AttemptError> {
    decoder.finish().map_err(classify_sse_decode_error)
}

#[cfg(feature = "native")]
fn retry_with_backoff<F, S>(
    max_retries: u32,
    mut attempt_fn: F,
    mut sleep_fn: S,
) -> Result<ChatResponse, LlmError>
where
    F: FnMut() -> Result<ChatResponse, AttemptError>,
    S: FnMut(Duration),
{
    let mut attempt: u32 = 0;
    loop {
        match attempt_fn() {
            Ok(resp) => return Ok(resp),
            Err(AttemptError {
                error,
                retry_cap,
                retry_after,
            }) => {
                let effective = retry_cap.map_or(max_retries, |limit| max_retries.min(limit));
                if attempt < effective {
                    sleep_fn(retry_delay_with_jitter(attempt, retry_after));
                    attempt = attempt.saturating_add(1);
                    continue;
                }
                return Err(error);
            }
        }
    }
}

#[cfg(feature = "native")]
const fn is_retryable_http_status(status: u16) -> bool {
    matches!(status, 429 | 500..=599)
}

#[cfg(feature = "native")]
fn is_retryable_transport_error(err: &ureq::Error) -> bool {
    match err {
        ureq::Error::Timeout(_) | ureq::Error::BodyStalled => true,
        ureq::Error::Io(io_err) => matches!(
            io_err.kind(),
            io::ErrorKind::TimedOut
                | io::ErrorKind::ConnectionReset
                | io::ErrorKind::ConnectionAborted
                | io::ErrorKind::BrokenPipe
                | io::ErrorKind::UnexpectedEof
                | io::ErrorKind::Interrupted
                | io::ErrorKind::WouldBlock
        ),
        _ => false,
    }
}

#[cfg(feature = "native")]
const fn retry_backoff_duration(retry_attempt: u32) -> Duration {
    Duration::from_secs(if retry_attempt == 0 { 1 } else { 3 })
}

#[cfg(feature = "native")]
fn parse_retry_after_header(raw: &str) -> Option<Duration> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs = trimmed.parse::<u64>().ok()?;
    Some(Duration::from_secs(secs.min(MAX_RETRY_AFTER_SECS)))
}

#[cfg(feature = "native")]
fn retry_jitter_duration() -> Duration {
    let seq = RETRY_JITTER_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u64, |d| u64::from(d.subsec_nanos()));
    let mixed = nanos ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    Duration::from_millis(mixed % MAX_RETRY_JITTER_MS)
}

#[cfg(feature = "native")]
fn retry_delay_with_jitter(retry_attempt: u32, retry_after: Option<Duration>) -> Duration {
    let cap = Duration::from_secs(MAX_RETRY_AFTER_SECS);
    let base = retry_after.map_or_else(|| retry_backoff_duration(retry_attempt), |d| d.min(cap));
    base.saturating_add(retry_jitter_duration()).min(cap)
}

#[cfg(feature = "native")]
fn invalid_endpoint(raw: &str, reason: &'static str) -> LlmError {
    let (scheme, rest) = raw
        .split_once("://")
        .map_or((None, raw), |(s, r)| (Some(s), r));
    let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let redacted = rest.split_at_checked(auth_end).map_or_else(
        || "<redacted>".to_owned(),
        |(auth, suffix)| match auth.rsplit_once('@') {
            Some((_, host)) => scheme.map_or_else(
                || format!("<redacted>@{host}{suffix}"),
                |s| format!("{s}://<redacted>@{host}{suffix}"),
            ),
            None => raw.to_owned(),
        },
    );
    LlmError::invalid_endpoint(&redacted, reason)
}

#[cfg(feature = "native")]
fn validate_and_normalize_base_url(raw: &str) -> Result<String, LlmError> {
    let err = |reason: &'static str| Err(invalid_endpoint(raw, reason));
    if raw.is_empty() {
        return err("URL must not be empty");
    }
    if raw.chars().any(|c| {
        c.is_control() || c.is_whitespace() || matches!(c, '"' | '\\' | '?' | '#' | '{' | '}')
    }) {
        return err(
            "URL contains forbidden whitespace, control, quote, brace, query, or fragment characters",
        );
    }
    let trimmed = raw.trim_end_matches('/');
    let (is_https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return err("URL must use https:// or local http://127.0.0.1 / http://localhost");
    };
    let authority = rest.split_once('/').map_or(rest, |(a, _)| a);
    if authority.is_empty() {
        return err("URL host must not be empty");
    }
    if authority.contains('@') {
        return err("embedded userinfo credentials in URL are forbidden");
    }
    let (host, port_opt) = if let Some(after) = authority.strip_prefix('[') {
        let Some((h, rest_v6)) = after.split_once(']') else {
            return err("unterminated IPv6 host bracket");
        };
        let port =
            if rest_v6.is_empty() {
                None
            } else {
                Some(rest_v6.strip_prefix(':').ok_or_else(|| {
                    invalid_endpoint(raw, "unexpected characters after IPv6 host")
                })?)
            };
        (h, port)
    } else {
        authority
            .split_once(':')
            .map_or((authority, None), |(h, p)| (h, Some(p)))
    };
    if host.is_empty() {
        return err("URL host must not be empty");
    }
    if !authority.starts_with('[') && host.contains(':') {
        return err("invalid host syntax");
    }
    if let Some(p) = port_opt {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return err("invalid TCP port");
        }
        if p.parse::<u16>()
            .map_err(|_| invalid_endpoint(raw, "TCP port out of range"))?
            == 0
        {
            return err("TCP port must be >= 1");
        }
    }
    if !is_https && host != "127.0.0.1" && host != "localhost" {
        return err("plain http:// is allowed only for explicit 127.0.0.1 or localhost endpoints");
    }
    if trimmed.ends_with("/chat/completions") {
        Ok(trimmed.to_owned())
    } else if trimmed.ends_with("/v1") {
        Ok(format!("{trimmed}/chat/completions"))
    } else {
        Ok(format!("{trimmed}/v1/chat/completions"))
    }
}

#[cfg(feature = "native")]
fn validate_ca_cert_path(path: &Path) -> Result<(), LlmError> {
    let bad = |msg: String| Err(LlmError::invalid_request(msg));
    let Some(raw) = path.to_str() else {
        return bad("ca_cert path must be valid UTF-8".into());
    };
    if raw.trim().is_empty() {
        return bad("ca_cert path must not be empty".into());
    }
    if raw.chars().any(char::is_control) {
        return bad("ca_cert path must not contain control characters".into());
    }
    let meta = fs::metadata(path).map_err(|e| {
        LlmError::invalid_request(format!("ca_cert '{}' not accessible: {e}", path.display()))
    })?;
    if !meta.is_file() {
        return bad(format!(
            "ca_cert '{}' must point to a regular file",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(feature = "native")]
fn load_ca_certs(path: &Path) -> Result<Vec<Certificate<'static>>, LlmError> {
    validate_ca_cert_path(path)?;
    let file = fs::File::open(path).map_err(|e| {
        LlmError::invalid_request(format!("failed to open ca_cert '{}': {e}", path.display()))
    })?;
    let (pem_bytes, exceeded) = read_bounded(file, MAX_CA_CERT_BYTES).map_err(|e| {
        LlmError::invalid_request(format!("failed to read ca_cert '{}': {e}", path.display()))
    })?;
    if exceeded {
        return Err(LlmError::invalid_request(format!(
            "ca_cert '{}' exceeds {MAX_CA_CERT_BYTES} byte limit",
            path.display()
        )));
    }
    let mut certs = Vec::new();
    for item in parse_pem(&pem_bytes) {
        match item {
            Ok(PemItem::Certificate(cert)) => certs.push(cert),
            Ok(_) => {}
            Err(e) => {
                return Err(LlmError::invalid_request(format!(
                    "invalid PEM in ca_cert '{}': {e}",
                    path.display()
                )));
            }
        }
    }
    if certs.is_empty() {
        return Err(LlmError::invalid_request(format!(
            "ca_cert '{}' contains no PEM certificates",
            path.display()
        )));
    }
    Ok(certs)
}

#[cfg(feature = "native")]
fn read_capped<R: io::Read>(reader: R, limit: usize) -> io::Result<Vec<u8>> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX);
    let mut buf = Vec::new();
    reader.take(cap).read_to_end(&mut buf)?;
    Ok(buf)
}

#[cfg(feature = "native")]
fn read_bounded<R: io::Read>(reader: R, limit: usize) -> io::Result<(Vec<u8>, bool)> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut buf = Vec::new();
    reader.take(cap).read_to_end(&mut buf)?;
    let exceeded = buf.len() > limit;
    Ok((buf, exceeded))
}

#[cfg(feature = "native")]
fn read_sse_stream_bounded<R: io::Read>(
    reader: R,
    max_payload_bytes: usize,
    max_duration: Duration,
) -> Result<SseReadOutcome, (io::Error, bool)> {
    let started_at = Instant::now();
    let mut buf_reader = io::BufReader::new(reader);
    let mut line_buf = Vec::with_capacity(4096);
    let mut decoder = SseStreamDecoder::new(max_payload_bytes);
    let line_cap = u64::try_from(MAX_SSE_LINE_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);

    loop {
        if started_at.elapsed() >= max_duration {
            return Ok(SseReadOutcome::DeadlineExceeded {
                reasoning_only: decoder.is_reasoning_only(),
            });
        }
        line_buf.clear();
        let bytes_read = buf_reader
            .by_ref()
            .take(line_cap)
            .read_until(b'\n', &mut line_buf)
            .map_err(|err| (err, decoder.is_reasoning_only()))?;
        if bytes_read == 0 {
            return Ok(SseReadOutcome::Completed(decoder));
        }
        if line_buf.len() > MAX_SSE_LINE_BYTES {
            return Ok(SseReadOutcome::DecoderError(
                LlmError::ResponseLimitExceeded {
                    limit: MAX_SSE_LINE_BYTES,
                },
            ));
        }
        if line_buf.ends_with(b"\n") {
            line_buf.pop();
            if line_buf.ends_with(b"\r") {
                line_buf.pop();
            }
        }
        if started_at.elapsed() >= max_duration {
            return Ok(SseReadOutcome::DeadlineExceeded {
                reasoning_only: decoder.is_reasoning_only(),
            });
        }
        let Ok(line) = std::str::from_utf8(&line_buf) else {
            return Ok(SseReadOutcome::DecoderError(LlmError::json_parse(
                0,
                "LLM response body is not valid UTF-8",
            )));
        };
        if let Err(err) = decoder.push_line(line) {
            return Ok(SseReadOutcome::DecoderError(err));
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "native")]
    use std::io::Write as _;
    #[cfg(feature = "native")]
    use std::net::{TcpListener, TcpStream};
    #[cfg(feature = "native")]
    use std::sync::atomic::{AtomicU64, Ordering};
    #[cfg(feature = "native")]
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[cfg(feature = "native")]
    static TEST_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[cfg(feature = "native")]
    const TEST_SELF_SIGNED_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBJzCB2qADAgECAhRqKeDcVCxmEpJ7kWzNa8AX+MVnUDAFBgMrZXAwGjEYMBYG
A1UEAwwPZXhhbXBsZS5pbnZhbGlkMB4XDTI2MTIxMTIyNTQzOFoXDTM2MTIwODIy
NTQzOFowGjEYMBYGA1UEAwwPZXhhbXBsZS5pbnZhbGlkMCowBQYDK2VwAyEAnQxi
F2nLgbbt2UXKi3sOXVSN5YuUMAILpSvggVJZjU2jMjAwMB0GA1UdDgQWBBS+Vwx2
V9wp26cSktgYY5whe16RqTAPBgNVHRMBAf8EBTADAQH/MAUGAytlcANBAI54AEMb
CHBqYMRsXcHAb9YpBKLwApiE7p5bKpGZ2fsuQJj+Ce4yq9VzbEjNN640fTbDMgqy
LP0ZSu7s4eJwhQA=
-----END CERTIFICATE-----
";

    #[cfg(feature = "native")]
    struct TempFileGuard(PathBuf);

    #[cfg(feature = "native")]
    impl TempFileGuard {
        fn write(bytes: &[u8]) -> io::Result<Self> {
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let seq = TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("triage-llm-test-{pid}-{nanos}-{seq}.pem"));
            fs::write(&path, bytes)?;
            Ok(Self(path))
        }
    }

    #[cfg(feature = "native")]
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[cfg(feature = "native")]
    fn read_http_request(stream: &mut TcpStream) -> io::Result<String> {
        let mut reader = io::BufReader::new(stream);
        let mut raw = Vec::new();
        let mut content_length: usize = 0;
        loop {
            let mut line = String::new();
            let read = reader.read_line(&mut line)?;
            if read == 0 {
                break;
            }
            if let Some((name, val)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case("content-length")
            {
                content_length = val.trim().parse::<usize>().unwrap_or(0);
            }
            raw.extend_from_slice(line.as_bytes());
            if line == "\r\n" || line == "\n" {
                break;
            }
        }
        if content_length > 0 {
            let mut body = vec![0u8; content_length];
            reader.read_exact(&mut body)?;
            raw.extend_from_slice(&body);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    #[cfg(feature = "native")]
    fn spawn_scripted_http_server(
        responses: Vec<String>,
    ) -> io::Result<(String, thread::JoinHandle<io::Result<Vec<String>>>)> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let handle = thread::spawn(move || {
            let mut captured = Vec::with_capacity(responses.len());
            for response in responses {
                let (mut stream, _) = listener.accept()?;
                captured.push(read_http_request(&mut stream)?);
                stream.write_all(response.as_bytes())?;
                stream.flush()?;
            }
            Ok(captured)
        });
        Ok((format!("http://{addr}/v1"), handle))
    }

    #[cfg(feature = "native")]
    fn http_response(status_line: &str, content_type: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    #[cfg(feature = "native")]
    fn sample_request() -> ChatRequest {
        ChatRequest {
            model: "qwen4-35b-a3b".to_owned(),
            messages: vec![ChatMessage::user("hello")],
            temperature_milli: 0,
            max_output_tokens: Some(256),
            json_mode: false,
            enable_shell_tool: false,
            reasoning_effort: None,
        }
    }

    #[test]
    fn mock_llm_client_replays_responses_and_records_requests() -> TestResult {
        let mock = MockLlmClient::new(vec![
            ChatResponse {
                content: "{\"findings\":[]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage {
                    input_tokens: 1000,
                    output_tokens: 20,
                    cached_input_tokens: 920,
                },
            },
            ChatResponse {
                content: "{\"findings\":[],\"notes\":[\"second\"]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage {
                    input_tokens: 1000,
                    output_tokens: 25,
                    cached_input_tokens: 950,
                },
            },
        ]);

        let req1 = ChatRequest {
            model: "qwen2.5-coder".to_owned(),
            messages: vec![
                ChatMessage::system("shared prefix"),
                ChatMessage::user("check security"),
            ],
            temperature_milli: 0,
            max_output_tokens: Some(512),
            json_mode: true,
            enable_shell_tool: false,
            reasoning_effort: None,
        };
        let req2 = ChatRequest {
            model: "qwen2.5-coder".to_owned(),
            messages: vec![
                ChatMessage::system("shared prefix"),
                ChatMessage::user("check correctness"),
            ],
            temperature_milli: 100,
            max_output_tokens: None,
            json_mode: true,
            enable_shell_tool: false,
            reasoning_effort: None,
        };

        let r1 = mock.complete(&req1)?;
        assert_eq!(r1.usage.cached_input_tokens, 920);
        assert_eq!(mock.remaining_responses(), 1);

        let r2 = mock.complete(&req2)?;
        assert!(r2.content.contains("second"));
        assert_eq!(mock.remaining_responses(), 0);

        assert!(matches!(mock.complete(&req1), Err(LlmError::MockExhausted)));
        assert_eq!(mock.recorded_requests(), vec![req1.clone(), req2, req1]);
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn openai_compat_url_validation_accepts_https_and_explicit_loopback() -> TestResult {
        let cases = [
            (
                "https://api.openai.com",
                "https://api.openai.com/v1/chat/completions",
            ),
            (
                "https://api.openai.com/v1/",
                "https://api.openai.com/v1/chat/completions",
            ),
            (
                "https://llm.example.test:8443/v1/chat/completions",
                "https://llm.example.test:8443/v1/chat/completions",
            ),
            (
                "http://127.0.0.1:8000/v1",
                "http://127.0.0.1:8000/v1/chat/completions",
            ),
            (
                "http://localhost:11434",
                "http://localhost:11434/v1/chat/completions",
            ),
        ];
        for (input, expected) in cases {
            let client = OpenAiCompatClient::new(input, Some("sk-secret-test"))?;
            assert_eq!(client.endpoint_url(), expected);
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn openai_compat_url_validation_rejects_unsafe_urls() {
        let rejected = [
            "",
            "http://api.openai.com/v1",
            "http://127.0.0.1.example.invalid/v1",
            "http://localhost.example.invalid/v1",
            "http://localhost@example.invalid/v1",
            "https://user:pass@api.openai.com/v1",
            "https:///v1",
            "https://api.openai.com:0/v1",
            "https://api.openai.com:99999/v1",
            "file:///etc/passwd",
            "https://api.openai.com/v1\nheader = \"X-Inject: 1\"",
            "https://api.openai.com/v1?token=leak",
            "https://api.openai.com/{v1,v2}",
            "https://api.openai.com/v1}bad",
        ];
        for url in rejected {
            assert!(
                matches!(
                    OpenAiCompatClient::new(url, None),
                    Err(LlmError::InvalidEndpoint { .. })
                ),
                "expected URL to be rejected: {url}"
            );
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn rejected_userinfo_url_is_redacted_in_display_and_debug() -> TestResult {
        let cases = [
            "https://alice:top-secret-password@api.openai.com/v1",
            "https://alice:p@ss-secret@api.openai.com/v1",
            "https://alice:top-secret-password@api.openai.com/v1?q=1",
        ];
        for raw in cases {
            let err = OpenAiCompatClient::new(raw, None)
                .err()
                .ok_or("expected userinfo URL to fail")?;
            let display = err.to_string();
            let debug = format!("{err:?}");
            assert!(!display.contains("alice"), "display leaked user: {display}");
            assert!(
                !display.contains("secret"),
                "display leaked password: {display}"
            );
            assert!(!debug.contains("alice"), "debug leaked user: {debug}");
            assert!(!debug.contains("secret"), "debug leaked password: {debug}");
            assert!(display.contains("<redacted>@api.openai.com"));
            assert!(debug.contains("<redacted>@api.openai.com"));
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn openai_compat_debug_redacts_api_key_and_validates_request() -> TestResult {
        let secret = "sk-super-secret-key-12345";
        let client = OpenAiCompatClient::new("https://api.openai.com/v1", Some(secret))?
            .with_timeout_secs(45)
            .with_max_response_bytes(1024 * 1024);
        assert!(client.is_streaming());
        assert_eq!(client.max_retries(), DEFAULT_MAX_RETRIES);

        let debug_repr = format!("{client:?}");
        assert!(!debug_repr.contains(secret));
        assert!(debug_repr.contains("<redacted>"));

        assert!(matches!(
            OpenAiCompatClient::new("https://api.openai.com/v1", Some("sk-good\nurl = evil")),
            Err(LlmError::InvalidRequest { .. })
        ));

        let valid_req = ChatRequest {
            model: "qwen2.5-coder-32b".to_owned(),
            messages: vec![ChatMessage::user("hello")],
            temperature_milli: 0,
            max_output_tokens: Some(256),
            json_mode: true,
            enable_shell_tool: false,
            reasoning_effort: None,
        };
        valid_req.validate()?;
        let body = encode_chat_request(&valid_req, false)?;
        assert_eq!(
            body,
            "{\"model\":\"qwen2.5-coder-32b\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"temperature\":0,\"max_tokens\":256,\"response_format\":{\"type\":\"json_object\"}}"
        );

        let bad_temp = ChatRequest {
            temperature_milli: 2500,
            ..valid_req.clone()
        };
        assert!(matches!(
            bad_temp.validate(),
            Err(LlmError::InvalidRequest { .. })
        ));

        let bad_tool_msg = ChatRequest {
            messages: vec![ChatMessage::tool_result("   ", "output")],
            ..valid_req
        };
        assert!(matches!(
            bad_tool_msg.validate(),
            Err(LlmError::InvalidRequest { .. })
        ));
        Ok(())
    }

    #[test]
    fn reasoning_effort_parse_and_as_str_round_trip() -> TestResult {
        for (raw, expected, canonical) in [
            ("low", ReasoningEffort::Low, "low"),
            (" MEDIUM ", ReasoningEffort::Medium, "medium"),
            ("High", ReasoningEffort::High, "high"),
            (" xHigh ", ReasoningEffort::XHigh, "xhigh"),
        ] {
            let parsed = ReasoningEffort::parse(raw)?;
            assert_eq!(parsed, expected);
            assert_eq!(raw.parse::<ReasoningEffort>()?, expected);
            assert_eq!(parsed.as_str(), canonical);
        }
        for bad in ["", "   ", "adaptive", "max", "none"] {
            assert!(matches!(
                ReasoningEffort::parse(bad),
                Err(LlmError::InvalidRequest { .. })
            ));
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn ca_cert_validates_https_path_and_pem_contents() -> TestResult {
        let valid_pem = TempFileGuard::write(TEST_SELF_SIGNED_PEM.as_bytes())?;
        let cert_path = valid_pem.0.as_path();
        let cert_str = cert_path.to_str().ok_or("non-utf8 temp cert path")?;

        let client = OpenAiCompatClient::new("https://cluster.example.test:8443/v1", None)?
            .with_ca_cert(cert_path)?;
        assert_eq!(client.ca_cert(), Some(cert_path));

        let loopback_client = OpenAiCompatClient::new("http://127.0.0.1:8000/v1", None)?;
        assert!(matches!(
            loopback_client.with_ca_cert(cert_path),
            Err(LlmError::InvalidRequest { .. })
        ));

        let truncated_pem = TempFileGuard::write(b"-----BEGIN CERTIFICATE-----\n")?;
        let empty_pem = TempFileGuard::write(b"not a certificate\n")?;
        let missing = cert_path.with_extension("does-not-exist");
        for bad in [
            PathBuf::from(""),
            PathBuf::from("   "),
            PathBuf::from(format!("{cert_str}\n")),
            PathBuf::from(format!("{cert_str}\0")),
            missing,
            std::env::temp_dir(),
            truncated_pem.0.clone(),
            empty_pem.0.clone(),
        ] {
            let tls_client = OpenAiCompatClient::new("https://cluster.example.test:8443/v1", None)?;
            assert!(
                matches!(
                    tls_client.with_ca_cert(&bad),
                    Err(LlmError::InvalidRequest { .. })
                ),
                "expected ca_cert to be rejected: {bad:?}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn retryability_classification_retries_only_transient_transport_and_http_errors() {
        for status in [429, 500, 502, 503, 504] {
            assert!(is_retryable_http_status(status));
        }
        for status in [400, 401, 403, 404, 422] {
            assert!(!is_retryable_http_status(status));
        }
        assert!(is_retryable_transport_error(&ureq::Error::Timeout(
            ureq::Timeout::Global
        )));
        assert!(is_retryable_transport_error(&ureq::Error::Io(
            io::Error::new(io::ErrorKind::ConnectionReset, "reset")
        )));
        assert!(is_retryable_transport_error(&ureq::Error::Io(
            io::Error::new(io::ErrorKind::UnexpectedEof, "eof")
        )));
        assert!(!is_retryable_transport_error(&ureq::Error::HostNotFound));
        assert!(!is_retryable_transport_error(&ureq::Error::Tls("cert")));
        assert!(!is_retryable_transport_error(&ureq::Error::Io(
            io::Error::new(io::ErrorKind::ConnectionRefused, "refused")
        )));

        assert_eq!(retry_backoff_duration(0), Duration::from_secs(1));
        assert_eq!(retry_backoff_duration(1), Duration::from_secs(3));
        assert_eq!(retry_backoff_duration(2), Duration::from_secs(3));
    }

    #[cfg(feature = "native")]
    #[test]
    fn empty_reasoning_only_sse_stream_is_retried_and_recovers() -> TestResult {
        let reasoning_only_sse = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}
data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Checking callers and invariants.\"}}]}
data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}
data: [DONE]
";
        let valid_sse = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"findings\\\":[]}\"}}]}
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":512,\"completion_tokens\":8,\"prompt_tokens_details\":{\"cached_tokens\":400}}}
data: [DONE]
";

        let decode_attempt = |payload: &str| -> Result<ChatResponse, AttemptError> {
            let mut decoder = SseStreamDecoder::new(DEFAULT_MAX_RESPONSE_BYTES);
            for line in payload.lines() {
                decoder.push_line(line).map_err(classify_sse_decode_error)?;
            }
            finish_sse_decoder(decoder)
        };

        let mut attempts: u32 = 0;
        let mut sleeps = Vec::new();
        let recovered = retry_with_backoff(
            DEFAULT_MAX_RETRIES,
            || {
                attempts = attempts.saturating_add(1);
                if attempts == 1 {
                    decode_attempt(reasoning_only_sse)
                } else {
                    decode_attempt(valid_sse)
                }
            },
            |delay| sleeps.push(delay),
        )?;
        assert_eq!(attempts, 2);
        assert_eq!(sleeps.len(), 1);
        let first_sleep = sleeps.first().copied().ok_or("missing sleep duration")?;
        assert!(
            first_sleep >= Duration::from_secs(1)
                && first_sleep < Duration::from_millis(1_000 + MAX_RETRY_JITTER_MS),
            "unexpected jittered backoff: {first_sleep:?}"
        );
        assert_eq!(recovered.content, "{\"findings\":[]}");
        assert_eq!(recovered.usage.cached_input_tokens, 400);

        let mut exhausted_attempts: u32 = 0;
        let exhausted = retry_with_backoff(
            5,
            || {
                exhausted_attempts = exhausted_attempts.saturating_add(1);
                decode_attempt(reasoning_only_sse)
            },
            |_| {},
        );
        assert_eq!(exhausted_attempts, 2);
        let exhausted_err = exhausted.err().ok_or("expected empty SSE error")?;
        assert!(is_empty_sse_stream_error(&exhausted_err));

        let mut zero_retry_attempts: u32 = 0;
        let zero_retry = retry_with_backoff(
            0,
            || {
                zero_retry_attempts = zero_retry_attempts.saturating_add(1);
                decode_attempt(reasoning_only_sse)
            },
            |_| {},
        );
        assert_eq!(zero_retry_attempts, 1);
        assert!(zero_retry.is_err());

        let outcome = read_sse_stream_bounded(
            reasoning_only_sse.as_bytes(),
            DEFAULT_MAX_RESPONSE_BYTES,
            Duration::ZERO,
        )
        .map_err(|(e, _)| e)?;
        assert!(matches!(outcome, SseReadOutcome::DeadlineExceeded { .. }));

        let mut fatal_attempts: u32 = 0;
        let fatal = retry_with_backoff(
            DEFAULT_MAX_RETRIES,
            || {
                fatal_attempts = fatal_attempts.saturating_add(1);
                decode_attempt("data: {not-json}\n")
            },
            |_| {},
        );
        assert_eq!(fatal_attempts, 1);
        assert!(matches!(fatal, Err(LlmError::JsonParse { .. })));
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn retry_after_header_is_bounded_and_jittered() -> TestResult {
        assert_eq!(parse_retry_after_header("5"), Some(Duration::from_secs(5)));
        assert_eq!(
            parse_retry_after_header("120"),
            Some(Duration::from_secs(MAX_RETRY_AFTER_SECS))
        );
        assert_eq!(parse_retry_after_header("invalid"), None);

        let mut ra_attempts: u32 = 0;
        let mut ra_sleeps = Vec::new();
        let _ = retry_with_backoff(
            2,
            || {
                ra_attempts = ra_attempts.saturating_add(1);
                if ra_attempts == 1 {
                    Err(AttemptError {
                        error: LlmError::ApiError {
                            status_code: Some(429),
                            body: "rate limited".to_owned(),
                        },
                        retry_cap: None,
                        retry_after: parse_retry_after_header("7"),
                    })
                } else {
                    Ok(ChatResponse {
                        content: "{\"ok\":true}".to_owned(),
                        tool_calls: Vec::new(),
                        usage: TokenUsage::default(),
                    })
                }
            },
            |delay| ra_sleeps.push(delay),
        )?;
        assert_eq!(ra_sleeps.len(), 1);
        let ra_delay = ra_sleeps
            .first()
            .copied()
            .ok_or("missing retry-after sleep")?;
        assert!(
            ra_delay >= Duration::from_secs(7)
                && ra_delay < Duration::from_millis(7_000 + MAX_RETRY_JITTER_MS),
            "unexpected Retry-After delay: {ra_delay:?}"
        );
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn loopback_streaming_sse_delivers_content_tool_calls_headers_and_usage() -> TestResult {
        let sse_body = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hello \"}}]}\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"shell\",\"arguments\":\"{\\\"command\\\":\\\"git status\\\"}\"}}]}}]}\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":320,\"completion_tokens\":14,\"prompt_tokens_details\":{\"cached_tokens\":256}}}\n\
data: [DONE]\n";
        let (base_url, server) = spawn_scripted_http_server(vec![http_response(
            "200 OK",
            "text/event-stream",
            sse_body,
        )])?;

        let client = OpenAiCompatClient::new(&base_url, Some("sk-loopback-secret"))?
            .with_timeout_secs(10)
            .with_max_retries(0);
        let resp = client.complete(&sample_request())?;

        assert_eq!(resp.content, "hello world");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(
            resp.tool_calls.first().map(|c| c.command.as_str()),
            Some("git status")
        );
        assert_eq!(resp.usage.input_tokens, 320);
        assert_eq!(resp.usage.output_tokens, 14);
        assert_eq!(resp.usage.cached_input_tokens, 256);

        let requests = server
            .join()
            .map_err(|_| io::Error::other("mock server thread panicked"))??;
        let req_text = requests.first().ok_or("missing captured HTTP request")?;
        assert!(req_text.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
        assert!(
            req_text
                .to_ascii_lowercase()
                .contains("content-type: application/json\r\n")
        );
        assert!(req_text.lines().any(|line| {
            line.split_once(':').is_some_and(|(name, val)| {
                name.trim().eq_ignore_ascii_case("authorization")
                    && val.trim() == "Bearer sk-loopback-secret"
            })
        }));
        assert!(req_text.contains("\"stream\":true"));
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn loopback_non_streaming_response_and_response_limit_enforcement() -> TestResult {
        let ok_json = "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"buffered-ok\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":3}}";
        let oversized_json = format!(
            "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}}}}]}}",
            "a".repeat(256)
        );
        let (base_url, server) = spawn_scripted_http_server(vec![
            http_response("200 OK", "application/json", ok_json),
            http_response("200 OK", "application/json", &oversized_json),
        ])?;

        let client = OpenAiCompatClient::new(&base_url, None)?
            .with_streaming(false)
            .with_timeout_secs(10)
            .with_max_retries(0);
        let resp = client.complete(&sample_request())?;
        assert_eq!(resp.content, "buffered-ok");
        assert_eq!(resp.usage.input_tokens, 10);

        let tight_client = client.with_max_response_bytes(64);
        let err = tight_client
            .complete(&sample_request())
            .err()
            .ok_or("expected response limit error")?;
        assert!(matches!(err, LlmError::ResponseLimitExceeded { limit: 64 }));

        let requests = server
            .join()
            .map_err(|_| io::Error::other("mock server thread panicked"))??;
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .first()
                .is_some_and(|raw| !raw.contains("\"stream\":true"))
        );
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn loopback_retries_on_503_and_empty_sse_and_bounds_error_body() -> TestResult {
        let valid_sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"}}]}\ndata: [DONE]\n";
        let reasoning_only_sse = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"thinking...\"}}]}\n\
data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\
data: [DONE]\n";
        let huge_400_body = "x".repeat(MAX_ERROR_PREVIEW_BYTES * 2);

        let (base_url, server) = spawn_scripted_http_server(vec![
            http_response("503 Service Unavailable", "text/plain", "overloaded"),
            http_response("200 OK", "text/event-stream", valid_sse),
            http_response("200 OK", "text/event-stream", reasoning_only_sse),
            http_response("200 OK", "text/event-stream", valid_sse),
            http_response("400 Bad Request", "text/plain", &huge_400_body),
        ])?;

        let client = OpenAiCompatClient::new(&base_url, None)?
            .with_timeout_secs(10)
            .with_max_retries(1);

        let after_503 = client.complete(&sample_request())?;
        assert_eq!(after_503.content, "recovered");

        let after_empty_sse = client.complete(&sample_request())?;
        assert_eq!(after_empty_sse.content, "recovered");

        let err = client
            .complete(&sample_request())
            .err()
            .ok_or("expected 400 ApiError")?;
        match err {
            LlmError::ApiError { status_code, body } => {
                assert_eq!(status_code, Some(400));
                assert_eq!(body.len(), MAX_ERROR_PREVIEW_BYTES);
            }
            other => return Err(format!("unexpected error variant: {other:?}").into()),
        }

        let requests = server
            .join()
            .map_err(|_| io::Error::other("mock server thread panicked"))??;
        assert_eq!(requests.len(), 5);
        Ok(())
    }
}
