//! Typed LLM chat inference contract, native `OpenAI` tool calls, deterministic mock,
//! and OpenAI-compatible `curl` HTTP client.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead as _, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::LlmError;
use crate::json::{
    EMPTY_SSE_STREAM_ERROR, SseStreamDecoder, decode_chat_response, encode_chat_request,
    is_empty_sse_stream_error,
};

/// Default request timeout in seconds for [`OpenAiCompatClient`].
pub const DEFAULT_TIMEOUT_SECS: u64 = 300;
/// Default maximum response payload size in bytes (4 MiB) for [`OpenAiCompatClient`].
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum number of bounded retries on transient transport or HTTP errors.
pub const DEFAULT_MAX_RETRIES: u32 = 2;

const CURL_HTTP_ERROR_EXIT: i32 = 22;
const CURL_STATUS_PREFIX: &str = "triage_http_status=";
const CURL_STATUS_WRITE_OUT: &str = "%{stderr}\ntriage_http_status=%{http_code}\n";
const MAX_EMPTY_SSE_RETRIES: u32 = 1;
const MAX_ERROR_PREVIEW_BYTES: usize = 16 * 1024;
const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;
const MAX_STDERR_BYTES: usize = 64 * 1024;
const MAX_TEMPERATURE_MILLI: u16 = 2_000;
const SHA256_BASE64_LEN: usize = 44;
pub(crate) const SHELL_TOOL_NAME: &str = "shell";

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

/// Typed `OpenAI` native function tool call for the single `shell` tool schema.
#[derive(Debug, Clone, PartialEq, Eq)]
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

/// Live OpenAI-compatible `/v1/chat/completions` client backed by `curl`.
pub struct OpenAiCompatClient {
    endpoint_url: String,
    api_key: Option<String>,
    timeout_secs: u64,
    max_response_bytes: usize,
    pinned_pubkey: Option<String>,
    ca_cert: Option<PathBuf>,
    stream: bool,
    max_retries: u32,
}

impl fmt::Debug for OpenAiCompatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatClient")
            .field("endpoint_url", &self.endpoint_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout_secs", &self.timeout_secs)
            .field("max_response_bytes", &self.max_response_bytes)
            .field("pinned_pubkey", &self.pinned_pubkey)
            .field("ca_cert", &self.ca_cert)
            .field("stream", &self.stream)
            .field("max_retries", &self.max_retries)
            .finish()
    }
}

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
        Ok(Self {
            endpoint_url,
            api_key,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            pinned_pubkey: None,
            ca_cert: None,
            stream: true,
            max_retries: DEFAULT_MAX_RETRIES,
        })
    }

    /// Configures a custom CA certificate bundle file (`--cacert`) for `https://` endpoints.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if the endpoint is not `https://` or `path` is invalid.
    pub fn with_ca_cert(mut self, path: impl Into<PathBuf>) -> Result<Self, LlmError> {
        let path = path.into();
        if !self.endpoint_url.starts_with("https://") {
            return Err(LlmError::invalid_request(
                "ca_cert requires an https:// endpoint URL",
            ));
        }
        validate_ca_cert_path(&path)?;
        self.ca_cert = Some(path);
        Ok(self)
    }

    /// Enables cryptographic SPKI TLS public-key pinning (`sha256//<base64>`) for `https://`.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if the endpoint is not `https://` or `pin` is invalid.
    pub fn with_pinned_pubkey(mut self, pin: impl Into<String>) -> Result<Self, LlmError> {
        let pin = pin.into();
        if !self.endpoint_url.starts_with("https://") {
            return Err(LlmError::invalid_request(
                "pinned_pubkey requires an https:// endpoint URL",
            ));
        }
        validate_spki_pin(&pin)?;
        self.pinned_pubkey = Some(pin);
        Ok(self)
    }

    #[must_use]
    pub fn ca_cert(&self) -> Option<&Path> {
        self.ca_cert.as_deref()
    }
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs.max(1);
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

    /// Validates `request` and serializes it to the `OpenAI` chat completion JSON body.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] or [`LlmError::JsonParse`] on invalid input.
    pub fn serialize_request_body(request: &ChatRequest) -> Result<String, LlmError> {
        request.validate()?;
        encode_chat_request(request, false)
    }

    /// Builds the stdin `--config -` payload so credentials never appear in process `argv`.
    #[must_use]
    pub fn build_curl_config(&self) -> String {
        let mut config = String::from("header = \"Content-Type: application/json\"\n");
        if let Some(key) = &self.api_key {
            config.push_str("header = \"Authorization: Bearer ");
            for ch in key.chars() {
                match ch {
                    '\\' => config.push_str("\\\\"),
                    '"' => config.push_str("\\\""),
                    other => config.push(other),
                }
            }
            config.push_str("\"\n");
        }
        config
    }

    /// Builds the non-sensitive `curl` CLI argument list referencing `request_file`.
    #[must_use]
    pub fn build_curl_args(&self, request_file: &Path) -> Vec<String> {
        let proto = if self.endpoint_url.starts_with("https://") {
            "=https"
        } else {
            "=http"
        };
        let mut args: Vec<String> = [
            "--disable",
            "--globoff",
            "--proto",
            proto,
            "--proto-redir",
            proto,
            "--max-redirs",
            "0",
            "--silent",
            "--show-error",
            "--fail-with-body",
            "--write-out",
            CURL_STATUS_WRITE_OUT,
            "--request",
            "POST",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        if self.stream {
            args.extend([
                "--no-buffer".into(),
                "--speed-limit".into(),
                "1".into(),
                "--speed-time".into(),
                self.timeout_secs.to_string(),
                "--max-time".into(),
                self.streaming_max_time_secs().to_string(),
            ]);
        } else {
            args.extend([
                "--max-time".into(),
                self.timeout_secs.to_string(),
                "--max-filesize".into(),
                self.max_response_bytes.to_string(),
            ]);
        }
        args.extend([
            "--config".into(),
            "-".into(),
            "--data-binary".into(),
            format!("@{}", request_file.display()),
        ]);
        if let Some(ca_cert) = &self.ca_cert {
            args.extend(["--cacert".into(), ca_cert.display().to_string()]);
        }
        if let Some(pin) = &self.pinned_pubkey {
            if self.ca_cert.is_none() {
                args.push("--insecure".into());
            }
            args.extend(["--pinnedpubkey".into(), pin.clone()]);
        }
        args.push(self.endpoint_url.clone());
        args
    }

    fn streaming_max_time_secs(&self) -> u64 {
        self.timeout_secs.max(DEFAULT_TIMEOUT_SECS)
    }

    fn execute_curl_once(
        &self,
        args: &[String],
        curl_config: &str,
    ) -> Result<ChatResponse, CurlAttemptError> {
        let mut spawned = Command::new("curl")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| CurlAttemptError::fatal(LlmError::io("failed to spawn curl", e)))?;
        let (Some(stdin_p), Some(stdout_p), Some(stderr_p)) = (
            spawned.stdin.take(),
            spawned.stdout.take(),
            spawned.stderr.take(),
        ) else {
            return Err(CurlAttemptError::fatal(LlmError::io(
                "missing curl stdio pipe",
                io::Error::other("pipe unavailable"),
            )));
        };
        let mut child = ChildGuard(Some(spawned));
        let (stdin_res, stdout_res, stderr_bytes) = thread::scope(|scope| {
            let stdin_h = scope.spawn(move || {
                let mut w = stdin_p;
                w.write_all(curl_config.as_bytes()).and_then(|()| w.flush())
            });
            let stderr_h = scope.spawn(move || {
                read_capped_and_drain(stderr_p, MAX_STDERR_BYTES).unwrap_or_default()
            });
            let stdout_res = if self.stream {
                let dur = Duration::from_secs(self.streaming_max_time_secs());
                read_sse_stream_bounded(stdout_p, self.max_response_bytes, dur)
                    .map(CurlStdoutResult::Streamed)
            } else {
                read_bounded(stdout_p, self.max_response_bytes)
                    .map(|(b, exceeded)| CurlStdoutResult::Buffered { bytes: b, exceeded })
            };
            let kill = match &stdout_res {
                Ok(CurlStdoutResult::Buffered { exceeded, .. }) => *exceeded,
                Ok(CurlStdoutResult::Streamed(out)) => out.result.is_err() || out.deadline_exceeded,
                Err(_) => true,
            };
            if kill {
                child.kill_now();
            }
            let s_in = stdin_h
                .join()
                .unwrap_or_else(|_| Err(io::Error::other("curl stdin thread panicked")));
            (s_in, stdout_res, stderr_h.join().unwrap_or_default())
        });
        let outcome = stdout_res
            .map_err(|e| CurlAttemptError::fatal(LlmError::io("failed reading curl stdout", e)))?;
        self.finalize_curl_outcome(outcome, &mut child, stdin_res, &stderr_bytes)
    }

    fn finalize_curl_outcome(
        &self,
        outcome: CurlStdoutResult,
        child: &mut ChildGuard,
        stdin_res: io::Result<()>,
        stderr_bytes: &[u8],
    ) -> Result<ChatResponse, CurlAttemptError> {
        let check_stdin = || {
            stdin_res.map_err(|e| {
                CurlAttemptError::fatal(LlmError::io("failed writing curl stdin config", e))
            })
        };
        match outcome {
            CurlStdoutResult::Buffered { bytes, exceeded } => {
                if exceeded {
                    return Err(CurlAttemptError::fatal(LlmError::ResponseLimitExceeded {
                        limit: self.max_response_bytes,
                    }));
                }
                let status = child.wait()?;
                if !status.success() {
                    return Err(self.classify_curl_failure(status, &bytes, stderr_bytes));
                }
                check_stdin()?;
                let raw = String::from_utf8(bytes).map_err(|_| {
                    CurlAttemptError::fatal(LlmError::json_parse(
                        0,
                        "LLM response body is not valid UTF-8",
                    ))
                })?;
                decode_chat_response(&raw).map_err(CurlAttemptError::fatal)
            }
            CurlStdoutResult::Streamed(out) => {
                if let Err(LlmError::ResponseLimitExceeded { limit }) = out.result {
                    let _ = child.wait();
                    return Err(CurlAttemptError::fatal(LlmError::ResponseLimitExceeded {
                        limit,
                    }));
                }
                let status = child.wait()?;
                if out.deadline_exceeded {
                    return match out.result {
                        Err(e) if is_empty_sse_stream_error(&e) => {
                            Err(classify_sse_decode_error(e))
                        }
                        _ => Err(CurlAttemptError(
                            LlmError::Transport {
                                context: format!("POST {}", self.endpoint_url),
                                detail: format!(
                                    "streaming response exceeded {}s wall-clock deadline",
                                    self.streaming_max_time_secs()
                                ),
                            },
                            None,
                        )),
                    };
                }
                if !status.success() {
                    let fail = self.classify_curl_failure(status, &out.error_preview, stderr_bytes);
                    if status.code() == Some(CURL_HTTP_ERROR_EXIT) || fail.is_retryable() {
                        return Err(fail);
                    }
                    return Err(out.result.err().map_or(fail, classify_sse_decode_error));
                }
                check_stdin()?;
                finish_sse_decoder(out.result.map_err(classify_sse_decode_error)?)
            }
        }
    }

    fn classify_curl_failure(
        &self,
        status: ExitStatus,
        stdout_bytes: &[u8],
        stderr_bytes: &[u8],
    ) -> CurlAttemptError {
        let stdout = String::from_utf8_lossy(stdout_bytes).trim().to_owned();
        let (http_status, stderr) = parse_curl_stderr_status(stderr_bytes);
        let code = status.code();
        let err = if code == Some(CURL_HTTP_ERROR_EXIT) {
            let body = if !stdout.is_empty() {
                stdout
            } else if !stderr.is_empty() {
                stderr
            } else {
                http_status.map_or_else(String::new, |c| format!("HTTP {c}"))
            };
            LlmError::ApiError {
                status_code: http_status,
                body,
            }
        } else {
            LlmError::Transport {
                context: format!("POST {}", self.endpoint_url),
                detail: if stderr.is_empty() {
                    format!("curl exited with status {code:?}")
                } else {
                    stderr
                },
            }
        };
        CurlAttemptError(
            err,
            (!is_retryable_curl_failure(code, http_status)).then_some(0),
        )
    }
}

impl LlmClient for OpenAiCompatClient {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        request.validate()?;
        let body = encode_chat_request(request, self.stream)?;
        let temp_file = TempRequestFile::create_with_body(body.as_bytes())?;
        let args = self.build_curl_args(&temp_file.0);
        let curl_config = self.build_curl_config();
        retry_with_backoff(
            self.max_retries,
            || self.execute_curl_once(&args, &curl_config),
            thread::sleep,
        )
    }
}

struct CurlAttemptError(LlmError, Option<u32>);

impl CurlAttemptError {
    const fn fatal(error: LlmError) -> Self {
        Self(error, Some(0))
    }
    const fn is_retryable(&self) -> bool {
        !matches!(self.1, Some(0))
    }
}

fn classify_sse_decode_error(err: LlmError) -> CurlAttemptError {
    let limit = if is_empty_sse_stream_error(&err) {
        MAX_EMPTY_SSE_RETRIES
    } else {
        0
    };
    CurlAttemptError(err, Some(limit))
}

fn finish_sse_decoder(decoder: SseStreamDecoder) -> Result<ChatResponse, CurlAttemptError> {
    decoder.finish().map_err(classify_sse_decode_error)
}

fn retry_with_backoff<F, S>(
    max_retries: u32,
    mut attempt_fn: F,
    mut sleep_fn: S,
) -> Result<ChatResponse, LlmError>
where
    F: FnMut() -> Result<ChatResponse, CurlAttemptError>,
    S: FnMut(Duration),
{
    let mut attempt: u32 = 0;
    loop {
        match attempt_fn() {
            Ok(resp) => return Ok(resp),
            Err(CurlAttemptError(err, cap)) => {
                let effective = cap.map_or(max_retries, |limit| max_retries.min(limit));
                if attempt < effective {
                    sleep_fn(retry_backoff_duration(attempt));
                    attempt = attempt.saturating_add(1);
                    continue;
                }
                return Err(err);
            }
        }
    }
}

#[must_use]
pub(crate) const fn is_retryable_curl_failure(
    exit_code: Option<i32>,
    http_status: Option<u16>,
) -> bool {
    match exit_code {
        Some(28 | 52 | 56) => true,
        Some(CURL_HTTP_ERROR_EXIT) => matches!(http_status, Some(429 | 502 | 503 | 504)),
        _ => false,
    }
}

const fn retry_backoff_duration(retry_attempt: u32) -> Duration {
    Duration::from_secs(if retry_attempt == 0 { 1 } else { 3 })
}

fn parse_curl_stderr_status(stderr_bytes: &[u8]) -> (Option<u16>, String) {
    let raw = String::from_utf8_lossy(stderr_bytes);
    let mut status_code = None;
    let mut cleaned = Vec::new();
    for line in raw.lines() {
        if let Some(code_str) = line.trim().strip_prefix(CURL_STATUS_PREFIX) {
            if let Ok(code) = code_str.trim().parse::<u16>()
                && code >= 100
            {
                status_code = Some(code);
            }
            continue;
        }
        cleaned.push(line);
    }
    (status_code, cleaned.join("\n").trim().to_owned())
}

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

fn validate_spki_pin(pin: &str) -> Result<(), LlmError> {
    let bad = |msg: &str| Err(LlmError::invalid_request(msg));
    let Some(digest) = pin.strip_prefix("sha256//") else {
        return bad("pinned_pubkey must start with 'sha256//'");
    };
    if digest.len() != SHA256_BASE64_LEN {
        return bad("pinned_pubkey digest must be a 44-character standard Base64 SHA-256 hash");
    }
    let Some((&b'=', body)) = digest.as_bytes().split_last() else {
        return bad("pinned_pubkey digest must end with '=' Base64 padding");
    };
    if !body
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/'))
    {
        return bad("pinned_pubkey digest contains invalid Base64 characters");
    }
    Ok(())
}

struct TempRequestFile(PathBuf);

impl TempRequestFile {
    fn create_with_body(body: &[u8]) -> Result<Self, LlmError> {
        let (dir, pid) = (std::env::temp_dir(), std::process::id());
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        for attempt in 0..16u32 {
            let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("triage-llm-req-{pid}-{nanos}-{seq}-{attempt}.json"));
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                opts.mode(0o600);
            }
            match opts.open(&path) {
                Ok(mut file) => {
                    let guard = Self(path);
                    file.write_all(body)
                        .and_then(|()| file.flush())
                        .map_err(|e| {
                            LlmError::io("failed writing temporary LLM request body", e)
                        })?;
                    return Ok(guard);
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => {
                    return Err(LlmError::io(
                        "failed creating temporary LLM request file",
                        e,
                    ));
                }
            }
        }
        Err(LlmError::io(
            "failed creating unique temporary LLM request file",
            io::Error::new(io::ErrorKind::AlreadyExists, "exhausted unique file names"),
        ))
    }
}

impl Drop for TempRequestFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn kill_now(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
        }
    }
    fn wait(&mut self) -> Result<ExitStatus, CurlAttemptError> {
        let child = self.0.as_mut().ok_or_else(|| {
            CurlAttemptError::fatal(LlmError::io(
                "failed waiting for curl process",
                io::Error::other("curl child already reaped"),
            ))
        })?;
        let status = child.wait().map_err(|e| {
            CurlAttemptError::fatal(LlmError::io("failed waiting for curl process", e))
        })?;
        self.0 = None;
        Ok(status)
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

enum CurlStdoutResult {
    Buffered { bytes: Vec<u8>, exceeded: bool },
    Streamed(SseReadOutcome),
}

struct SseReadOutcome {
    result: Result<SseStreamDecoder, LlmError>,
    error_preview: Vec<u8>,
    deadline_exceeded: bool,
}

fn read_bounded<R: io::Read>(reader: R, limit: usize) -> io::Result<(Vec<u8>, bool)> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut buf = Vec::new();
    reader.take(cap).read_to_end(&mut buf)?;
    let exceeded = buf.len() > limit;
    Ok((buf, exceeded))
}

fn read_sse_stream_bounded<R: io::Read>(
    reader: R,
    max_payload_bytes: usize,
    max_duration: Duration,
) -> io::Result<SseReadOutcome> {
    let started_at = Instant::now();
    let mut buf_reader = io::BufReader::new(reader);
    let mut line_buf = Vec::with_capacity(4096);
    let mut decoder = SseStreamDecoder::new(max_payload_bytes);
    let mut error_preview = Vec::new();
    let line_cap = u64::try_from(MAX_SSE_LINE_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let make = |result, error_preview, deadline_exceeded| {
        Ok(SseReadOutcome {
            result,
            error_preview,
            deadline_exceeded,
        })
    };
    let on_deadline = |dec: SseStreamDecoder, preview| {
        let res = if dec.is_reasoning_only() {
            Err(LlmError::json_parse(0, EMPTY_SSE_STREAM_ERROR))
        } else {
            Ok(dec)
        };
        make(res, preview, true)
    };

    loop {
        if started_at.elapsed() >= max_duration {
            return on_deadline(decoder, error_preview);
        }
        line_buf.clear();
        if buf_reader
            .by_ref()
            .take(line_cap)
            .read_until(b'\n', &mut line_buf)?
            == 0
        {
            return make(Ok(decoder), error_preview, false);
        }
        if line_buf.len() > MAX_SSE_LINE_BYTES {
            return make(
                Err(LlmError::ResponseLimitExceeded {
                    limit: MAX_SSE_LINE_BYTES,
                }),
                error_preview,
                false,
            );
        }
        if line_buf.ends_with(b"\n") {
            line_buf.pop();
            if line_buf.ends_with(b"\r") {
                line_buf.pop();
            }
        }
        if started_at.elapsed() >= max_duration {
            return on_deadline(decoder, error_preview);
        }
        if error_preview.len() < MAX_ERROR_PREVIEW_BYTES {
            if !error_preview.is_empty() {
                error_preview.push(b'\n');
            }
            let take = line_buf
                .len()
                .min(MAX_ERROR_PREVIEW_BYTES.saturating_sub(error_preview.len()));
            if let Some(prefix) = line_buf.get(..take) {
                error_preview.extend_from_slice(prefix);
            }
        }
        let Ok(line) = std::str::from_utf8(&line_buf) else {
            return make(
                Err(LlmError::json_parse(
                    0,
                    "LLM response body is not valid UTF-8",
                )),
                error_preview,
                false,
            );
        };
        if let Err(err) = decoder.push_line(line) {
            return make(Err(err), error_preview, false);
        }
    }
}

fn read_capped_and_drain<R: io::Read>(mut reader: R, limit: usize) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    reader
        .by_ref()
        .take(u64::try_from(limit).unwrap_or(u64::MAX))
        .read_to_end(&mut buf)?;
    let _ = io::copy(&mut reader, &mut io::sink());
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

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
                "https://qwen.internal:8443/v1/chat/completions",
                "https://qwen.internal:8443/v1/chat/completions",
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

    #[test]
    fn openai_compat_url_validation_rejects_unsafe_urls() {
        let rejected = [
            "",
            "http://api.openai.com/v1",
            "http://127.0.0.1.attacker.com/v1",
            "http://localhost.attacker.com/v1",
            "http://localhost@attacker.com/v1",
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

    #[test]
    fn openai_compat_never_leaks_api_key_in_argv_or_debug() -> TestResult {
        let secret = "sk-super-secret-key-12345";
        let client = OpenAiCompatClient::new("https://api.openai.com/v1", Some(secret))?
            .with_timeout_secs(45)
            .with_max_response_bytes(1024 * 1024);

        let debug_repr = format!("{client:?}");
        assert!(!debug_repr.contains(secret));
        assert!(debug_repr.contains("<redacted>"));

        let args = client.build_curl_args(Path::new("/tmp/req.json"));
        assert!(args.iter().all(|arg| !arg.contains(secret)));
        assert!(args.contains(&"--config".to_owned()));
        assert!(args.contains(&"--fail-with-body".to_owned()));
        assert!(args.contains(&"--max-time".to_owned()));
        assert!(!args.contains(&"--max-filesize".to_owned()));

        let config = client.build_curl_config();
        assert!(config.contains("header = \"Content-Type: application/json\""));
        assert!(config.contains("header = \"Authorization: Bearer sk-super-secret-key-12345\""));
        Ok(())
    }

    #[test]
    fn build_curl_args_hardens_config_globbing_redirects_and_protocols() -> TestResult {
        let https_client = OpenAiCompatClient::new("https://api.openai.com/v1", None)?;
        let https_args = https_client.build_curl_args(Path::new("/tmp/req.json"));
        assert_eq!(https_args.first().map(String::as_str), Some("--disable"));
        assert!(https_args.contains(&"--globoff".to_owned()));
        assert!(https_args.windows(2).any(|p| p == ["--max-redirs", "0"]));
        assert!(https_args.windows(2).any(|p| p == ["--proto", "=https"]));
        assert!(
            https_args
                .windows(2)
                .any(|p| p == ["--proto-redir", "=https"])
        );

        let loopback_client = OpenAiCompatClient::new("http://127.0.0.1:8000/v1", None)?;
        let loopback_args = loopback_client.build_curl_args(Path::new("/tmp/req.json"));
        assert_eq!(loopback_args.first().map(String::as_str), Some("--disable"));
        assert!(loopback_args.contains(&"--globoff".to_owned()));
        assert!(loopback_args.windows(2).any(|p| p == ["--max-redirs", "0"]));
        assert!(loopback_args.windows(2).any(|p| p == ["--proto", "=http"]));
        assert!(
            loopback_args
                .windows(2)
                .any(|p| p == ["--proto-redir", "=http"])
        );
        Ok(())
    }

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

    #[test]
    fn openai_compat_rejects_control_chars_in_api_key_and_validates_request() -> TestResult {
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
        let body = OpenAiCompatClient::serialize_request_body(&valid_req)?;
        assert_eq!(
            body,
            "{\"model\":\"qwen2.5-coder-32b\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"temperature\":0,\"max_tokens\":256,\"response_format\":{\"type\":\"json_object\"}}"
        );

        let bad_temp = ChatRequest {
            temperature_milli: 2500,
            ..valid_req.clone()
        };
        assert!(matches!(
            OpenAiCompatClient::serialize_request_body(&bad_temp),
            Err(LlmError::InvalidRequest { .. })
        ));

        let bad_tool_msg = ChatRequest {
            messages: vec![ChatMessage::tool_result("   ", "output")],
            ..valid_req
        };
        assert!(matches!(
            OpenAiCompatClient::serialize_request_body(&bad_tool_msg),
            Err(LlmError::InvalidRequest { .. })
        ));
        Ok(())
    }

    #[test]
    fn temp_request_file_is_private_and_cleaned_up_on_drop() -> TestResult {
        let path_copy;
        {
            let guard = TempRequestFile::create_with_body(b"{\"hello\":\"world\"}")?;
            path_copy = guard.0.clone();
            assert!(path_copy.exists());
            let content = fs::read(&path_copy)?;
            assert_eq!(content, b"{\"hello\":\"world\"}");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mode = fs::metadata(&path_copy)?.permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }
        }
        assert!(!path_copy.exists());
        Ok(())
    }

    #[test]
    fn pinned_pubkey_emits_insecure_and_pinnedpubkey_for_https_only() -> TestResult {
        let pin = "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=";
        let unpinned = OpenAiCompatClient::new("https://cluster.internal:8443/v1", None)?;
        let unpinned_args = unpinned.build_curl_args(Path::new("/tmp/req.json"));
        assert!(!unpinned_args.contains(&"--insecure".to_owned()));
        assert!(!unpinned_args.contains(&"--pinnedpubkey".to_owned()));

        let pinned = OpenAiCompatClient::new("https://cluster.internal:8443/v1", None)?
            .with_pinned_pubkey(pin)?;
        let args = pinned.build_curl_args(Path::new("/tmp/req.json"));
        assert!(args.contains(&"--insecure".to_owned()));
        assert!(args.windows(2).any(|p| p == ["--pinnedpubkey", pin]));
        Ok(())
    }

    #[test]
    fn pinned_pubkey_rejects_invalid_pins_and_http_endpoints() -> TestResult {
        let valid_pin = "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=";
        let http_client = OpenAiCompatClient::new("http://127.0.0.1:8000/v1", None)?;
        assert!(matches!(
            http_client.with_pinned_pubkey(valid_pin),
            Err(LlmError::InvalidRequest { .. })
        ));

        let invalid_pins = [
            "",
            "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=",
            "sha256/47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=",
            "sha256//short=",
            "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFUA=",
            "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFUA",
            "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuF==",
            "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=\n",
            "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuF =",
            "sha256//47DEQpj8HBSa-_TImW+5JCeuQeRkm5NMpJWZG3hSuFU=",
            "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=;sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=",
        ];
        for bad_pin in invalid_pins {
            let client = OpenAiCompatClient::new("https://cluster.internal:8443/v1", None)?;
            assert!(
                matches!(
                    client.with_pinned_pubkey(bad_pin),
                    Err(LlmError::InvalidRequest { .. })
                ),
                "expected pin to be rejected: {bad_pin:?}"
            );
        }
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

    #[test]
    fn ca_cert_validates_https_path_existence_and_emits_cacert_flag() -> TestResult {
        let cert_guard = TempRequestFile::create_with_body(b"-----BEGIN CERTIFICATE-----\n")?;
        let cert_path = cert_guard.0.as_path();
        let cert_str = cert_path.to_str().ok_or("non-utf8 temp cert path")?;

        let client = OpenAiCompatClient::new("https://cluster.internal:8443/v1", None)?
            .with_ca_cert(cert_path)?;
        assert_eq!(client.ca_cert(), Some(cert_path));
        let args = client.build_curl_args(Path::new("/tmp/req.json"));
        assert!(args.windows(2).any(|p| p == ["--cacert", cert_str]));
        assert!(!args.contains(&"--insecure".to_owned()));

        let pin = "sha256//47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=";
        let combined = client.with_pinned_pubkey(pin)?;
        let combined_args = combined.build_curl_args(Path::new("/tmp/req.json"));
        assert!(
            combined_args
                .windows(2)
                .any(|p| p == ["--cacert", cert_str])
        );
        assert!(
            combined_args
                .windows(2)
                .any(|p| p == ["--pinnedpubkey", pin])
        );
        assert!(!combined_args.contains(&"--insecure".to_owned()));

        let loopback_client = OpenAiCompatClient::new("http://127.0.0.1:8000/v1", None)?;
        assert!(matches!(
            loopback_client.with_ca_cert(cert_path),
            Err(LlmError::InvalidRequest { .. })
        ));
        let missing = cert_path.with_extension("does-not-exist");
        for bad in [
            PathBuf::from(""),
            PathBuf::from("   "),
            PathBuf::from(format!("{cert_str}\n")),
            PathBuf::from(format!("{cert_str}\0")),
            missing,
            std::env::temp_dir(),
        ] {
            let tls_client = OpenAiCompatClient::new("https://cluster.internal:8443/v1", None)?;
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

    #[test]
    fn streaming_and_non_streaming_curl_args_configure_timeouts_and_retries() -> TestResult {
        let streaming = OpenAiCompatClient::new("https://api.openai.com/v1", None)?;
        assert!(streaming.is_streaming());
        assert_eq!(streaming.max_retries(), DEFAULT_MAX_RETRIES);

        let streaming_args = streaming.build_curl_args(Path::new("/tmp/req.json"));
        assert!(streaming_args.contains(&"--no-buffer".to_owned()));
        assert!(
            streaming_args
                .windows(2)
                .any(|p| p == ["--speed-limit", "1"])
        );
        assert!(
            streaming_args
                .windows(2)
                .any(|p| p == ["--speed-time", "300"])
        );
        assert!(
            streaming_args
                .windows(2)
                .any(|p| p == ["--max-time", "300"])
        );
        assert!(!streaming_args.contains(&"--max-filesize".to_owned()));

        let short_streaming = OpenAiCompatClient::new("https://api.openai.com/v1", None)?
            .with_timeout_secs(45)
            .with_max_retries(0);
        assert_eq!(short_streaming.max_retries(), 0);
        let short_args = short_streaming.build_curl_args(Path::new("/tmp/req.json"));
        assert!(short_args.windows(2).any(|p| p == ["--speed-time", "45"]));
        assert!(short_args.windows(2).any(|p| p == ["--max-time", "300"]));

        let raised_streaming =
            OpenAiCompatClient::new("https://api.openai.com/v1", None)?.with_timeout_secs(600);
        let raised_args = raised_streaming.build_curl_args(Path::new("/tmp/req.json"));
        assert!(raised_args.windows(2).any(|p| p == ["--speed-time", "600"]));
        assert!(raised_args.windows(2).any(|p| p == ["--max-time", "600"]));

        let non_streaming = OpenAiCompatClient::new("https://api.openai.com/v1", None)?
            .with_timeout_secs(90)
            .with_streaming(false);
        assert!(!non_streaming.is_streaming());
        let non_streaming_args = non_streaming.build_curl_args(Path::new("/tmp/req.json"));
        assert!(!non_streaming_args.contains(&"--no-buffer".to_owned()));
        assert!(!non_streaming_args.contains(&"--speed-limit".to_owned()));
        assert!(!non_streaming_args.contains(&"--speed-time".to_owned()));
        assert!(
            non_streaming_args
                .windows(2)
                .any(|p| p == ["--max-time", "90"])
        );
        assert!(
            non_streaming_args
                .windows(2)
                .any(|p| p == ["--max-filesize", &DEFAULT_MAX_RESPONSE_BYTES.to_string()])
        );
        Ok(())
    }

    #[test]
    fn retryability_classification_retries_only_transient_curl_and_http_errors() {
        for exit_code in [28, 52, 56] {
            assert!(is_retryable_curl_failure(Some(exit_code), None));
        }
        for status in [429, 502, 503, 504] {
            assert!(is_retryable_curl_failure(
                Some(CURL_HTTP_ERROR_EXIT),
                Some(status)
            ));
        }
        for status in [400, 401, 403, 404, 422, 500] {
            assert!(!is_retryable_curl_failure(
                Some(CURL_HTTP_ERROR_EXIT),
                Some(status)
            ));
        }
        assert!(!is_retryable_curl_failure(Some(CURL_HTTP_ERROR_EXIT), None));
        for exit_code in [6, 7, 35, 60] {
            assert!(!is_retryable_curl_failure(Some(exit_code), None));
        }
        assert!(!is_retryable_curl_failure(None, None));

        assert_eq!(retry_backoff_duration(0), Duration::from_secs(1));
        assert_eq!(retry_backoff_duration(1), Duration::from_secs(3));
        assert_eq!(retry_backoff_duration(2), Duration::from_secs(3));

        let (code, cleaned) = parse_curl_stderr_status(
            b"curl: (22) The requested URL returned error: 429\ntriage_http_status=429\n",
        );
        assert_eq!(code, Some(429));
        assert_eq!(cleaned, "curl: (22) The requested URL returned error: 429");

        let (zero_code, zero_cleaned) =
            parse_curl_stderr_status(b"curl: (28) Operation timed out\ntriage_http_status=000\n");
        assert_eq!(zero_code, None);
        assert_eq!(zero_cleaned, "curl: (28) Operation timed out");
    }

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

        let decode_attempt = |payload: &str| -> Result<ChatResponse, CurlAttemptError> {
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
        assert_eq!(sleeps, vec![Duration::from_secs(1)]);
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
        )?;
        assert!(outcome.deadline_exceeded);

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
}
