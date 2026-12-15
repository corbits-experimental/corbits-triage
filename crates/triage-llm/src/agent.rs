//! KV-cache-preserving multi-turn agent loop using native `OpenAI` `shell` tool calls,
//! plus shared JSON-repair synthesis helper.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::Arc;

use triage_proto::isolation::{
    Access, AccessDecision, IsolatedCommand, IsolatedOutput, Isolation, IsolationError,
};

use crate::client::{
    ChatMessage, ChatRequest, LlmClient, ReasoningEffort, SHELL_TOOL_NAME, TokenUsage, ToolCall,
};
use crate::error::LlmError;
use crate::json::{is_empty_sse_stream_error, strip_json_code_fence};

/// Trailing user budget notice appended once when two tool turns remain.
pub const BUDGET_COUNTDOWN_PROMPT: &str = "Budget update: 2 tool turns remain. Run any final targeted check now, then prepare your final JSON response.";
/// Tool feedback returned when the model repeats a previously executed shell command.
pub const DUPLICATE_COMMAND_FEEDBACK: &str = "Duplicate command skipped: you already ran this exact command and saw its output earlier in this conversation. Inspect a different resource or finish and return your final answer.";
/// Trailing user wrap-up prompt appended after consecutive all-duplicate tool turns.
pub const DUPLICATE_LOOP_WRAP_UP_PROMPT: &str = "You repeated previously executed commands. Do not run any more shell commands. Return your final structured JSON response now.";
/// Trailing user wrap-up prompt appended before the final allowed turn (`limit >= 2`).
pub const FINAL_TURN_WRAP_UP_PROMPT: &str = "You have reached the investigation turn limit. Do not request any more shell commands. Return your final structured JSON response now.";
/// Trailing user wrap-up nudge appended when [`AgentLoopConfig::steer_every_turns`] fires.
pub const STEER_WRAP_UP_PROMPT: &str =
    "Wrap up your investigation and return the final structured JSON now.";

const MAX_CONSECUTIVE_DUPLICATE_TURNS: usize = 2;

/// Configuration for [`run_shell_agent_loop`] and [`decode_or_repair_json`].
#[derive(Debug, Clone)]
pub struct AgentLoopConfig {
    pub model: String,
    pub max_turns: Option<usize>,
    pub max_tool_calls_per_turn: Option<usize>,
    pub steer_every_turns: Option<usize>,
    pub temperature_milli: u16,
    pub max_output_tokens: Option<u32>,
    pub command_timeout_ms: Option<u64>,
    pub max_command_output_bytes: Option<usize>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub routine_reasoning_effort: Option<ReasoningEffort>,
    pub access: Option<Arc<dyn Access>>,
}

impl AgentLoopConfig {
    /// Creates an [`AgentLoopConfig`] with deterministic defaults.
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            max_turns: None,
            max_tool_calls_per_turn: None,
            steer_every_turns: Some(25),
            temperature_milli: 0,
            max_output_tokens: None,
            command_timeout_ms: None,
            max_command_output_bytes: None,
            reasoning_effort: None,
            routine_reasoning_effort: None,
            access: None,
        }
    }

    /// Sets an optional L0 [`Access`] gate consulted before executing shell commands.
    #[must_use]
    pub fn with_access(mut self, access: Option<Arc<dyn Access>>) -> Self {
        self.access = access;
        self
    }

    /// Overrides the optional cap on tool calls executed within a single model turn.
    #[must_use]
    pub const fn with_max_tool_calls_per_turn(
        mut self,
        max_tool_calls_per_turn: Option<usize>,
    ) -> Self {
        self.max_tool_calls_per_turn = max_tool_calls_per_turn;
        self
    }

    /// Overrides the primary [`ReasoningEffort`] hint.
    #[must_use]
    pub const fn with_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.reasoning_effort = effort;
        self
    }

    /// Overrides the [`ReasoningEffort`] hint used on routine follow-up turns.
    #[must_use]
    pub const fn with_routine_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.routine_reasoning_effort = effort;
        self
    }

    fn validate(&self) -> Result<(), LlmError> {
        if self.model.trim().is_empty() {
            return Err(LlmError::invalid_request(
                "agent config model must not be empty",
            ));
        }
        for (name, is_zero) in [
            ("max_turns", self.max_turns == Some(0)),
            (
                "max_tool_calls_per_turn",
                self.max_tool_calls_per_turn == Some(0),
            ),
            ("steer_every_turns", self.steer_every_turns == Some(0)),
            ("command_timeout_ms", self.command_timeout_ms == Some(0)),
            (
                "max_command_output_bytes",
                self.max_command_output_bytes == Some(0),
            ),
        ] {
            if is_zero {
                return Err(LlmError::invalid_request(format!(
                    "agent config {name} must be None or >= 1"
                )));
            }
        }
        Ok(())
    }
}

/// Trace record of a single `shell` command executed during [`run_shell_agent_loop`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutedCommand {
    pub turn: usize,
    pub tool_call_id: String,
    pub command: String,
    pub output: IsolatedOutput,
}

/// Final completion result and observability trace returned by [`run_shell_agent_loop`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentRunResult {
    pub content: String,
    pub turns: usize,
    pub total_usage: TokenUsage,
    pub commands: Vec<ExecutedCommand>,
    pub messages: Vec<ChatMessage>,
}

/// Executes a multi-turn tool-calling agent loop while keeping `messages[0]` byte-identical.
///
/// # Errors
///
/// Returns [`LlmError::InvalidRequest`], [`LlmError::MaxTurnsExceeded`], or any error
/// propagated from `client` or mapped from `isolation`.
pub fn run_shell_agent_loop(
    client: &dyn LlmClient,
    isolation: &dyn Isolation,
    system_prompt: &str,
    user_prompt: &str,
    config: &AgentLoopConfig,
) -> Result<AgentRunResult, LlmError> {
    config.validate()?;
    let mut messages = vec![
        ChatMessage::system(system_prompt),
        ChatMessage::user(user_prompt),
    ];
    let mut total_usage = TokenUsage::default();
    let mut commands = Vec::new();
    let mut seen_commands = HashSet::new();
    let (mut turn, mut consecutive_dups) = (1usize, 0usize);
    let (mut prev_had_error, mut steered, mut countdown_sent) = (false, false, false);

    loop {
        let is_dup_wrap_up = consecutive_dups >= MAX_CONSECUTIVE_DUPLICATE_TURNS;
        let is_max_final = matches!(config.max_turns, Some(limit) if turn >= limit);
        if is_dup_wrap_up {
            messages.push(ChatMessage::user(DUPLICATE_LOOP_WRAP_UP_PROMPT));
        } else if is_max_final && turn > 1 {
            messages.push(ChatMessage::user(FINAL_TURN_WRAP_UP_PROMPT));
        }

        let is_final = is_dup_wrap_up || is_max_final;
        let is_elevated = turn == 1 || prev_had_error || steered || is_final;
        let request = build_turn_request(config, &messages, is_final, is_elevated);
        let response = match client.complete(&request) {
            Ok(resp) => resp,
            Err(err) if is_empty_sse_stream_error(&err) => {
                return Ok(AgentRunResult {
                    content: String::new(),
                    turns: turn,
                    total_usage,
                    commands,
                    messages,
                });
            }
            Err(err) => return Err(err),
        };
        add_usage(&mut total_usage, response.usage);

        if response.tool_calls.is_empty() {
            return Ok(AgentRunResult {
                content: response.content,
                turns: turn,
                total_usage,
                commands,
                messages,
            });
        }
        if is_max_final {
            return Err(LlmError::MaxTurnsExceeded {
                max_turns: config.max_turns.unwrap_or(turn),
            });
        }
        if is_dup_wrap_up {
            return Err(LlmError::ApiError {
                status_code: None,
                body:
                    "model emitted tool calls after duplicate-command loop breaker disabled tools"
                        .to_owned(),
            });
        }

        let assistant_text = (!response.content.is_empty()).then_some(response.content);
        messages.push(ChatMessage::assistant_tool_calls(
            assistant_text,
            response.tool_calls.clone(),
        ));

        let (had_error, all_dup, ran_new) = run_turn_tool_calls(
            isolation,
            config,
            turn,
            response.tool_calls,
            &mut seen_commands,
            &mut commands,
            &mut messages,
        )?;
        if all_dup {
            consecutive_dups = consecutive_dups.saturating_add(1);
        } else if ran_new {
            consecutive_dups = 0;
        }

        let next_turn = turn.checked_add(1).ok_or(LlmError::MaxTurnsExceeded {
            max_turns: usize::MAX,
        })?;
        steered = if consecutive_dups >= MAX_CONSECUTIVE_DUPLICATE_TURNS {
            false
        } else {
            append_next_turn_nudge(config, turn, &mut countdown_sent, &mut messages)
        };
        prev_had_error = had_error;
        turn = next_turn;
    }
}

/// Decodes `previous` JSON directly or issues one hot-cache no-tools repair turn via `client`.
///
/// # Errors
///
/// Returns any [`LlmError`] from `client.complete` or [`LlmError::JsonParse`] if the
/// repaired response still fails `decode`.
pub fn decode_or_repair_json<T, F>(
    client: &dyn LlmClient,
    base_messages: &[ChatMessage],
    previous: &str,
    config: &AgentLoopConfig,
    schema_hint: &str,
    mut decode: F,
) -> Result<(T, Option<TokenUsage>), LlmError>
where
    F: FnMut(&str) -> Result<T, String>,
{
    let parse_err = match decode(strip_json_code_fence(previous)) {
        Ok(val) => return Ok((val, None)),
        Err(err) => err,
    };
    let mut messages = base_messages.to_vec();
    let repair_prompt = if previous.trim().is_empty() {
        format!(
            "Your previous response was empty. Synthesize your completed investigation into ONLY \
             one valid JSON object matching this schema: {schema_hint}"
        )
    } else {
        messages.push(ChatMessage::assistant(previous));
        format!(
            "Your previous JSON output failed schema validation: {parse_err}.\n\n\
             Return ONLY one valid JSON object matching this schema: {schema_hint}"
        )
    };
    messages.push(ChatMessage::user(repair_prompt));

    let repaired = client.complete(&ChatRequest {
        model: config.model.clone(),
        messages,
        temperature_milli: config.temperature_milli,
        max_output_tokens: config.max_output_tokens,
        json_mode: true,
        enable_shell_tool: false,
        reasoning_effort: config.reasoning_effort,
    })?;
    let val = decode(strip_json_code_fence(&repaired.content))
        .map_err(|err| LlmError::json_parse(0, err))?;
    Ok((val, Some(repaired.usage)))
}

fn build_turn_request(
    config: &AgentLoopConfig,
    messages: &[ChatMessage],
    is_final: bool,
    is_elevated: bool,
) -> ChatRequest {
    let reasoning_effort = if is_elevated {
        config.reasoning_effort
    } else {
        config.routine_reasoning_effort.or(config.reasoning_effort)
    };
    ChatRequest {
        model: config.model.clone(),
        messages: messages.to_vec(),
        temperature_milli: config.temperature_milli,
        max_output_tokens: config.max_output_tokens,
        json_mode: false,
        enable_shell_tool: !is_final,
        reasoning_effort,
    }
}

fn add_usage(total: &mut TokenUsage, delta: TokenUsage) {
    total.input_tokens = total.input_tokens.saturating_add(delta.input_tokens);
    total.output_tokens = total.output_tokens.saturating_add(delta.output_tokens);
    total.cached_input_tokens = total
        .cached_input_tokens
        .saturating_add(delta.cached_input_tokens);
}

fn append_next_turn_nudge(
    config: &AgentLoopConfig,
    completed_turn: usize,
    countdown_sent: &mut bool,
    messages: &mut Vec<ChatMessage>,
) -> bool {
    let next_turn = completed_turn.saturating_add(1);
    if !*countdown_sent
        && matches!(
            config.max_turns,
            Some(limit) if limit >= 4 && limit.saturating_sub(next_turn) == 2
        )
    {
        messages.push(ChatMessage::user(BUDGET_COUNTDOWN_PROMPT));
        *countdown_sent = true;
        return true;
    }
    if config.max_turns != Some(next_turn)
        && config
            .steer_every_turns
            .is_some_and(|every| completed_turn.is_multiple_of(every))
    {
        messages.push(ChatMessage::user(STEER_WRAP_UP_PROMPT));
        return true;
    }
    false
}

fn run_turn_tool_calls(
    isolation: &dyn Isolation,
    config: &AgentLoopConfig,
    turn: usize,
    tool_calls: Vec<ToolCall>,
    seen_commands: &mut HashSet<String>,
    commands: &mut Vec<ExecutedCommand>,
    messages: &mut Vec<ChatMessage>,
) -> Result<(bool, bool, bool), LlmError> {
    let (mut had_error, mut all_dup, mut ran_new) = (false, true, false);
    for (idx, call) in tool_calls.into_iter().enumerate() {
        if let Some(limit) = config.max_tool_calls_per_turn
            && idx >= limit
        {
            had_error = true;
            all_dup = false;
            messages.push(ChatMessage::tool_result(
                call.id,
                format!(
                    "Error: exceeded maximum of {limit} tool calls per turn; retry remaining commands on the next turn."
                ),
            ));
            continue;
        }
        if call.name != SHELL_TOOL_NAME {
            had_error = true;
            all_dup = false;
            messages.push(ChatMessage::tool_result(
                call.id,
                format!(
                    "Error: unsupported tool '{}'; only '{SHELL_TOOL_NAME}' is available.",
                    call.name
                ),
            ));
            continue;
        }
        let normalized = call.command.trim();
        if !normalized.is_empty() && seen_commands.contains(normalized) {
            had_error = true;
            messages.push(ChatMessage::tool_result(
                call.id,
                DUPLICATE_COMMAND_FEEDBACK,
            ));
            continue;
        }
        let mut isolated_cmd = IsolatedCommand::new(&call.command);
        if let Some(ms) = config.command_timeout_ms {
            isolated_cmd = isolated_cmd.with_timeout_ms(ms);
        }
        if let Some(bytes) = config.max_command_output_bytes {
            isolated_cmd = isolated_cmd.with_max_output_bytes(bytes);
        }
        if let Some(access) = &config.access {
            match access.decide("shell.exec", &call.command) {
                AccessDecision::Allow => {}
                AccessDecision::Deny { reason } => {
                    return Err(LlmError::SandboxViolation {
                        path: String::new(),
                        reason,
                    });
                }
                AccessDecision::Ask { reason } => {
                    return Err(LlmError::ApprovalRequired { reason });
                }
            }
        }
        let output = match isolation.exec(&isolated_cmd) {
            Ok(out) => out,
            Err(IsolationError::InvalidCommand(reason)) => {
                had_error = true;
                all_dup = false;
                messages.push(ChatMessage::tool_result(
                    call.id,
                    format!(
                        "Error: invalid shell command ({reason}). Provide a non-empty valid command."
                    ),
                ));
                continue;
            }
            Err(err) => return Err(LlmError::from(err)),
        };
        if !normalized.is_empty() {
            seen_commands.insert(normalized.to_owned());
        }
        all_dup = false;
        ran_new = true;
        had_error |= output.exit_code != 0 || output.timed_out;
        messages.push(ChatMessage::tool_result(
            call.id.clone(),
            format_shell_tool_result(&output),
        ));
        commands.push(ExecutedCommand {
            turn,
            tool_call_id: call.id,
            command: call.command,
            output,
        });
    }
    Ok((had_error, all_dup, ran_new))
}

fn format_shell_tool_result(output: &IsolatedOutput) -> String {
    let mut out = format!("exit_code: {}\n", output.exit_code);
    if output.timed_out {
        out.push_str("timed_out: true\n");
    }
    if output.truncated {
        out.push_str("truncated: true\n");
    }
    for (label, stream) in [("stdout", &output.stdout), ("stderr", &output.stderr)] {
        if !stream.is_empty() {
            let _ = writeln!(out, "{label}:");
            out.push_str(stream);
            if !stream.ends_with('\n') {
                out.push('\n');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::client::{ChatResponse, ChatRole, MockLlmClient, ToolCall};
    use crate::json::{decode_chat_response, encode_chat_request};
    use crate::shell::MockIsolation;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn build_multi_turn_fixtures() -> (MockLlmClient, MockIsolation) {
        let client = MockLlmClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![
                    ToolCall {
                        id: "call_1".to_owned(),
                        name: "shell".to_owned(),
                        command: "ls src".to_owned(),
                        raw_arguments: None,
                    },
                    ToolCall {
                        id: "call_2".to_owned(),
                        name: "shell".to_owned(),
                        command: "rg -n constant_time_eq src".to_owned(),
                        raw_arguments: None,
                    },
                ],
                usage: TokenUsage {
                    input_tokens: 4000,
                    output_tokens: 40,
                    cached_input_tokens: 3800,
                },
            },
            ChatResponse {
                content: "Inspecting callers.".to_owned(),
                tool_calls: vec![ToolCall {
                    id: "call_3".to_owned(),
                    name: "shell".to_owned(),
                    command: "sed -n '1,20p' src/auth.rs".to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage {
                    input_tokens: 4300,
                    output_tokens: 35,
                    cached_input_tokens: 4100,
                },
            },
            ChatResponse {
                content: "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"verified\"]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage {
                    input_tokens: 4600,
                    output_tokens: 25,
                    cached_input_tokens: 4450,
                },
            },
        ]);

        let isolation = MockIsolation::new(vec![
            IsolatedOutput {
                exit_code: 0,
                stdout: "auth.rs\nlib.rs\n".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            },
            IsolatedOutput {
                exit_code: 0,
                stdout: "src/auth.rs:12:constant_time_eq\n".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            },
            IsolatedOutput {
                exit_code: 0,
                stdout: "1: fn auth() {}\n".to_owned(),
                stderr: String::new(),
                truncated: true,
                timed_out: false,
            },
        ]);

        (client, isolation)
    }

    #[test]
    fn multi_turn_agent_loop_executes_tools_steers_and_preserves_system_prefix_byte_for_byte()
    -> TestResult {
        let system_prompt = "STATIC_NESTED_LEAN_FULL_KV_PREFIX_V1\n## Unified Diff\n+fn auth() {}";
        let user_prompt = "Audit auth.rs and return structured JSON findings.";
        let (client, isolation) = build_multi_turn_fixtures();

        let config = AgentLoopConfig {
            model: "qwen2.5-coder-32b".to_owned(),
            max_turns: Some(6),
            max_tool_calls_per_turn: None,
            steer_every_turns: Some(2),
            temperature_milli: 0,
            max_output_tokens: Some(1024),
            command_timeout_ms: Some(15_000),
            max_command_output_bytes: Some(8_192),
            reasoning_effort: None,
            routine_reasoning_effort: None,
            access: None,
        };

        let result =
            run_shell_agent_loop(&client, &isolation, system_prompt, user_prompt, &config)?;

        assert_eq!(result.turns, 3);
        assert_eq!(
            result.content,
            "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"verified\"]}"
        );
        assert_eq!(
            result.total_usage,
            TokenUsage {
                input_tokens: 12_900,
                output_tokens: 100,
                cached_input_tokens: 12_350,
            }
        );
        assert_eq!(result.commands.len(), 3);
        assert_eq!(
            isolation.recorded_command_strings(),
            vec![
                "ls src",
                "rg -n constant_time_eq src",
                "sed -n '1,20p' src/auth.rs"
            ]
        );
        for cmd in isolation.recorded_commands() {
            assert_eq!(cmd.timeout_ms, Some(15_000));
            assert_eq!(cmd.max_output_bytes, Some(8_192));
        }

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 3);

        for req in &recorded {
            assert!(req.enable_shell_tool);
            let msg0 = req.messages.first().ok_or("missing messages[0]")?;
            assert_eq!(msg0.role, ChatRole::System);
            assert_eq!(msg0.content.as_bytes(), system_prompt.as_bytes());
            let msg1 = req.messages.get(1).ok_or("missing messages[1]")?;
            assert_eq!(msg1.role, ChatRole::User);
            assert_eq!(msg1.content, user_prompt);
        }

        let req2 = recorded.get(1).ok_or("missing req 2")?;
        assert!(
            req2.messages
                .iter()
                .all(|m| m.content != STEER_WRAP_UP_PROMPT)
        );
        let req3 = recorded.get(2).ok_or("missing req 3")?;
        let last_msg = req3
            .messages
            .last()
            .ok_or("missing last message on turn 3")?;
        assert_eq!(last_msg.role, ChatRole::User);
        assert_eq!(last_msg.content, STEER_WRAP_UP_PROMPT);

        let req1 = recorded.first().ok_or("missing req 1")?;
        assert_eq!(
            req2.messages.get(..req1.messages.len()),
            Some(req1.messages.as_slice())
        );
        assert_eq!(
            req3.messages.get(..req2.messages.len()),
            Some(req2.messages.as_slice())
        );
        Ok(())
    }

    #[test]
    fn agent_loop_enforces_max_turns_and_handles_unknown_tools() -> TestResult {
        let client = MockLlmClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_unknown".to_owned(),
                    name: "web_search".to_owned(),
                    command: String::new(),
                    raw_arguments: Some("{\"url\":\"https://example.com\"}".to_owned()),
                }],
                usage: TokenUsage {
                    input_tokens: 100,
                    output_tokens: 10,
                    cached_input_tokens: 0,
                },
            },
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_shell".to_owned(),
                    name: "shell".to_owned(),
                    command: "pwd".to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage {
                    input_tokens: 120,
                    output_tokens: 10,
                    cached_input_tokens: 100,
                },
            },
        ]);
        let isolation = MockIsolation::new(vec![IsolatedOutput {
            exit_code: 0,
            stdout: "/repo\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        }]);
        let mut config = AgentLoopConfig::new("qwen2.5-coder");
        config.max_turns = Some(2);
        config.steer_every_turns = None;

        let err = run_shell_agent_loop(&client, &isolation, "sys", "user", &config);
        assert!(matches!(
            err,
            Err(LlmError::MaxTurnsExceeded { max_turns: 2 })
        ));
        assert_eq!(isolation.recorded_command_strings(), Vec::<String>::new());

        let recorded = client.recorded_requests();
        let turn2 = recorded.get(1).ok_or("missing turn 2")?;
        let tool_err_msg = turn2.messages.get(3).ok_or("missing tool error message")?;
        assert_eq!(tool_err_msg.role, ChatRole::Tool);
        assert!(
            tool_err_msg
                .content
                .contains("unsupported tool 'web_search'")
        );
        Ok(())
    }

    #[test]
    fn agent_loop_maps_isolation_errors_and_validates_command_bounds() {
        let client = MockLlmClient::new(vec![ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_1".to_owned(),
                name: "shell".to_owned(),
                command: "curl https://example.com".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        }]);
        let isolation = MockIsolation::from_results(vec![Err(IsolationError::Denied(
            "network denied".to_owned(),
        ))]);
        let config = AgentLoopConfig::new("qwen2.5-coder");

        let err = run_shell_agent_loop(&client, &isolation, "sys", "user", &config);
        assert!(matches!(
            err,
            Err(LlmError::SandboxViolation { ref reason, .. }) if reason == "network denied"
        ));

        let unavailable_client = MockLlmClient::new(vec![ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_unavail".to_owned(),
                name: "shell".to_owned(),
                command: "ls".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        }]);
        let unavailable_iso = MockIsolation::from_results(vec![Err(IsolationError::Unavailable(
            "sandbox backend missing".to_owned(),
        ))]);
        assert!(matches!(
            run_shell_agent_loop(&unavailable_client, &unavailable_iso, "sys", "user", &config),
            Err(LlmError::SandboxUnavailable { ref reason }) if reason == "sandbox backend missing"
        ));

        let io_client = MockLlmClient::new(vec![ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_io".to_owned(),
                name: "shell".to_owned(),
                command: "ls".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        }]);
        let io_iso =
            MockIsolation::from_results(vec![Err(IsolationError::Io("broken pipe".to_owned()))]);
        assert!(matches!(
            run_shell_agent_loop(&io_client, &io_iso, "sys", "user", &config),
            Err(LlmError::Io { .. })
        ));

        let mut bad_timeout = AgentLoopConfig::new("qwen2.5-coder");
        bad_timeout.command_timeout_ms = Some(0);
        assert!(matches!(
            run_shell_agent_loop(&client, &isolation, "sys", "user", &bad_timeout),
            Err(LlmError::InvalidRequest { .. })
        ));

        let mut bad_bytes = AgentLoopConfig::new("qwen2.5-coder");
        bad_bytes.max_command_output_bytes = Some(0);
        assert!(matches!(
            run_shell_agent_loop(&client, &isolation, "sys", "user", &bad_bytes),
            Err(LlmError::InvalidRequest { .. })
        ));

        let bad_calls_cap =
            AgentLoopConfig::new("qwen2.5-coder").with_max_tool_calls_per_turn(Some(0));
        assert!(matches!(
            run_shell_agent_loop(&client, &isolation, "sys", "user", &bad_calls_cap),
            Err(LlmError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn agent_loop_enforces_access_gate_before_isolation_exec() {
        #[derive(Debug)]
        struct FixedAccess(AccessDecision);

        impl Access for FixedAccess {
            fn decide(&self, action: &str, resource: &str) -> AccessDecision {
                assert_eq!(action, "shell.exec");
                assert_ne!(resource, "");
                self.0.clone()
            }
        }

        let single_cmd = |id: &str, command: &str| {
            MockLlmClient::new(vec![ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: id.to_owned(),
                    name: "shell".to_owned(),
                    command: command.to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage::default(),
            }])
        };

        let deny_iso = MockIsolation::new(Vec::new());
        let deny_cfg = AgentLoopConfig::new("qwen2.5-coder").with_access(Some(Arc::new(
            FixedAccess(AccessDecision::Deny {
                reason: "destructive command blocked".to_owned(),
            }),
        )));
        assert!(matches!(
            run_shell_agent_loop(
                &single_cmd("call_deny", "rm -rf /tmp/x"),
                &deny_iso,
                "sys",
                "user",
                &deny_cfg,
            ),
            Err(LlmError::SandboxViolation { ref path, ref reason })
                if path.is_empty() && reason == "destructive command blocked"
        ));
        assert_eq!(deny_iso.recorded_command_strings(), Vec::<String>::new());

        let ask_iso = MockIsolation::new(Vec::new());
        let ask_cfg = AgentLoopConfig::new("qwen2.5-coder").with_access(Some(Arc::new(
            FixedAccess(AccessDecision::Ask {
                reason: "confirm network push".to_owned(),
            }),
        )));
        assert!(matches!(
            run_shell_agent_loop(
                &single_cmd("call_approval", "git push"),
                &ask_iso,
                "sys",
                "user",
                &ask_cfg,
            ),
            Err(LlmError::ApprovalRequired { ref reason }) if reason == "confirm network push"
        ));
        assert_eq!(ask_iso.recorded_command_strings(), Vec::<String>::new());

        let allow_iso = MockIsolation::new(vec![IsolatedOutput {
            exit_code: 0,
            stdout: "ok\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        }]);
        let allow_client = MockLlmClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_allow".to_owned(),
                    name: "shell".to_owned(),
                    command: "git status".to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage::default(),
            },
            ChatResponse {
                content: "done".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]);
        let allow_cfg = AgentLoopConfig::new("qwen2.5-coder")
            .with_access(Some(Arc::new(triage_proto::isolation::AllowAllAccess)));
        let run = run_shell_agent_loop(&allow_client, &allow_iso, "sys", "user", &allow_cfg);
        assert!(matches!(run, Ok(ref res) if res.content == "done"));
        assert_eq!(allow_iso.recorded_command_strings(), vec!["git status"]);
    }

    #[test]
    fn decoded_hallucinated_read_file_tool_call_recovers_via_tool_hint() -> TestResult {
        let hallucinated_json = r#"{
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
        let turn1_response = decode_chat_response(hallucinated_json)?;
        let turn2_response = ChatResponse {
            content: "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"recovered\"]}".to_owned(),
            tool_calls: Vec::new(),
            usage: TokenUsage::default(),
        };

        let client = MockLlmClient::new(vec![turn1_response, turn2_response]);
        let isolation = MockIsolation::new(Vec::new());
        let config = AgentLoopConfig::new("qwen2.5-coder");

        let result = run_shell_agent_loop(&client, &isolation, "sys", "user", &config)?;
        assert_eq!(result.turns, 2);
        assert_eq!(result.commands, Vec::<ExecutedCommand>::new());

        let recorded = client.recorded_requests();
        let req2 = recorded.get(1).ok_or("missing turn 2 request")?;
        let encoded_req2 = encode_chat_request(req2, false)?;
        assert!(
            encoded_req2.contains(r#"\"path\":\"src/lib.rs\""#),
            "turn 2 request must faithfully echo read_file raw arguments: {encoded_req2}"
        );
        let tool_hint = req2.messages.get(3).ok_or("missing tool hint message")?;
        assert_eq!(tool_hint.role, ChatRole::Tool);
        assert_eq!(tool_hint.tool_call_id.as_deref(), Some("call_read_1"));
        assert!(tool_hint.content.contains("unsupported tool 'read_file'"));
        assert!(tool_hint.content.contains("only 'shell' is available"));
        Ok(())
    }

    #[test]
    fn invalid_shell_command_returns_tool_feedback_so_model_recovers() -> TestResult {
        let client = MockLlmClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_empty".to_owned(),
                    name: "shell".to_owned(),
                    command: "   ".to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage::default(),
            },
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_fixed".to_owned(),
                    name: "shell".to_owned(),
                    command: "ls src".to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage::default(),
            },
            ChatResponse {
                content: "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"ok\"]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]);
        let isolation = MockIsolation::new(vec![IsolatedOutput {
            exit_code: 0,
            stdout: "lib.rs\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        }]);
        let config = AgentLoopConfig::new("qwen2.5-coder");

        let result = run_shell_agent_loop(&client, &isolation, "sys", "user", &config)?;
        assert_eq!(result.turns, 3);
        assert_eq!(result.commands.len(), 1);
        assert_eq!(
            result.commands.first().map(|c| c.command.as_str()),
            Some("ls src")
        );

        let recorded = client.recorded_requests();
        let req2 = recorded.get(1).ok_or("missing turn 2 request")?;
        let tool_feedback = req2
            .messages
            .get(3)
            .ok_or("missing tool feedback message")?;
        assert_eq!(tool_feedback.role, ChatRole::Tool);
        assert_eq!(tool_feedback.tool_call_id.as_deref(), Some("call_empty"));
        assert_eq!(
            tool_feedback.content,
            "Error: invalid shell command (command must not be empty). Provide a non-empty valid command."
        );
        Ok(())
    }

    #[test]
    fn max_tool_calls_per_turn_caps_execution_and_returns_tool_feedback() -> TestResult {
        let client = MockLlmClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![
                    ToolCall {
                        id: "call_1".to_owned(),
                        name: "shell".to_owned(),
                        command: "ls a".to_owned(),
                        raw_arguments: None,
                    },
                    ToolCall {
                        id: "call_2".to_owned(),
                        name: "shell".to_owned(),
                        command: "ls b".to_owned(),
                        raw_arguments: None,
                    },
                ],
                usage: TokenUsage::default(),
            },
            ChatResponse {
                content: "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"done\"]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]);
        let isolation = MockIsolation::new(vec![IsolatedOutput {
            exit_code: 0,
            stdout: "a.rs\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        }]);
        let config = AgentLoopConfig::new("qwen2.5-coder").with_max_tool_calls_per_turn(Some(1));

        let result = run_shell_agent_loop(&client, &isolation, "sys", "user", &config)?;
        assert_eq!(result.turns, 2);
        assert_eq!(isolation.recorded_command_strings(), vec!["ls a"]);
        assert_eq!(result.commands.len(), 1);

        let recorded = client.recorded_requests();
        let req2 = recorded.get(1).ok_or("missing turn 2 request")?;
        let skipped_msg = req2.messages.get(4).ok_or("missing skipped tool message")?;
        assert_eq!(skipped_msg.role, ChatRole::Tool);
        assert_eq!(skipped_msg.tool_call_id.as_deref(), Some("call_2"));
        assert!(
            skipped_msg
                .content
                .contains("exceeded maximum of 1 tool calls per turn")
        );
        Ok(())
    }

    #[test]
    fn final_turn_disables_shell_tool_and_prompts_clean_wrap_up() -> TestResult {
        let system_prompt = "STATIC_KV_PREFIX_V1";
        let user_prompt = "Audit auth.rs and return structured JSON.";
        let (client, isolation) = build_multi_turn_fixtures();
        let mut config = AgentLoopConfig::new("qwen3-coder");
        config.max_turns = Some(3);
        config.steer_every_turns = Some(2);

        let result =
            run_shell_agent_loop(&client, &isolation, system_prompt, user_prompt, &config)?;
        assert_eq!(result.turns, 3);
        assert_eq!(
            result.content,
            "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"verified\"]}"
        );

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 3);
        let req1 = recorded.first().ok_or("missing req 1")?;
        let req2 = recorded.get(1).ok_or("missing req 2")?;
        let req3 = recorded.get(2).ok_or("missing req 3")?;

        assert!(req1.enable_shell_tool);
        assert!(req2.enable_shell_tool);
        assert!(!req3.enable_shell_tool);

        for req in &recorded {
            let msg0 = req.messages.first().ok_or("missing messages[0]")?;
            assert_eq!(msg0.role, ChatRole::System);
            assert_eq!(msg0.content.as_bytes(), system_prompt.as_bytes());
        }
        assert_eq!(
            req2.messages.get(..req1.messages.len()),
            Some(req1.messages.as_slice())
        );
        assert_eq!(
            req3.messages.get(..req2.messages.len()),
            Some(req2.messages.as_slice())
        );

        let last_msg = req3
            .messages
            .last()
            .ok_or("missing final wrap-up message")?;
        assert_eq!(last_msg.role, ChatRole::User);
        assert_eq!(last_msg.content, FINAL_TURN_WRAP_UP_PROMPT);
        assert!(
            req3.messages
                .iter()
                .all(|m| m.content != STEER_WRAP_UP_PROMPT)
        );
        Ok(())
    }

    #[test]
    fn final_turn_still_enforces_max_turns_if_provider_emits_tool_calls() -> TestResult {
        let shell_resp = |id: &str, cmd: &str| ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: id.to_owned(),
                name: "shell".to_owned(),
                command: cmd.to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        };
        let stubborn_client = MockLlmClient::new(vec![
            shell_resp("call_1", "ls"),
            shell_resp("call_2", "pwd"),
            shell_resp("call_3", "git status"),
        ]);
        let ok_out = |s: &str| IsolatedOutput {
            exit_code: 0,
            stdout: s.to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        };
        let stubborn_iso =
            MockIsolation::new(vec![ok_out("a\n"), ok_out("/repo\n"), ok_out("clean\n")]);
        let mut config = AgentLoopConfig::new("qwen3-coder");
        config.max_turns = Some(3);

        let err = run_shell_agent_loop(&stubborn_client, &stubborn_iso, "sys", "user", &config);
        assert!(matches!(
            err,
            Err(LlmError::MaxTurnsExceeded { max_turns: 3 })
        ));
        assert_eq!(stubborn_iso.recorded_command_strings(), vec!["ls", "pwd"]);
        let stubborn_req3 = stubborn_client
            .recorded_requests()
            .get(2)
            .cloned()
            .ok_or("missing stubborn turn 3 request")?;
        assert!(!stubborn_req3.enable_shell_tool);
        assert_eq!(
            stubborn_req3.messages.last().map(|m| m.content.as_str()),
            Some(FINAL_TURN_WRAP_UP_PROMPT)
        );
        Ok(())
    }

    #[test]
    fn single_turn_limit_disables_shell_tool_without_wrap_up_prompt_or_execution() -> TestResult {
        let client = MockLlmClient::new(vec![ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_1".to_owned(),
                name: "shell".to_owned(),
                command: "ls".to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        }]);
        let isolation = MockIsolation::new(Vec::new());
        let mut config = AgentLoopConfig::new("qwen3-coder");
        config.max_turns = Some(1);

        let err = run_shell_agent_loop(&client, &isolation, "sys", "user", &config);
        assert!(matches!(
            err,
            Err(LlmError::MaxTurnsExceeded { max_turns: 1 })
        ));
        assert_eq!(isolation.recorded_command_strings(), Vec::<String>::new());

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 1);
        let req1 = recorded.first().ok_or("missing turn 1 request")?;
        assert!(!req1.enable_shell_tool);
        assert_eq!(
            req1.messages,
            vec![ChatMessage::system("sys"), ChatMessage::user("user")]
        );
        Ok(())
    }

    #[test]
    fn adaptive_routine_reasoning_effort_switches_on_clean_error_steer_and_final_turns()
    -> TestResult {
        let shell_turn = |id: &str, cmd: &str| ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: id.to_owned(),
                name: "shell".to_owned(),
                command: cmd.to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        };
        let out = |exit_code: i32, timed_out: bool| IsolatedOutput {
            exit_code,
            stdout: String::new(),
            stderr: String::new(),
            truncated: false,
            timed_out,
        };
        let unknown_tool_turn = ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_unknown".to_owned(),
                name: "read_file".to_owned(),
                command: String::new(),
                raw_arguments: Some("{\"path\":\"src/lib.rs\"}".to_owned()),
            }],
            usage: TokenUsage::default(),
        };
        let final_turn = ChatResponse {
            content: "{\"findings\":[],\"ruled_out\":[],\"notes\":[]}".to_owned(),
            tool_calls: Vec::new(),
            usage: TokenUsage::default(),
        };

        let client = MockLlmClient::new(vec![
            shell_turn("c1", "ls src"),
            shell_turn("c2", "rg missing src"),
            shell_turn("c3", "sleep 10"),
            unknown_tool_turn,
            shell_turn("c5", "   "),
            shell_turn("c6", "git log -n 3"),
            shell_turn("c7", "sed -n '1,10p' src/lib.rs"),
            shell_turn("c8", "git status"),
            final_turn,
        ]);
        let isolation = MockIsolation::new(vec![
            out(0, false),
            out(1, false),
            out(0, true),
            out(0, false),
            out(0, false),
            out(0, false),
        ]);

        let mut config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::Medium))
            .with_routine_reasoning_effort(Some(ReasoningEffort::Low));
        config.steer_every_turns = Some(6);
        config.max_turns = Some(9);

        let result = run_shell_agent_loop(&client, &isolation, "sys", "user", &config)?;
        assert_eq!(result.turns, 9);

        let efforts: Vec<Option<ReasoningEffort>> = client
            .recorded_requests()
            .into_iter()
            .map(|req| req.reasoning_effort)
            .collect();
        assert_eq!(
            efforts,
            vec![
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::Low),
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::Low),
                Some(ReasoningEffort::Medium),
            ]
        );
        Ok(())
    }

    #[test]
    fn duplicate_shell_commands_are_skipped_and_consecutive_duplicates_force_wrap_up() -> TestResult
    {
        let shell_turn = |id: &str, cmd: &str| ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: id.to_owned(),
                name: "shell".to_owned(),
                command: cmd.to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        };

        let client = MockLlmClient::new(vec![
            shell_turn("c1", "grep -rn 'def zadd' src"),
            shell_turn("c2", "grep -rn 'def zadd' src"),
            shell_turn("c3", "sed -n '1,20p' src/zset.py"),
            shell_turn("c4", "grep -rn 'def zadd' src"),
            shell_turn("c5", "  sed -n '1,20p' src/zset.py  "),
            ChatResponse {
                content: "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"wrapped\"]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]);
        let isolation = MockIsolation::new(vec![
            IsolatedOutput {
                exit_code: 0,
                stdout: "src/zset.py:10:def zadd\n".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            },
            IsolatedOutput {
                exit_code: 0,
                stdout: "10: def zadd(self):\n".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            },
        ]);
        let config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::Medium))
            .with_routine_reasoning_effort(Some(ReasoningEffort::Low));

        let result = run_shell_agent_loop(&client, &isolation, "sys", "user", &config)?;
        assert_eq!(result.turns, 6);
        assert_eq!(
            isolation.recorded_command_strings(),
            vec!["grep -rn 'def zadd' src", "sed -n '1,20p' src/zset.py"]
        );
        assert_eq!(result.commands.len(), 2);

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 6);
        let req3 = recorded.get(2).ok_or("missing req 3")?;
        assert!(req3.enable_shell_tool);
        assert_eq!(req3.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req3.messages.last().map(|m| m.content.as_str()),
            Some(DUPLICATE_COMMAND_FEEDBACK)
        );
        let req4 = recorded.get(3).ok_or("missing req 4")?;
        assert_eq!(req4.reasoning_effort, Some(ReasoningEffort::Low));
        let req5 = recorded.get(4).ok_or("missing req 5")?;
        assert_eq!(req5.reasoning_effort, Some(ReasoningEffort::Medium));
        let req6 = recorded.get(5).ok_or("missing req 6")?;
        assert!(!req6.enable_shell_tool);
        assert_eq!(req6.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req6.messages.last().map(|m| m.content.as_str()),
            Some(DUPLICATE_LOOP_WRAP_UP_PROMPT)
        );
        Ok(())
    }

    #[test]
    fn countdown_notice_fires_once_at_two_tool_turns_remaining_before_final_turn() -> TestResult {
        let shell_turn = |id: &str, cmd: &str| ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: id.to_owned(),
                name: "shell".to_owned(),
                command: cmd.to_owned(),
                raw_arguments: None,
            }],
            usage: TokenUsage::default(),
        };
        let clean_out = |text: &str| IsolatedOutput {
            exit_code: 0,
            stdout: text.to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        };

        let client = MockLlmClient::new(vec![
            shell_turn("c1", "ls src"),
            shell_turn("c2", "sed -n '1,10p' src/a.rs"),
            shell_turn("c3", "sed -n '1,10p' src/b.rs"),
            shell_turn("c4", "sed -n '1,10p' src/c.rs"),
            ChatResponse {
                content: "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"wrapped\"]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]);
        let isolation = MockIsolation::new(vec![
            clean_out("a.rs\nb.rs\nc.rs\n"),
            clean_out("fn a() {}\n"),
            clean_out("fn b() {}\n"),
            clean_out("fn c() {}\n"),
        ]);

        let mut config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::Medium))
            .with_routine_reasoning_effort(Some(ReasoningEffort::Low));
        config.max_turns = Some(5);
        config.steer_every_turns = None;

        let result = run_shell_agent_loop(&client, &isolation, "STATIC_PREFIX", "task", &config)?;
        assert_eq!(result.turns, 5);
        assert_eq!(result.commands.len(), 4);

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 5);
        let req2 = recorded.get(1).ok_or("missing req 2")?;
        let req3 = recorded.get(2).ok_or("missing req 3")?;
        let req4 = recorded.get(3).ok_or("missing req 4")?;
        let req5 = recorded.get(4).ok_or("missing req 5")?;

        assert!(
            req2.messages
                .iter()
                .all(|m| m.content != BUDGET_COUNTDOWN_PROMPT)
        );
        assert_eq!(
            req3.messages.last().map(|m| m.content.as_str()),
            Some(BUDGET_COUNTDOWN_PROMPT)
        );
        assert_eq!(req3.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req4.messages
                .iter()
                .filter(|m| m.content == BUDGET_COUNTDOWN_PROMPT)
                .count(),
            1
        );
        assert_eq!(req4.reasoning_effort, Some(ReasoningEffort::Low));
        assert!(!req5.enable_shell_tool);
        assert_eq!(
            req5.messages.last().map(|m| m.content.as_str()),
            Some(FINAL_TURN_WRAP_UP_PROMPT)
        );
        assert_eq!(req5.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req3.messages.get(..req2.messages.len()),
            Some(req2.messages.as_slice())
        );
        assert_eq!(
            req5.messages.get(..req4.messages.len()),
            Some(req4.messages.as_slice())
        );
        Ok(())
    }

    #[test]
    fn empty_sse_stream_error_returns_empty_content_preserving_tool_history() -> TestResult {
        let client = MockLlmClient::from_results(vec![
            Ok(ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_owned(),
                    name: "shell".to_owned(),
                    command: "ls src".to_owned(),
                    raw_arguments: None,
                }],
                usage: TokenUsage {
                    input_tokens: 500,
                    output_tokens: 20,
                    cached_input_tokens: 400,
                },
            }),
            Err(LlmError::json_parse(0, crate::json::EMPTY_SSE_STREAM_ERROR)),
        ]);
        let isolation = MockIsolation::new(vec![IsolatedOutput {
            exit_code: 0,
            stdout: "auth.rs\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        }]);
        let config = AgentLoopConfig::new("grok-4.6");

        let result = run_shell_agent_loop(&client, &isolation, "sys", "user", &config)?;
        assert_eq!(result.turns, 2);
        assert_eq!(result.content, "");
        assert_eq!(result.commands.len(), 1);
        assert!(
            result
                .messages
                .iter()
                .any(|m| m.role == ChatRole::Tool && m.content.contains("auth.rs"))
        );
        Ok(())
    }

    fn decode_num_field(s: &str) -> Result<u64, String> {
        let v: serde_json::Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
        v.get("n")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| "missing integer field 'n'".to_owned())
    }

    #[test]
    fn decode_or_repair_json_handles_immediate_and_invalid_inputs() -> TestResult {
        let base = vec![ChatMessage::system("sys"), ChatMessage::user("task")];
        let config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::High));

        let idle_client = MockLlmClient::new(Vec::new());
        let (val, usage) = decode_or_repair_json(
            &idle_client,
            &base,
            "```json\n{\"n\":42}\n```",
            &config,
            "{\"n\": integer}",
            decode_num_field,
        )?;
        assert_eq!(val, 42);
        assert_eq!(usage, None);
        assert_eq!(idle_client.recorded_requests(), Vec::<ChatRequest>::new());

        let repair_usage = TokenUsage {
            input_tokens: 100,
            output_tokens: 10,
            cached_input_tokens: 90,
        };
        let repair_client = MockLlmClient::new(vec![ChatResponse {
            content: "{\"n\":7}".to_owned(),
            tool_calls: Vec::new(),
            usage: repair_usage,
        }]);
        let (val, usage) = decode_or_repair_json(
            &repair_client,
            &base,
            "{\"wrong\":true}",
            &config,
            "{\"n\": integer}",
            decode_num_field,
        )?;
        assert_eq!(val, 7);
        assert_eq!(usage, Some(repair_usage));
        let reqs = repair_client.recorded_requests();
        assert_eq!(reqs.len(), 1);
        let req = reqs.first().ok_or("missing repair request")?;
        assert!(req.json_mode);
        assert!(!req.enable_shell_tool);
        assert_eq!(req.reasoning_effort, Some(ReasoningEffort::High));
        assert_eq!(req.messages.len(), 4);
        assert_eq!(
            req.messages.get(2).map(|m| m.role),
            Some(ChatRole::Assistant)
        );
        assert!(
            req.messages
                .get(3)
                .is_some_and(|m| m.content.contains("missing integer field 'n'")
                    && m.content.contains("{\"n\": integer}"))
        );
        Ok(())
    }

    #[test]
    fn decode_or_repair_json_handles_empty_and_persistent_failure() -> TestResult {
        let base = vec![ChatMessage::system("sys"), ChatMessage::user("task")];
        let config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::High));
        let repair_usage = TokenUsage {
            input_tokens: 100,
            output_tokens: 10,
            cached_input_tokens: 90,
        };

        let empty_client = MockLlmClient::new(vec![ChatResponse {
            content: "{\"n\":9}".to_owned(),
            tool_calls: Vec::new(),
            usage: repair_usage,
        }]);
        let (val, usage) = decode_or_repair_json(
            &empty_client,
            &base,
            "   ",
            &config,
            "{\"n\": integer}",
            decode_num_field,
        )?;
        assert_eq!(val, 9);
        assert_eq!(usage, Some(repair_usage));
        let empty_reqs = empty_client.recorded_requests();
        let empty_req = empty_reqs.first().ok_or("missing empty repair request")?;
        assert_eq!(empty_req.messages.len(), 3);
        assert_eq!(
            empty_req.messages.get(2).map(|m| m.role),
            Some(ChatRole::User)
        );
        assert!(
            empty_req.messages.get(2).is_some_and(
                |m| m.content.contains("empty") && m.content.contains("{\"n\": integer}")
            )
        );

        let failing_client = MockLlmClient::new(vec![ChatResponse {
            content: "not json".to_owned(),
            tool_calls: Vec::new(),
            usage: repair_usage,
        }]);
        assert!(matches!(
            decode_or_repair_json(
                &failing_client,
                &base,
                "bad",
                &config,
                "{\"n\": integer}",
                decode_num_field
            ),
            Err(LlmError::JsonParse { .. })
        ));
        Ok(())
    }
}
