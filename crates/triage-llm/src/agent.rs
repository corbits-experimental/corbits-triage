//! KV-cache-preserving multi-turn agent loop using native `OpenAI` `shell` tool calls,
//! plus shared JSON-repair synthesis helper.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::Arc;

use triage_proto::isolation::{
    Access, AccessDecision, IsolatedCommand, IsolatedOutput, Isolation, IsolationError,
};

use crate::client::{
    ChatMessage, ChatRequest, ChatResponse, LlmClient, ReasoningEffort, SHELL_TOOL_NAME,
    TokenUsage, ToolCall,
};
use crate::error::LlmError;
use crate::json::{
    extract_json_candidates, is_empty_sse_stream_error, parse_shell_command_args,
    strip_json_code_fence,
};

/// Tool feedback returned when the model repeats a previously executed shell command.
pub const DUPLICATE_COMMAND_FEEDBACK: &str = "Duplicate command skipped: you already ran this exact command and saw its output earlier in this conversation. Inspect a different resource or finish and return your final answer.";
/// Trailing user wrap-up prompt appended after consecutive all-duplicate tool turns.
pub const DUPLICATE_LOOP_WRAP_UP_PROMPT: &str = "You repeated previously executed commands. Do not run any more shell commands. Return your final structured JSON response now.";
/// Trailing user wrap-up prompt appended before the final allowed turn (`limit >= 2`).
pub const FINAL_TURN_WRAP_UP_PROMPT: &str = "You have reached the investigation turn limit. Do not request any more shell commands. Return your final structured JSON response now.";
/// Trailing user wrap-up prompt appended after consecutive turns with only invalid tool calls.
pub const INVALID_TOOL_LOOP_WRAP_UP_PROMPT: &str = "You repeatedly emitted invalid tool calls and no commands executed. Do not request any more shell commands. Return your final structured JSON response now.";
const MAX_CONSECUTIVE_DUPLICATE_TURNS: usize = 2;
const MAX_CONSECUTIVE_INVALID_TOOL_TURNS: usize = 3;
/// Trailing user check-in appended once at [`AgentLoopConfig::soft_steer_turn`].
pub const SOFT_STEER_PROMPT: &str = "Check-in: verify you have covered all high-priority targets for your task instead of looping on one item. If your evidence has converged and no concrete leads remain, stop exploring and return your final structured JSON response now; otherwise keep investigating.";

/// Configuration for [`run_shell_agent_loop`] and [`decode_or_repair_json`].
#[derive(Debug, Clone)]
pub struct AgentLoopConfig {
    pub model: String,
    pub max_turns: Option<usize>,
    pub soft_steer_turn: Option<usize>,
    pub wrap_up_turn: Option<usize>,
    pub max_tool_calls_per_turn: Option<usize>,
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
            soft_steer_turn: None,
            wrap_up_turn: None,
            max_tool_calls_per_turn: None,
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

    /// Overrides the completed-turn milestone where [`SOFT_STEER_PROMPT`] is appended.
    #[must_use]
    pub const fn with_soft_steer_turn(mut self, turn: Option<usize>) -> Self {
        self.soft_steer_turn = turn;
        self
    }

    /// Configures `max_turns`, `soft_steer_turn`, and `wrap_up_turn` with scaled defaults.
    ///
    /// When `max_turns` is `Some(limit)` and milestones are `None`, defaults come from
    /// [`default_turn_milestones`].
    #[must_use]
    pub const fn with_turn_budget(
        mut self,
        max_turns: Option<usize>,
        soft_steer: Option<usize>,
        wrap_up: Option<usize>,
    ) -> Self {
        self.max_turns = max_turns;
        if let Some(limit) = max_turns {
            let (default_steer, default_wrap) = default_turn_milestones(limit);
            self.soft_steer_turn = match soft_steer {
                Some(turn) => Some(turn),
                None => default_steer,
            };
            self.wrap_up_turn = match wrap_up {
                Some(turn) => Some(turn),
                None => default_wrap,
            };
        } else {
            self.soft_steer_turn = soft_steer;
            self.wrap_up_turn = wrap_up;
        }
        self
    }

    /// Overrides the completed-turn milestone where [`wrap_up_warning_prompt`] is appended.
    #[must_use]
    pub const fn with_wrap_up_turn(mut self, turn: Option<usize>) -> Self {
        self.wrap_up_turn = turn;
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
            ("soft_steer_turn", self.soft_steer_turn == Some(0)),
            ("wrap_up_turn", self.wrap_up_turn == Some(0)),
            (
                "max_tool_calls_per_turn",
                self.max_tool_calls_per_turn == Some(0),
            ),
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
        if self.max_turns.is_none() && self.wrap_up_turn.is_some() {
            return Err(LlmError::invalid_request(
                "agent config wrap_up_turn requires a bounded max_turns limit",
            ));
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

/// Final completion result and observability trace returned by [`run_shell_agent_loop`]
/// and [`ShellAgentSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentRunResult {
    pub content: String,
    pub turns: usize,
    pub total_usage: TokenUsage,
    pub commands: Vec<ExecutedCommand>,
    pub messages: Vec<ChatMessage>,
}

/// Validated, authorization-checked shell tool call ready for host [`Isolation`] execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentToolCall {
    pub id: String,
    pub command: IsolatedCommand,
}

/// Result of executing one [`AgentToolCall`] on the host [`Isolation`] backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentToolResult {
    pub tool_call_id: String,
    pub output: Result<IsolatedOutput, IsolationError>,
}

/// Next host action required to advance a [`ShellAgentSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentStep {
    /// Send this validated [`ChatRequest`] to an LLM provider, then call
    /// [`ShellAgentSession::apply_llm_response`].
    CallLlm(ChatRequest),
    /// Execute each validated, authorization-checked [`AgentToolCall`] inside [`Isolation`],
    /// then call [`ShellAgentSession::apply_tool_results`].
    RunTools(Vec<AgentToolCall>),
    /// Loop finished cleanly with the final response, turn count, usage, commands, and transcript.
    Done(AgentRunResult),
}

#[derive(Debug)]
enum PendingToolSlot {
    Immediate(ChatMessage),
    Pending { id: String, command: String },
}

#[derive(Debug)]
struct PendingToolTurn {
    slots: Vec<PendingToolSlot>,
    had_error: bool,
    all_dup: bool,
}

struct PlannedToolTurn {
    slots: Vec<PendingToolSlot>,
    run_calls: Vec<AgentToolCall>,
    had_error: bool,
    all_dup: bool,
}

/// Pure Sans-I/O state machine driving a KV-cache-preserving multi-turn shell agent loop.
///
/// Hosts (synchronous `ureq`/Seatbelt, async `tokio`, or `wasm32`) inspect
/// [`ShellAgentSession::next_step`], perform the requested LLM or [`Isolation`] I/O, and feed
/// results back via [`ShellAgentSession::apply_llm_response`] or
/// [`ShellAgentSession::apply_tool_results`].
#[derive(Debug)]
pub struct ShellAgentSession {
    config: AgentLoopConfig,
    messages: Vec<ChatMessage>,
    total_usage: TokenUsage,
    commands: Vec<ExecutedCommand>,
    seen_commands: HashSet<String>,
    turn: usize,
    consecutive_dups: usize,
    consecutive_invalid_tool_turns: usize,
    prev_had_error: bool,
    steered: bool,
    pending_turn: Option<PendingToolTurn>,
    step: AgentStep,
}

/// Returns the default `(soft_steer_turn, wrap_up_turn)` milestones for a bounded `max_turns` budget.
///
/// - `soft_steer_turn`: `Some(max_turns / 2)` for `max_turns >= 10` (`25` on `50`, `12` on `25`).
/// - `wrap_up_turn`: `Some(max_turns - 5)` for `max_turns >= 10` (`45` on `50`, `20` on `25`),
///   or `Some(max_turns - 2)` for `4..=9`.
#[must_use]
pub const fn default_turn_milestones(max_turns: usize) -> (Option<usize>, Option<usize>) {
    let soft_steer = if max_turns >= 10 {
        Some(max_turns / 2)
    } else {
        None
    };
    let wrap_up = if max_turns >= 10 {
        Some(max_turns.saturating_sub(5))
    } else if max_turns >= 4 {
        Some(max_turns.saturating_sub(2))
    } else {
        None
    };
    (soft_steer, wrap_up)
}

/// Formats the wrap-up warning prompt appended at [`AgentLoopConfig::wrap_up_turn`].
#[must_use]
pub fn wrap_up_warning_prompt(remaining_turns: usize) -> String {
    format!(
        "You have {remaining_turns} turn(s) left. Start wrapping up your investigation and prepare your final structured JSON response now."
    )
}

impl ShellAgentSession {
    /// Starts a new Sans-I/O shell agent session after validating `config` and `messages`.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if `config` or `messages` violate request invariants.
    pub fn start(config: AgentLoopConfig, messages: Vec<ChatMessage>) -> Result<Self, LlmError> {
        config.validate()?;
        let is_max_final = matches!(config.max_turns, Some(limit) if 1 >= limit);
        let first_request = build_turn_request(&config, &messages, is_max_final, true);
        first_request.validate()?;
        Ok(Self {
            config,
            messages,
            total_usage: TokenUsage::default(),
            commands: Vec::new(),
            seen_commands: HashSet::new(),
            turn: 1,
            consecutive_dups: 0,
            consecutive_invalid_tool_turns: 0,
            prev_had_error: false,
            steered: false,
            pending_turn: None,
            step: AgentStep::CallLlm(first_request),
        })
    }

    /// Returns the next host action required to advance this session.
    #[must_use]
    pub const fn next_step(&self) -> &AgentStep {
        &self.step
    }

    /// Advances the session with the [`ChatResponse`] produced for [`AgentStep::CallLlm`].
    ///
    /// Non-shell tool calls, per-turn cap overflows, duplicate commands, and syntactically invalid
    /// shell commands receive immediate tool feedback without entering [`AgentStep::RunTools`].
    /// Any configured [`Access`] policy is evaluated before returning [`AgentStep::RunTools`].
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if the session is not awaiting an LLM response,
    /// [`LlmError::MaxTurnsExceeded`] if the final turn emitted tool calls,
    /// [`LlmError::ApiError`] if a duplicate-loop or invalid-tool wrap-up turn emitted tool calls, or
    /// [`LlmError::SandboxViolation`] / [`LlmError::ApprovalRequired`] if [`Access`] rejects a
    /// shell command.
    pub fn apply_llm_response(&mut self, response: ChatResponse) -> Result<(), LlmError> {
        if !matches!(self.step, AgentStep::CallLlm(_)) {
            return Err(LlmError::invalid_request(
                "cannot apply LLM response while session is not awaiting an LLM turn",
            ));
        }

        let is_max_final = matches!(self.config.max_turns, Some(limit) if self.turn >= limit);
        let is_dup_wrap_up = self.consecutive_dups >= MAX_CONSECUTIVE_DUPLICATE_TURNS;
        let is_invalid_wrap_up =
            self.consecutive_invalid_tool_turns >= MAX_CONSECUTIVE_INVALID_TOOL_TURNS;

        add_usage(&mut self.total_usage, response.usage);

        if response.tool_calls.is_empty() {
            let outcome = AgentRunResult {
                content: response.content,
                turns: self.turn,
                total_usage: self.total_usage,
                commands: std::mem::take(&mut self.commands),
                messages: std::mem::take(&mut self.messages),
            };
            self.step = AgentStep::Done(outcome);
            return Ok(());
        }
        if is_max_final {
            return Err(LlmError::MaxTurnsExceeded {
                max_turns: self.config.max_turns.unwrap_or(self.turn),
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
        if is_invalid_wrap_up {
            return Err(LlmError::ApiError {
                status_code: None,
                body: "model emitted tool calls after invalid-tool loop breaker disabled tools"
                    .to_owned(),
            });
        }

        let planned =
            plan_turn_tool_calls(&self.config, &self.seen_commands, &response.tool_calls)?;

        let assistant_text = (!response.content.is_empty()).then_some(response.content);
        self.messages.push(ChatMessage::assistant_tool_calls(
            assistant_text,
            response.tool_calls,
        ));

        if planned.run_calls.is_empty() {
            for slot in planned.slots {
                if let PendingToolSlot::Immediate(msg) = slot {
                    self.messages.push(msg);
                }
            }
            return self.finish_turn(planned.had_error, planned.all_dup, false);
        }

        self.pending_turn = Some(PendingToolTurn {
            slots: planned.slots,
            had_error: planned.had_error,
            all_dup: planned.all_dup,
        });
        self.step = AgentStep::RunTools(planned.run_calls);
        Ok(())
    }

    /// Advances the session with the [`AgentToolResult`] batch produced for [`AgentStep::RunTools`].
    ///
    /// Results are matched by `tool_call_id` and recorded in the original tool-call order so
    /// hosts may execute commands sequentially or concurrently without disturbing KV-cache order.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if the session is not awaiting tool results or if any
    /// `tool_call_id` is unknown, duplicated, or missing, or maps any non-recoverable
    /// [`IsolationError`] into [`LlmError`].
    pub fn apply_tool_results(&mut self, results: Vec<AgentToolResult>) -> Result<(), LlmError> {
        if !matches!(self.step, AgentStep::RunTools(_)) {
            return Err(LlmError::invalid_request(
                "cannot apply tool results while session is not awaiting tool execution",
            ));
        }
        let Some(pending) = self.pending_turn.as_ref() else {
            return Err(LlmError::invalid_request(
                "cannot apply tool results without a pending tool batch",
            ));
        };

        let mut by_id = index_and_validate_tool_results(&pending.slots, results)?;

        let Some(pending) = self.pending_turn.take() else {
            return Err(LlmError::invalid_request(
                "cannot apply tool results without a pending tool batch",
            ));
        };
        let (mut had_error, mut all_dup, mut ran_new) = (pending.had_error, pending.all_dup, false);

        for slot in pending.slots {
            match slot {
                PendingToolSlot::Immediate(msg) => self.messages.push(msg),
                PendingToolSlot::Pending { id, command } => {
                    let Some(outcome) = by_id.get_mut(&id).and_then(VecDeque::pop_front) else {
                        return Err(LlmError::invalid_request(format!(
                            "missing tool result for tool_call_id '{id}'"
                        )));
                    };
                    match outcome {
                        Ok(output) => {
                            let normalized = command.trim();
                            if !normalized.is_empty() {
                                self.seen_commands.insert(normalized.to_owned());
                            }
                            all_dup = false;
                            ran_new = true;
                            had_error |= output.exit_code != 0 || output.timed_out;
                            self.messages.push(ChatMessage::tool_result(
                                id.clone(),
                                format_shell_tool_result(&output),
                            ));
                            self.commands.push(ExecutedCommand {
                                turn: self.turn,
                                tool_call_id: id,
                                command,
                                output,
                            });
                        }
                        Err(IsolationError::InvalidCommand(reason)) => {
                            had_error = true;
                            all_dup = false;
                            self.messages.push(ChatMessage::tool_result(
                                id,
                                format!(
                                    "Error: invalid shell command ({reason}). Provide a non-empty valid command."
                                ),
                            ));
                        }
                        Err(err) => return Err(LlmError::from(err)),
                    }
                }
            }
        }

        self.finish_turn(had_error, all_dup, ran_new)
    }

    /// Consumes a completed session and returns its [`AgentRunResult`] without cloning.
    ///
    /// # Errors
    ///
    /// Returns [`LlmError::InvalidRequest`] if the session has not yet reached [`AgentStep::Done`].
    pub fn into_result(self) -> Result<AgentRunResult, LlmError> {
        match self.step {
            AgentStep::Done(result) => Ok(result),
            AgentStep::CallLlm(_) | AgentStep::RunTools(_) => Err(LlmError::invalid_request(
                "cannot take result before agent session reaches Done",
            )),
        }
    }

    fn finish_turn(
        &mut self,
        had_error: bool,
        all_dup: bool,
        ran_new: bool,
    ) -> Result<(), LlmError> {
        if all_dup {
            self.consecutive_dups = self.consecutive_dups.saturating_add(1);
        } else if ran_new {
            self.consecutive_dups = 0;
            self.consecutive_invalid_tool_turns = 0;
        } else {
            self.consecutive_invalid_tool_turns =
                self.consecutive_invalid_tool_turns.saturating_add(1);
        }

        let next_turn = self.turn.checked_add(1).ok_or(LlmError::MaxTurnsExceeded {
            max_turns: usize::MAX,
        })?;
        let is_loop_breaker = self.consecutive_dups >= MAX_CONSECUTIVE_DUPLICATE_TURNS
            || self.consecutive_invalid_tool_turns >= MAX_CONSECUTIVE_INVALID_TOOL_TURNS;
        self.steered = if is_loop_breaker {
            false
        } else {
            append_next_turn_nudge(&self.config, self.turn, &mut self.messages)
        };
        self.prev_had_error = had_error;
        self.turn = next_turn;
        self.prepare_next_llm_turn();
        Ok(())
    }

    fn prepare_next_llm_turn(&mut self) {
        let is_dup_wrap_up = self.consecutive_dups >= MAX_CONSECUTIVE_DUPLICATE_TURNS;
        let is_invalid_wrap_up =
            self.consecutive_invalid_tool_turns >= MAX_CONSECUTIVE_INVALID_TOOL_TURNS;
        let is_max_final = matches!(self.config.max_turns, Some(limit) if self.turn >= limit);
        if is_dup_wrap_up {
            self.messages
                .push(ChatMessage::user(DUPLICATE_LOOP_WRAP_UP_PROMPT));
        } else if is_invalid_wrap_up {
            self.messages
                .push(ChatMessage::user(INVALID_TOOL_LOOP_WRAP_UP_PROMPT));
        } else if is_max_final && self.turn > 1 {
            self.messages
                .push(ChatMessage::user(FINAL_TURN_WRAP_UP_PROMPT));
        }
        let is_final = is_dup_wrap_up || is_invalid_wrap_up || is_max_final;
        let is_elevated = self.turn == 1 || self.prev_had_error || self.steered || is_final;
        let request = build_turn_request(&self.config, &self.messages, is_final, is_elevated);
        self.step = AgentStep::CallLlm(request);
    }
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
    let mut session = ShellAgentSession::start(
        config.clone(),
        vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_prompt),
        ],
    )?;

    loop {
        match session.next_step() {
            AgentStep::CallLlm(request) => {
                let response = match client.complete(request) {
                    Ok(resp) => resp,
                    Err(err) if is_empty_sse_stream_error(&err) => ChatResponse {
                        content: String::new(),
                        tool_calls: Vec::new(),
                        usage: TokenUsage::default(),
                    },
                    Err(err) => return Err(err),
                };
                session.apply_llm_response(response)?;
            }
            AgentStep::RunTools(calls) => {
                let mut results = Vec::with_capacity(calls.len());
                for call in calls {
                    let output = isolation.exec(&call.command);
                    let is_fatal = matches!(
                        output,
                        Err(IsolationError::Denied(_)
                            | IsolationError::Unavailable(_)
                            | IsolationError::Io(_))
                    );
                    results.push(AgentToolResult {
                        tool_call_id: call.id.clone(),
                        output,
                    });
                    if is_fatal {
                        break;
                    }
                }
                session.apply_tool_results(results)?;
            }
            AgentStep::Done(_) => return session.into_result(),
        }
    }
}

fn try_decode_json_response<T, F>(raw: &str, decode: &mut F) -> Result<T, String>
where
    F: FnMut(&str) -> Result<T, String>,
{
    for candidate in extract_json_candidates(raw) {
        if let Ok(val) = decode(candidate) {
            return Ok(val);
        }
    }
    decode(strip_json_code_fence(raw))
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
    let parse_err = match try_decode_json_response(previous, &mut decode) {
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
    let val = try_decode_json_response(&repaired.content, &mut decode)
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

const fn add_usage(total: &mut TokenUsage, delta: TokenUsage) {
    total.input_tokens = total.input_tokens.saturating_add(delta.input_tokens);
    total.output_tokens = total.output_tokens.saturating_add(delta.output_tokens);
    total.cached_input_tokens = total
        .cached_input_tokens
        .saturating_add(delta.cached_input_tokens);
}

fn append_next_turn_nudge(
    config: &AgentLoopConfig,
    completed_turn: usize,
    messages: &mut Vec<ChatMessage>,
) -> bool {
    let next_turn = completed_turn.saturating_add(1);
    if let Some(limit) = config.max_turns {
        if next_turn >= limit {
            return false;
        }
        if let Some(wrap_up) = config.wrap_up_turn
            && completed_turn == wrap_up
        {
            let remaining = limit.saturating_sub(completed_turn);
            messages.push(ChatMessage::user(wrap_up_warning_prompt(remaining)));
            return true;
        }
        if let Some(soft_steer) = config.soft_steer_turn
            && completed_turn == soft_steer
        {
            messages.push(ChatMessage::user(SOFT_STEER_PROMPT));
            return true;
        }
        return false;
    }
    if let Some(soft_steer) = config.soft_steer_turn
        && completed_turn == soft_steer
    {
        messages.push(ChatMessage::user(SOFT_STEER_PROMPT));
        return true;
    }
    false
}

fn resolve_shell_tool_command(call: &ToolCall) -> Result<std::borrow::Cow<'_, str>, String> {
    if let Some(raw_args) = &call.raw_arguments {
        parse_shell_command_args(raw_args).map(std::borrow::Cow::Owned).map_err(|detail| {
            format!(
                "Error: invalid shell tool arguments ({detail}); expected {{\"command\": \"...\"}}."
            )
        })
    } else {
        Ok(std::borrow::Cow::Borrowed(call.command.as_str()))
    }
}

fn build_isolated_command(
    config: &AgentLoopConfig,
    command: &str,
) -> Result<IsolatedCommand, LlmError> {
    let mut isolated_cmd = IsolatedCommand::new(command);
    if let Some(ms) = config.command_timeout_ms {
        isolated_cmd = isolated_cmd.with_timeout_ms(ms);
    }
    if let Some(bytes) = config.max_command_output_bytes {
        isolated_cmd = isolated_cmd.with_max_output_bytes(bytes);
    }
    if let Some(access) = &config.access {
        match access.decide("shell.exec", command) {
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
    Ok(isolated_cmd)
}

fn plan_turn_tool_calls(
    config: &AgentLoopConfig,
    seen_commands: &HashSet<String>,
    tool_calls: &[ToolCall],
) -> Result<PlannedToolTurn, LlmError> {
    let mut slots = Vec::with_capacity(tool_calls.len());
    let mut run_calls = Vec::new();
    let mut planned_in_turn = HashSet::new();
    let (mut had_error, mut all_dup) = (false, true);

    for (idx, call) in tool_calls.iter().enumerate() {
        if let Some(limit) = config.max_tool_calls_per_turn
            && idx >= limit
        {
            had_error = true;
            all_dup = false;
            slots.push(PendingToolSlot::Immediate(ChatMessage::tool_result(
                call.id.clone(),
                format!(
                    "Error: exceeded maximum of {limit} tool calls per turn; retry remaining commands on the next turn."
                ),
            )));
            continue;
        }
        if call.name != SHELL_TOOL_NAME {
            had_error = true;
            all_dup = false;
            slots.push(PendingToolSlot::Immediate(ChatMessage::tool_result(
                call.id.clone(),
                format!(
                    "Error: unsupported tool '{}'; only '{SHELL_TOOL_NAME}' is available.",
                    call.name
                ),
            )));
            continue;
        }
        let command_text = match resolve_shell_tool_command(call) {
            Ok(cmd) => cmd,
            Err(err_msg) => {
                had_error = true;
                all_dup = false;
                slots.push(PendingToolSlot::Immediate(ChatMessage::tool_result(
                    call.id.clone(),
                    err_msg,
                )));
                continue;
            }
        };
        let normalized = command_text.trim();
        if !normalized.is_empty()
            && (seen_commands.contains(normalized) || planned_in_turn.contains(normalized))
        {
            had_error = true;
            slots.push(PendingToolSlot::Immediate(ChatMessage::tool_result(
                call.id.clone(),
                DUPLICATE_COMMAND_FEEDBACK,
            )));
            continue;
        }
        let isolated_cmd = build_isolated_command(config, command_text.as_ref())?;
        if let Err(IsolationError::InvalidCommand(reason)) = isolated_cmd.validate() {
            had_error = true;
            all_dup = false;
            slots.push(PendingToolSlot::Immediate(ChatMessage::tool_result(
                call.id.clone(),
                format!(
                    "Error: invalid shell command ({reason}). Provide a non-empty valid command."
                ),
            )));
            continue;
        }
        if !normalized.is_empty() {
            planned_in_turn.insert(normalized.to_owned());
        }
        slots.push(PendingToolSlot::Pending {
            id: call.id.clone(),
            command: command_text.into_owned(),
        });
        run_calls.push(AgentToolCall {
            id: call.id.clone(),
            command: isolated_cmd,
        });
    }

    Ok(PlannedToolTurn {
        slots,
        run_calls,
        had_error,
        all_dup,
    })
}

fn index_and_validate_tool_results(
    slots: &[PendingToolSlot],
    results: Vec<AgentToolResult>,
) -> Result<HashMap<String, VecDeque<Result<IsolatedOutput, IsolationError>>>, LlmError> {
    let mut expected_counts: HashMap<&str, usize> = HashMap::new();
    for slot in slots {
        if let PendingToolSlot::Pending { id, .. } = slot {
            let count = expected_counts.entry(id.as_str()).or_insert(0);
            *count = count.saturating_add(1);
        }
    }

    let mut by_id: HashMap<String, VecDeque<Result<IsolatedOutput, IsolationError>>> =
        HashMap::with_capacity(expected_counts.len());
    for result in results {
        let Some(&expected) = expected_counts.get(result.tool_call_id.as_str()) else {
            return Err(LlmError::invalid_request(format!(
                "unexpected tool result for unknown tool_call_id '{}'",
                result.tool_call_id
            )));
        };
        let queue = by_id.entry(result.tool_call_id.clone()).or_default();
        if queue.len() >= expected {
            return Err(LlmError::invalid_request(format!(
                "duplicate tool result for tool_call_id '{}'",
                result.tool_call_id
            )));
        }
        queue.push_back(result.output);
    }

    let mut seen_offsets: HashMap<&str, usize> = HashMap::with_capacity(expected_counts.len());
    for slot in slots {
        if let PendingToolSlot::Pending { id, .. } = slot {
            let offset = seen_offsets.entry(id.as_str()).or_insert(0);
            let Some(outcome) = by_id.get(id.as_str()).and_then(|q| q.get(*offset)) else {
                return Err(LlmError::invalid_request(format!(
                    "missing tool result for tool_call_id '{id}'"
                )));
            };
            if let Err(err) = outcome
                && !matches!(err, IsolationError::InvalidCommand(_))
            {
                return Err(LlmError::from(err.clone()));
            }
            *offset = offset.saturating_add(1);
        }
    }

    Ok(by_id)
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
            max_turns: None,
            soft_steer_turn: Some(2),
            wrap_up_turn: None,
            max_tool_calls_per_turn: None,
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
        assert!(req2.messages.iter().all(|m| m.content != SOFT_STEER_PROMPT));
        let req3 = recorded.get(2).ok_or("missing req 3")?;
        let last_msg = req3
            .messages
            .last()
            .ok_or("missing last message on turn 3")?;
        assert_eq!(last_msg.role, ChatRole::User);
        assert_eq!(last_msg.content, SOFT_STEER_PROMPT);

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

        for bad_milestone in [
            AgentLoopConfig::new("qwen2.5-coder").with_soft_steer_turn(Some(0)),
            AgentLoopConfig::new("qwen2.5-coder").with_wrap_up_turn(Some(0)),
            AgentLoopConfig::new("qwen2.5-coder").with_wrap_up_turn(Some(5)),
        ] {
            assert!(matches!(
                run_shell_agent_loop(&client, &isolation, "sys", "user", &bad_milestone),
                Err(LlmError::InvalidRequest { .. })
            ));
        }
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
        config.soft_steer_turn = Some(2);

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
        assert!(req3.messages.iter().all(|m| m.content != SOFT_STEER_PROMPT));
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

        let config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::Medium))
            .with_routine_reasoning_effort(Some(ReasoningEffort::Low))
            .with_turn_budget(Some(9), Some(6), None)
            .with_wrap_up_turn(None);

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
    fn small_turn_budget_emits_wrap_up_warning_once_before_final_turn() -> TestResult {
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

        let config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::Medium))
            .with_routine_reasoning_effort(Some(ReasoningEffort::Low))
            .with_turn_budget(Some(5), None, None);
        assert_eq!(config.soft_steer_turn, None);
        assert_eq!(config.wrap_up_turn, Some(3));

        let result = run_shell_agent_loop(&client, &isolation, "STATIC_PREFIX", "task", &config)?;
        assert_eq!(result.turns, 5);
        assert_eq!(result.commands.len(), 4);

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 5);
        let req2 = recorded.get(1).ok_or("missing req 2")?;
        let req3 = recorded.get(2).ok_or("missing req 3")?;
        let req4 = recorded.get(3).ok_or("missing req 4")?;
        let req5 = recorded.get(4).ok_or("missing req 5")?;

        let expected_wrap_up = wrap_up_warning_prompt(2);
        assert!(
            req3.messages
                .iter()
                .all(|m| m.content != expected_wrap_up && m.content != SOFT_STEER_PROMPT)
        );
        assert_eq!(req3.reasoning_effort, Some(ReasoningEffort::Low));
        assert_eq!(
            req4.messages.last().map(|m| m.content.as_str()),
            Some(expected_wrap_up.as_str())
        );
        assert_eq!(req4.reasoning_effort, Some(ReasoningEffort::Medium));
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

    fn test_tool_call(id: &str, name: &str, cmd: &str) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            command: cmd.to_owned(),
            raw_arguments: None,
        }
    }

    fn test_chat_response(
        content: &str,
        tool_calls: Vec<ToolCall>,
        tokens: (u64, u64, u64),
    ) -> ChatResponse {
        ChatResponse {
            content: content.to_owned(),
            tool_calls,
            usage: TokenUsage {
                input_tokens: tokens.0,
                output_tokens: tokens.1,
                cached_input_tokens: tokens.2,
            },
        }
    }

    #[test]
    fn sans_io_session_drives_multi_turn_loop_without_client_or_isolation_traits() -> TestResult {
        assert!(matches!(
            ShellAgentSession::start(AgentLoopConfig::new("qwen3-coder"), Vec::new()),
            Err(LlmError::InvalidRequest { .. })
        ));

        let mut config = AgentLoopConfig::new("qwen3-coder");
        config.max_turns = Some(4);
        config.command_timeout_ms = Some(10_000);
        config.max_command_output_bytes = Some(4_096);

        let mut session = ShellAgentSession::start(
            config,
            vec![
                ChatMessage::system("STATIC_SANS_IO_PREFIX"),
                ChatMessage::user("Audit src/lib.rs."),
            ],
        )?;
        assert!(matches!(
            session.apply_tool_results(Vec::new()),
            Err(LlmError::InvalidRequest { .. })
        ));
        let AgentStep::CallLlm(req1) = session.next_step() else {
            return Err("expected turn 1 CallLlm".into());
        };
        assert!(req1.enable_shell_tool);

        session.apply_llm_response(test_chat_response(
            "",
            vec![
                test_tool_call("call_1", "shell", "ls src"),
                test_tool_call("call_2", "read_file", ""),
            ],
            (1000, 20, 800),
        ))?;
        let AgentStep::RunTools(calls) = session.next_step() else {
            return Err("expected RunTools after turn 1".into());
        };
        assert_eq!(calls.len(), 1);
        let first = calls.first().ok_or("missing validated tool call")?;
        assert_eq!(first.id, "call_1");
        assert_eq!(first.command.command, "ls src");
        assert_eq!(first.command.timeout_ms, Some(10_000));
        assert_eq!(first.command.max_output_bytes, Some(4_096));

        session.apply_tool_results(vec![AgentToolResult {
            tool_call_id: "call_1".to_owned(),
            output: Ok(IsolatedOutput {
                exit_code: 0,
                stdout: "lib.rs\n".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            }),
        }])?;
        let AgentStep::CallLlm(req2) = session.next_step() else {
            return Err("expected turn 2 CallLlm".into());
        };
        assert_eq!(
            req2.messages.get(3).and_then(|m| m.tool_call_id.as_deref()),
            Some("call_1")
        );
        assert_eq!(
            req2.messages.get(4).and_then(|m| m.tool_call_id.as_deref()),
            Some("call_2")
        );
        assert_eq!(
            req2.messages.last().and_then(|m| m.tool_call_id.as_deref()),
            Some("call_2")
        );

        // Duplicate command resolves internally without emitting RunTools.
        session.apply_llm_response(test_chat_response(
            "",
            vec![test_tool_call("call_dup", "shell", "ls src")],
            (1100, 10, 950),
        ))?;
        let AgentStep::CallLlm(req3) = session.next_step() else {
            return Err("expected turn 3 CallLlm after internal duplicate feedback".into());
        };
        assert_eq!(
            req3.messages.last().map(|m| m.content.as_str()),
            Some(DUPLICATE_COMMAND_FEEDBACK)
        );

        session.apply_llm_response(test_chat_response(
            "{\"findings\":[]}",
            Vec::new(),
            (1200, 15, 1050),
        ))?;
        assert!(matches!(session.next_step(), AgentStep::Done(_)));
        assert!(matches!(
            session.apply_llm_response(test_chat_response("", Vec::new(), (0, 0, 0))),
            Err(LlmError::InvalidRequest { .. })
        ));

        let outcome = session.into_result()?;
        assert_eq!(outcome.content, "{\"findings\":[]}");
        assert_eq!(outcome.turns, 3);
        assert_eq!(outcome.commands.len(), 1);
        assert_eq!(outcome.total_usage.input_tokens, 3300);
        assert_eq!(outcome.total_usage.output_tokens, 45);
        assert_eq!(outcome.total_usage.cached_input_tokens, 2800);
        assert_eq!(
            outcome.messages.first().map(|m| m.content.as_str()),
            Some("STATIC_SANS_IO_PREFIX")
        );
        Ok(())
    }

    #[test]
    fn turn_budget_25_45_50_emits_only_soft_steer_wrap_up_and_final_prompts() -> TestResult {
        let mut responses: Vec<ChatResponse> = (1..=49)
            .map(|turn| {
                test_chat_response(
                    "",
                    vec![test_tool_call(
                        &format!("c{turn}"),
                        "shell",
                        &format!("sed -n '{turn}p' src/lib.rs"),
                    )],
                    (100, 10, 80),
                )
            })
            .collect();
        responses.push(test_chat_response(
            "{\"findings\":[],\"ruled_out\":[],\"notes\":[\"done\"]}",
            Vec::new(),
            (120, 20, 100),
        ));
        let outputs: Vec<IsolatedOutput> = (1..=49)
            .map(|turn| IsolatedOutput {
                exit_code: 0,
                stdout: format!("line {turn}\n"),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            })
            .collect();

        let client = MockLlmClient::new(responses);
        let isolation = MockIsolation::new(outputs);
        let config = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::Medium))
            .with_routine_reasoning_effort(Some(ReasoningEffort::Low))
            .with_turn_budget(Some(50), None, None);
        assert_eq!(config.soft_steer_turn, Some(25));
        assert_eq!(config.wrap_up_turn, Some(45));

        let result = run_shell_agent_loop(&client, &isolation, "STATIC_PREFIX", "task", &config)?;
        assert_eq!(result.turns, 50);
        assert_eq!(result.commands.len(), 49);

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 50);

        // Turn 26 (index 25, after completed_turn 25): non-pushy soft check-in.
        let req26 = recorded.get(25).ok_or("missing turn 26")?;
        assert!(req26.enable_shell_tool);
        assert_eq!(req26.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req26.messages.last().map(|m| m.content.as_str()),
            Some(SOFT_STEER_PROMPT)
        );

        // Routine turn 27 stays at routine effort without extra nudges.
        let req27 = recorded.get(26).ok_or("missing turn 27")?;
        assert_eq!(req27.reasoning_effort, Some(ReasoningEffort::Low));
        assert_eq!(req27.messages.last().map(|m| m.role), Some(ChatRole::Tool));

        // Turn 46 (index 45, after completed_turn 45): 5-turn wrap-up warning.
        let req46 = recorded.get(45).ok_or("missing turn 46")?;
        let expected_wrap_up = wrap_up_warning_prompt(5);
        assert!(req46.enable_shell_tool);
        assert_eq!(req46.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req46.messages.last().map(|m| m.content.as_str()),
            Some(expected_wrap_up.as_str())
        );

        // Turn 50 (index 49): final wrap-up with shell disabled.
        let req50 = recorded.get(49).ok_or("missing turn 50")?;
        assert!(!req50.enable_shell_tool);
        assert_eq!(req50.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req50.messages.last().map(|m| m.content.as_str()),
            Some(FINAL_TURN_WRAP_UP_PROMPT)
        );

        // Exactly 4 user messages total across 50 turns: initial task + 25 + 45 + 50.
        let user_messages: Vec<&str> = req50
            .messages
            .iter()
            .filter(|m| m.role == ChatRole::User)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(
            user_messages,
            vec![
                "task",
                SOFT_STEER_PROMPT,
                expected_wrap_up.as_str(),
                FINAL_TURN_WRAP_UP_PROMPT,
            ]
        );
        Ok(())
    }

    #[test]
    fn turn_budget_scales_for_large_verifier_and_small_limits() -> TestResult {
        let large = AgentLoopConfig::new("m").with_turn_budget(Some(100), None, None);
        assert_eq!(
            (large.max_turns, large.soft_steer_turn, large.wrap_up_turn),
            (Some(100), Some(50), Some(95))
        );

        let custom = AgentLoopConfig::new("m").with_turn_budget(Some(100), Some(40), Some(90));
        assert_eq!(
            (
                custom.max_turns,
                custom.soft_steer_turn,
                custom.wrap_up_turn
            ),
            (Some(100), Some(40), Some(90))
        );

        let verifier = AgentLoopConfig::new("m").with_turn_budget(Some(25), None, None);
        assert_eq!(
            (
                verifier.max_turns,
                verifier.soft_steer_turn,
                verifier.wrap_up_turn
            ),
            (Some(25), Some(12), Some(20))
        );

        let tiny = AgentLoopConfig::new("m").with_turn_budget(Some(3), None, None);
        assert_eq!(
            (tiny.max_turns, tiny.soft_steer_turn, tiny.wrap_up_turn),
            (Some(3), None, None)
        );

        // Run a 25-turn verifier loop and verify 12 / 20 / 25 milestones fire accurately.
        let mut responses: Vec<ChatResponse> = (1..=24)
            .map(|turn| {
                test_chat_response(
                    "",
                    vec![test_tool_call(
                        &format!("v{turn}"),
                        "shell",
                        &format!("sed -n '{turn}p' src/lib.rs"),
                    )],
                    (100, 10, 80),
                )
            })
            .collect();
        responses.push(test_chat_response(
            "{\"verdicts\":[]}",
            Vec::new(),
            (120, 20, 100),
        ));
        let outputs: Vec<IsolatedOutput> = (1..=24)
            .map(|turn| IsolatedOutput {
                exit_code: 0,
                stdout: format!("line {turn}\n"),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            })
            .collect();

        let client = MockLlmClient::new(responses);
        let isolation = MockIsolation::new(outputs);
        let result =
            run_shell_agent_loop(&client, &isolation, "STATIC_PREFIX", "verify", &verifier)?;
        assert_eq!(result.turns, 25);

        let recorded = client.recorded_requests();
        assert_eq!(
            recorded
                .get(12)
                .and_then(|r| r.messages.last())
                .map(|m| m.content.as_str()),
            Some(SOFT_STEER_PROMPT)
        );
        let expected_wrap_up = wrap_up_warning_prompt(5);
        assert_eq!(
            recorded
                .get(20)
                .and_then(|r| r.messages.last())
                .map(|m| m.content.as_str()),
            Some(expected_wrap_up.as_str())
        );
        assert_eq!(
            recorded
                .get(24)
                .and_then(|r| r.messages.last())
                .map(|m| m.content.as_str()),
            Some(FINAL_TURN_WRAP_UP_PROMPT)
        );
        Ok(())
    }

    fn scripted_shell_turns(
        tool_turns: usize,
        prefix: &str,
        final_json: &str,
    ) -> (MockLlmClient, MockIsolation) {
        let mut responses: Vec<ChatResponse> = (1..=tool_turns)
            .map(|turn| {
                test_chat_response(
                    "",
                    vec![test_tool_call(
                        &format!("{prefix}{turn}"),
                        "shell",
                        &format!("sed -n '{turn}p' src/lib.rs"),
                    )],
                    (100, 10, 80),
                )
            })
            .collect();
        responses.push(test_chat_response(final_json, Vec::new(), (120, 20, 100)));
        let outputs: Vec<IsolatedOutput> = (1..=tool_turns)
            .map(|turn| IsolatedOutput {
                exit_code: 0,
                stdout: format!("line {turn}\n"),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            })
            .collect();
        (MockLlmClient::new(responses), MockIsolation::new(outputs))
    }

    #[test]
    fn unbounded_turn_budget_honors_soft_steer_without_unrequested_nudges() -> TestResult {
        assert_eq!(default_turn_milestones(50), (Some(25), Some(45)));
        assert_eq!(default_turn_milestones(25), (Some(12), Some(20)));
        assert_eq!(default_turn_milestones(5), (None, Some(3)));
        assert_eq!(default_turn_milestones(3), (None, None));

        // Case 1: max_turns = None, soft_steer_turn = None -> zero nudges across 30 turns.
        let no_steer_cfg = AgentLoopConfig::new("qwen4-35b-a3b").with_turn_budget(None, None, None);
        assert_eq!(
            (
                no_steer_cfg.max_turns,
                no_steer_cfg.soft_steer_turn,
                no_steer_cfg.wrap_up_turn,
            ),
            (None, None, None)
        );
        let (client_30, isolation_30) = scripted_shell_turns(29, "u", "{\"findings\":[]}");
        let result_30 = run_shell_agent_loop(
            &client_30,
            &isolation_30,
            "STATIC_PREFIX",
            "task",
            &no_steer_cfg,
        )?;
        assert_eq!(result_30.turns, 30);
        let recorded_30 = client_30.recorded_requests();
        let last_30 = recorded_30.last().ok_or("missing turn 30")?;
        let users_30: Vec<&str> = last_30
            .messages
            .iter()
            .filter(|m| m.role == ChatRole::User)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(users_30, vec!["task"]);

        // Case 2: max_turns = None, soft_steer_turn = Some(40) -> SOFT_STEER_PROMPT once at turn 40, never at 25.
        let steer_40_cfg = AgentLoopConfig::new("qwen4-35b-a3b")
            .with_reasoning_effort(Some(ReasoningEffort::Medium))
            .with_routine_reasoning_effort(Some(ReasoningEffort::Low))
            .with_turn_budget(None, Some(40), None);
        assert_eq!(
            (steer_40_cfg.max_turns, steer_40_cfg.soft_steer_turn),
            (None, Some(40))
        );
        let (client_42, isolation_42) = scripted_shell_turns(41, "s", "{\"findings\":[]}");
        let result_42 = run_shell_agent_loop(
            &client_42,
            &isolation_42,
            "STATIC_PREFIX",
            "task",
            &steer_40_cfg,
        )?;
        assert_eq!(result_42.turns, 42);
        let recorded_42 = client_42.recorded_requests();

        let req26 = recorded_42.get(25).ok_or("missing turn 26")?;
        assert_eq!(req26.reasoning_effort, Some(ReasoningEffort::Low));
        assert_eq!(req26.messages.last().map(|m| m.role), Some(ChatRole::Tool));

        let req41 = recorded_42.get(40).ok_or("missing turn 41")?;
        assert!(req41.enable_shell_tool);
        assert_eq!(req41.reasoning_effort, Some(ReasoningEffort::Medium));
        assert_eq!(
            req41.messages.last().map(|m| m.content.as_str()),
            Some(SOFT_STEER_PROMPT)
        );

        let last_42 = recorded_42.last().ok_or("missing turn 42")?;
        let users_42: Vec<&str> = last_42
            .messages
            .iter()
            .filter(|m| m.role == ChatRole::User)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(users_42, vec!["task", SOFT_STEER_PROMPT]);
        Ok(())
    }

    #[test]
    fn malformed_shell_tool_arguments_return_immediate_error_for_self_correction() -> TestResult {
        let client = MockLlmClient::new(vec![
            ChatResponse {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_malformed".to_owned(),
                    name: "shell".to_owned(),
                    command: String::new(),
                    raw_arguments: Some("{\"wrong_key\":\"git status\"}".to_owned()),
                }],
                usage: TokenUsage::default(),
            },
            ChatResponse {
                content: String::new(),
                tool_calls: vec![test_tool_call("call_fixed", "shell", "git status")],
                usage: TokenUsage::default(),
            },
            ChatResponse {
                content: "{\"findings\":[]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]);
        let isolation = MockIsolation::new(vec![IsolatedOutput {
            exit_code: 0,
            stdout: "clean\n".to_owned(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
        }]);
        let cfg = AgentLoopConfig::new("qwen3-coder");
        let res = run_shell_agent_loop(&client, &isolation, "SYS", "TASK", &cfg)?;
        assert_eq!(res.turns, 3);
        assert_eq!(res.commands.len(), 1);
        assert_eq!(res.content, "{\"findings\":[]}");
        let req2 = client
            .recorded_requests()
            .get(1)
            .cloned()
            .ok_or("missing turn 2 request")?;
        let err_msg = req2
            .messages
            .iter()
            .find(|m| {
                m.role == ChatRole::Tool && m.tool_call_id.as_deref() == Some("call_malformed")
            })
            .ok_or("missing tool error message")?;
        assert!(err_msg.content.contains("invalid shell tool arguments"));
        assert!(err_msg.content.contains("{\"command\": \"...\"}"));
        Ok(())
    }

    #[test]
    fn repeated_malformed_tool_calls_break_out_after_three_turns_when_unbounded() -> TestResult {
        let invalid_turn = |id: &str| ChatResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: id.to_owned(),
                name: "shell".to_owned(),
                command: String::new(),
                raw_arguments: Some("{\"cmd\":\"ls\"}".to_owned()),
            }],
            usage: TokenUsage::default(),
        };
        let client = MockLlmClient::new(vec![
            invalid_turn("bad_1"),
            invalid_turn("bad_2"),
            invalid_turn("bad_3"),
            ChatResponse {
                content: "{\"findings\":[]}".to_owned(),
                tool_calls: Vec::new(),
                usage: TokenUsage::default(),
            },
        ]);
        let isolation = MockIsolation::new(Vec::new());
        let cfg = AgentLoopConfig::new("qwen3-coder");
        assert!(cfg.max_turns.is_none());

        let res = run_shell_agent_loop(&client, &isolation, "SYS", "TASK", &cfg)?;
        assert_eq!(res.turns, 4);
        assert_eq!(res.commands.len(), 0);
        assert_eq!(res.content, "{\"findings\":[]}");

        let recorded = client.recorded_requests();
        assert_eq!(recorded.len(), 4);
        assert!(recorded.first().is_some_and(|r| r.enable_shell_tool));
        assert!(recorded.get(1).is_some_and(|r| r.enable_shell_tool));
        assert!(recorded.get(2).is_some_and(|r| r.enable_shell_tool));
        let wrap_up_req = recorded.get(3).ok_or("missing turn 4 request")?;
        assert!(
            !wrap_up_req.enable_shell_tool,
            "tools must be disabled after 3 consecutive invalid tool turns"
        );
        assert_eq!(
            wrap_up_req.messages.last().map(|m| m.content.as_str()),
            Some(INVALID_TOOL_LOOP_WRAP_UP_PROMPT)
        );
        Ok(())
    }

    #[test]
    fn decode_or_repair_json_selects_schema_matching_candidate_before_trailing_example()
    -> TestResult {
        #[derive(serde::Deserialize, Debug, PartialEq, Eq)]
        struct TargetPayload {
            findings: Vec<String>,
        }

        let client = MockLlmClient::new(Vec::new());
        let cfg = AgentLoopConfig::new("qwen3-coder");
        let with_trailing_example = "\
Review output:
```json
{\"findings\":[\"real-bug\"]}
```
For example, a fixed config looks like:
```json
{\"port\":8080}
```";
        let (decoded, repair_usage) = decode_or_repair_json(
            &client,
            &[],
            with_trailing_example,
            &cfg,
            "{\"findings\":[]}",
            |raw| serde_json::from_str::<TargetPayload>(raw).map_err(|e| e.to_string()),
        )?;
        assert_eq!(
            decoded,
            TargetPayload {
                findings: vec!["real-bug".to_owned()]
            }
        );
        assert!(repair_usage.is_none());

        let draft_then_revised = "\
Initial draft:
```json
{\"findings\":[\"draft-bug\"]}
```
Final output:
```json
{\"findings\":[\"final-bug\"]}
```";
        let (revised, revised_usage) = decode_or_repair_json(
            &client,
            &[],
            draft_then_revised,
            &cfg,
            "{\"findings\":[]}",
            |raw| serde_json::from_str::<TargetPayload>(raw).map_err(|e| e.to_string()),
        )?;
        assert_eq!(
            revised,
            TargetPayload {
                findings: vec!["final-bug".to_owned()]
            }
        );
        assert!(revised_usage.is_none());
        assert_eq!(client.recorded_requests().len(), 0);
        Ok(())
    }
}
