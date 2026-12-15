//! Domain-agnostic L1 library for LLM-backed Triage plugins.

pub mod agent;
pub mod client;
pub mod error;
pub mod json;
pub mod prefix;
pub mod shell;

pub use agent::{
    AgentLoopConfig, AgentRunResult, AgentStep, AgentToolCall, AgentToolResult,
    BUDGET_COUNTDOWN_PROMPT, CONVERGENCE_STEER_PROMPT, DUPLICATE_COMMAND_FEEDBACK,
    DUPLICATE_LOOP_WRAP_UP_PROMPT, ExecutedCommand, FINAL_TURN_WRAP_UP_PROMPT,
    PROGRESS_STEER_PROMPT, STEER_WRAP_UP_PROMPT, ShellAgentSession, decode_or_repair_json,
    run_shell_agent_loop,
};
#[cfg(feature = "native")]
pub use client::OpenAiCompatClient;
pub use client::{
    ChatMessage, ChatRequest, ChatResponse, ChatRole, LlmClient, MockLlmClient, ReasoningEffort,
    TokenUsage, ToolCall,
};
pub use error::LlmError;
pub use json::{
    SseStreamDecoder, decode_chat_response, decode_sse_chat_response, encode_chat_request,
    strip_json_code_fence,
};
pub use prefix::{build_shared_prefix, extend_prefix};
pub use shell::MockIsolation;
pub use triage_proto::isolation::{
    Access, AccessDecision, AllowAllAccess, IsolatedCommand, IsolatedOutput, Isolation,
    IsolationError, IsolationPolicy, NetworkPolicy,
};
