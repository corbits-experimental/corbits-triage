//! Unified error type for LLM inference, JSON decoding, isolated tools, and agent loops.

use std::io;

use triage_proto::isolation::IsolationError;

/// Error returned by LLM clients, typed JSON codecs, isolated tools, and agent loops.
#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("invalid LLM endpoint '{url}': {reason}")]
    InvalidEndpoint { url: String, reason: &'static str },
    #[error("invalid LLM request: {reason}")]
    InvalidRequest { reason: String },
    #[error("LLM transport error ({context}): {detail}")]
    Transport { context: String, detail: String },
    #[error(
        "LLM API error{}: {body}",
        status_code.map_or_else(String::new, |c| format!(" (HTTP {c})"))
    )]
    ApiError {
        status_code: Option<u16>,
        body: String,
    },
    #[error("LLM response exceeded safety limit of {limit} bytes")]
    ResponseLimitExceeded { limit: usize },
    #[error("JSON parse error at byte {offset}: {detail}")]
    JsonParse { offset: usize, detail: String },
    #[error("mock has no remaining scripted responses")]
    MockExhausted,
    #[error("Agent stopped before triage done. Retry the unfinished stage.")]
    IncompleteStage,
    #[error(
        "{}",
        if path.is_empty() {
            format!("sandbox violation: {reason}")
        } else {
            format!("sandbox rejected path '{path}': {reason}")
        }
    )]
    SandboxViolation { path: String, reason: String },
    #[error("isolation backend unavailable: {reason}")]
    SandboxUnavailable { reason: String },
    #[error("human approval required: {reason}")]
    ApprovalRequired { reason: String },
    #[error(
        "The remaining task exceeds the model context window. Use a larger window or narrow the input."
    )]
    ContextOverflow,
    #[error("agent loop exceeded maximum of {max_turns} turns")]
    MaxTurnsExceeded { max_turns: usize },
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: io::Error,
    },
}

impl LlmError {
    // The same error can arrive as HTTP JSON or inside a successful stream.
    pub(crate) fn context_rejected(error: &serde_json::Value) -> bool {
        let error = error.get("error").unwrap_or(error);
        if let Some(code) = error["code"].as_str() {
            return code == "context_length_exceeded";
        }
        if error["type"] == "context_length_exceeded" {
            return true;
        }
        // Muse reports only a numeric HTTP code.
        error["message"].as_str().is_some_and(|message| {
            message.starts_with("Input length (")
                && message.contains("exceeds the maximum allowed length")
                && message.contains("maximum context length")
        })
    }

    #[cfg(feature = "native")]
    pub(crate) fn invalid_endpoint(url: &str, reason: &'static str) -> Self {
        Self::InvalidEndpoint {
            url: url.to_owned(),
            reason,
        }
    }

    pub(crate) fn invalid_request(reason: impl Into<String>) -> Self {
        Self::InvalidRequest {
            reason: reason.into(),
        }
    }

    /// Constructs a [`Self::JsonParse`] error at byte `offset` with `detail`.
    #[must_use]
    pub fn json_parse(offset: usize, detail: impl Into<String>) -> Self {
        Self::JsonParse {
            offset,
            detail: detail.into(),
        }
    }

    pub(crate) fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

impl From<IsolationError> for LlmError {
    fn from(err: IsolationError) -> Self {
        match err {
            IsolationError::InvalidCommand(reason) => Self::InvalidRequest { reason },
            IsolationError::Unavailable(reason) => Self::SandboxUnavailable { reason },
            IsolationError::Denied(reason) => Self::SandboxViolation {
                path: String::new(),
                reason,
            },
            IsolationError::Io(detail) => {
                Self::io("isolation execution failed", io::Error::other(detail))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_isolation_error_maps_all_variants() {
        let invalid = LlmError::from(IsolationError::InvalidCommand("empty".to_owned()));
        assert!(matches!(
            invalid,
            LlmError::InvalidRequest { ref reason } if reason == "empty"
        ));

        let unavailable = LlmError::from(IsolationError::Unavailable("no backend".to_owned()));
        assert!(matches!(
            unavailable,
            LlmError::SandboxUnavailable { ref reason } if reason == "no backend"
        ));
        assert!(unavailable.to_string().contains("no backend"));

        let denied = LlmError::from(IsolationError::Denied("network blocked".to_owned()));
        assert!(matches!(
            denied,
            LlmError::SandboxViolation { ref path, ref reason }
                if path.is_empty() && reason == "network blocked"
        ));
        assert!(denied.to_string().contains("network blocked"));

        let io_err = LlmError::from(IsolationError::Io("pipe closed".to_owned()));
        assert!(matches!(io_err, LlmError::Io { .. }));
        assert!(io_err.to_string().contains("pipe closed"));
    }
}
