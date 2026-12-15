//! OS-agnostic command isolation port trait owned by L0 `triage-proto`.

use std::fmt;

/// Request describing a single command to run inside an isolated environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsolatedCommand {
    pub command: String,
    pub timeout_ms: Option<u64>,
    pub max_output_bytes: Option<usize>,
}

impl IsolatedCommand {
    /// Creates an [`IsolatedCommand`] with adapter-default timeout and output bounds.
    #[must_use]
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            timeout_ms: None,
            max_output_bytes: None,
        }
    }

    /// Sets an explicit wall-clock timeout in milliseconds.
    #[must_use]
    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Sets an explicit output capture cap in bytes.
    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = Some(max_output_bytes);
        self
    }

    /// Validates that `command` is non-empty and contains no NUL bytes.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError::InvalidCommand`] if `command` is blank or contains `'\0'`.
    pub fn validate(&self) -> Result<(), IsolationError> {
        if self.command.trim().is_empty() {
            return Err(IsolationError::InvalidCommand(
                "command must not be empty".to_owned(),
            ));
        }
        if self.command.contains('\0') {
            return Err(IsolationError::InvalidCommand(
                "command must not contain NUL bytes".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Captured result returned by an [`Isolation`] execution backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsolatedOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub timed_out: bool,
}

/// Errors returned when an [`Isolation`] backend cannot safely execute a command.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IsolationError {
    #[error("invalid isolated command: {0}")]
    InvalidCommand(String),
    #[error("isolation backend unavailable: {0}")]
    Unavailable(String),
    #[error("isolated command denied: {0}")]
    Denied(String),
    #[error("isolation I/O error: {0}")]
    Io(String),
}

/// L0 port trait for executing untrusted agent commands inside an isolated boundary.
pub trait Isolation: fmt::Debug + Send + Sync {
    /// Executes `request` inside the configured isolation boundary.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError`] if validation fails, no sandbox exists, policy denies
    /// execution, or process I/O fails.
    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError>;
}
