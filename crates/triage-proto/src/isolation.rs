//! OS-agnostic command isolation and action authorization port traits owned by L0 `triage-proto`.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Network egress policy enforced by an [`Isolation`] backend or proxy.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum NetworkPolicy {
    /// No external network egress (loopback inside the sandbox only).
    #[default]
    Denied,
    /// Egress restricted to explicit approved hostnames or origins enforced by the [`Isolation`] backend or proxy.
    Allowlist(Vec<String>),
    /// General public internet egress with RFC 1918, link-local, and cloud metadata IPs blocked by the [`Isolation`] backend or proxy.
    PublicNoPrivateIps,
    /// The operator explicitly disabled the sandbox. The process can access the host.
    Unrestricted,
}

/// Execution policy reported by an [`Isolation`] backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsolationPolicy {
    /// Whether ephemeral scratch space (such as `/tmp`) is writable while the repo stays read-only.
    pub writable_scratch: bool,
    /// Network egress policy enforced by the [`Isolation`] backend or proxy.
    pub network: NetworkPolicy,
}

impl IsolationPolicy {
    /// Returns the strictest default policy: read-only, offline containment.
    #[must_use]
    pub const fn read_only_offline() -> Self {
        Self {
            writable_scratch: false,
            network: NetworkPolicy::Denied,
        }
    }
}

impl Default for IsolationPolicy {
    fn default() -> Self {
        Self::read_only_offline()
    }
}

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

/// Authorization decision returned by an L0 [`Access`] gate before an action runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccessDecision {
    /// Action is permitted to proceed.
    Allow,
    /// Action is deterministically denied by authorization policy.
    Deny { reason: String },
    /// Action requires interactive human approval before proceeding.
    Ask { reason: String },
}

/// L0 port trait for host-side authorization of agent actions independent of sandbox containment.
pub trait Access: fmt::Debug + Send + Sync {
    /// Evaluates whether `action` against `resource` is allowed, denied, or requires approval.
    fn decide(&self, action: &str, resource: &str) -> AccessDecision;
}

/// Permissive [`Access`] implementation that allows every action.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllowAllAccess;

impl Access for AllowAllAccess {
    fn decide(&self, _action: &str, _resource: &str) -> AccessDecision {
        AccessDecision::Allow
    }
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
    /// Returns the read-only isolation policy granted by this [`Isolation`] backend.
    fn policy(&self) -> IsolationPolicy {
        IsolationPolicy::read_only_offline()
    }

    /// Executes `request` inside the configured isolation boundary.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError`] if validation fails, no sandbox exists, containment policy
    /// denies execution, or process I/O fails.
    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[derive(Debug)]
    struct DefaultPolicyIsolation;

    impl Isolation for DefaultPolicyIsolation {
        fn exec(&self, _request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
            Err(IsolationError::Unavailable("stub".to_owned()))
        }
    }

    #[test]
    fn isolation_policy_containment_defaults_serde_and_access_decisions() -> TestResult {
        let default_policy = IsolationPolicy::default();
        assert_eq!(default_policy, IsolationPolicy::read_only_offline());
        assert!(!default_policy.writable_scratch);
        assert_eq!(default_policy.network, NetworkPolicy::Denied);
        assert_eq!(DefaultPolicyIsolation.policy(), default_policy);

        for policy in [
            default_policy,
            IsolationPolicy {
                writable_scratch: true,
                network: NetworkPolicy::Allowlist(vec![
                    "api.github.com".to_owned(),
                    "crates.io".to_owned(),
                ]),
            },
            IsolationPolicy {
                writable_scratch: false,
                network: NetworkPolicy::PublicNoPrivateIps,
            },
        ] {
            let encoded = serde_json::to_string(&policy)?;
            let decoded: IsolationPolicy = serde_json::from_str(&encoded)?;
            assert_eq!(decoded, policy);
        }

        assert_eq!(
            AllowAllAccess.decide("shell.exec", "git status"),
            AccessDecision::Allow
        );
        for decision in [
            AccessDecision::Allow,
            AccessDecision::Deny {
                reason: "destructive command".to_owned(),
            },
            AccessDecision::Ask {
                reason: "network push".to_owned(),
            },
        ] {
            let encoded = serde_json::to_string(&decision)?;
            let decoded: AccessDecision = serde_json::from_str(&encoded)?;
            assert_eq!(decoded, decision);
        }
        Ok(())
    }
}
