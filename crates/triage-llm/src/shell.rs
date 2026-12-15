//! Deterministic in-memory [`Isolation`] test double for offline agentic tests.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy,
};

#[derive(Debug)]
struct MockIsolationState {
    scripted: VecDeque<Result<IsolatedOutput, IsolationError>>,
    recorded: Vec<IsolatedCommand>,
}

/// Deterministic scripted [`Isolation`] adapter for offline tests.
#[derive(Debug)]
pub struct MockIsolation {
    state: Mutex<MockIsolationState>,
    policy: IsolationPolicy,
}

impl MockIsolation {
    /// Creates a mock isolation backend preloaded with successful [`IsolatedOutput`] responses.
    #[must_use]
    pub fn new(outputs: Vec<IsolatedOutput>) -> Self {
        Self::from_results(outputs.into_iter().map(Ok).collect())
    }

    /// Creates a mock isolation backend preloaded with scripted outcomes.
    #[must_use]
    pub fn from_results(results: Vec<Result<IsolatedOutput, IsolationError>>) -> Self {
        Self {
            state: Mutex::new(MockIsolationState {
                scripted: results.into_iter().collect(),
                recorded: Vec::new(),
            }),
            policy: IsolationPolicy::read_only_offline(),
        }
    }

    /// Overrides the [`IsolationPolicy`] returned by [`Isolation::policy`].
    #[must_use]
    pub fn with_policy(mut self, policy: IsolationPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Returns a cloned snapshot of all [`IsolatedCommand`] requests dispatched so far.
    #[must_use]
    pub fn recorded_commands(&self) -> Vec<IsolatedCommand> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .recorded
            .clone()
    }

    /// Returns a snapshot of all command strings dispatched so far, in arrival order.
    #[must_use]
    pub fn recorded_command_strings(&self) -> Vec<String> {
        self.recorded_commands()
            .into_iter()
            .map(|c| c.command)
            .collect()
    }

    /// Returns the number of scripted outputs still queued.
    #[must_use]
    pub fn remaining_outputs(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .scripted
            .len()
    }
}

impl Isolation for MockIsolation {
    fn policy(&self) -> IsolationPolicy {
        self.policy.clone()
    }

    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        request.validate()?;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.recorded.push(request.clone());
        guard.scripted.pop_front().unwrap_or_else(|| {
            Err(IsolationError::Unavailable(
                "mock isolation has no remaining scripted outputs".to_owned(),
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn mock_isolation_replays_outputs_records_commands_and_validates_input() -> TestResult {
        let mock = MockIsolation::new(vec![
            IsolatedOutput {
                exit_code: 0,
                stdout: "src/lib.rs\n".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
            },
            IsolatedOutput {
                exit_code: 1,
                stdout: String::new(),
                stderr: "pattern not found\n".to_owned(),
                truncated: false,
                timed_out: false,
            },
        ]);

        let cmd1 = IsolatedCommand::new("ls src")
            .with_timeout_ms(5_000)
            .with_max_output_bytes(4_096);
        let out1 = mock.exec(&cmd1)?;
        assert_eq!(out1.exit_code, 0);
        assert_eq!(out1.stdout, "src/lib.rs\n");
        assert_eq!(mock.remaining_outputs(), 1);

        let cmd2 = IsolatedCommand::new("rg missing");
        let out2 = mock.exec(&cmd2)?;
        assert_eq!(out2.exit_code, 1);
        assert_eq!(mock.remaining_outputs(), 0);

        let cmd3 = IsolatedCommand::new("pwd");
        assert!(matches!(
            mock.exec(&cmd3),
            Err(IsolationError::Unavailable(_))
        ));
        assert_eq!(mock.recorded_commands(), vec![cmd1, cmd2, cmd3]);
        assert_eq!(
            mock.recorded_command_strings(),
            vec!["ls src", "rg missing", "pwd"]
        );

        assert!(matches!(
            mock.exec(&IsolatedCommand::new("   ")),
            Err(IsolationError::InvalidCommand(_))
        ));
        assert!(matches!(
            mock.exec(&IsolatedCommand::new("echo hi\0there")),
            Err(IsolationError::InvalidCommand(_))
        ));
        Ok(())
    }

    #[test]
    fn mock_isolation_replays_scripted_errors_and_reports_policy() {
        let custom_policy = IsolationPolicy {
            writable_scratch: true,
            network: triage_proto::isolation::NetworkPolicy::Allowlist(vec![
                "api.github.com".to_owned(),
            ]),
        };
        assert_eq!(
            MockIsolation::new(Vec::new()).policy(),
            IsolationPolicy::read_only_offline()
        );

        let mock = MockIsolation::from_results(vec![
            Err(IsolationError::Denied("policy denied".to_owned())),
            Err(IsolationError::Io("broken pipe".to_owned())),
        ])
        .with_policy(custom_policy.clone());
        assert_eq!(mock.policy(), custom_policy);

        assert!(matches!(
            mock.exec(&IsolatedCommand::new("curl example.com")),
            Err(IsolationError::Denied(msg)) if msg == "policy denied"
        ));
        assert!(matches!(
            mock.exec(&IsolatedCommand::new("ls")),
            Err(IsolationError::Io(msg)) if msg == "broken pipe"
        ));
    }
}
