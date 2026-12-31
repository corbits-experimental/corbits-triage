//! Real shell for fixed test scripts only. Never use this with a live provider.
use std::path::PathBuf;
use triage_llm::{
    ChatResponse, IsolatedCommand, IsolatedOutput, Isolation, IsolationError, TokenUsage, ToolCall,
};

#[derive(Debug)]
pub(crate) struct FixtureShell(pub(crate) PathBuf);

impl Isolation for FixtureShell {
    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        let bin = std::env::current_exe().map_err(|e| IsolationError::Io(e.to_string()))?;
        let dir = bin
            .parent()
            .and_then(std::path::Path::parent)
            .ok_or_else(|| IsolationError::Io("Missing Cargo bin dir".into()))?;
        let mut cmd = std::process::Command::new("/bin/sh");
        cmd.args(["-c", &request.command])
            .env_clear()
            .env("PATH", format!("{}:/usr/bin:/bin", dir.display()))
            .current_dir(&self.0);
        if let Some(path) = triage_llm::agent_cli::socket() {
            cmd.env("TRIAGE_SOCKET", path);
        }
        let out = cmd
            .output()
            .map_err(|e| IsolationError::Io(e.to_string()))?;
        Ok(IsolatedOutput {
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            exit_code: out.status.code().unwrap_or(-1),
            timed_out: false,
            truncated: false,
        })
    }
}

pub(crate) fn reply(command: &str, usage: TokenUsage) -> ChatResponse {
    ChatResponse {
        content: String::new(),
        tool_calls: vec![ToolCall {
            id: "call".into(),
            name: "shell".into(),
            command: command.into(),
            raw_arguments: None,
        }],
        usage,
    }
}
