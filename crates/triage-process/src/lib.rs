//! Host support for command isolation plugins.
pub mod worktree;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::run_child_bounded;

/// A private temporary directory that lives for one sandbox's lifetime.
#[derive(Debug)]
pub struct Scratch(std::path::PathBuf);

impl Scratch {
    /// # Errors
    /// Returns an error if the host cannot create a private directory.
    pub fn new() -> Result<Self, triage_proto::isolation::IsolationError> {
        use triage_proto::isolation::IsolationError;
        let temp = std::process::Command::new("/usr/bin/mktemp")
            .env_clear()
            .args(["-d", "/tmp/triage-shell.XXXXXXXXXX"])
            .output()
            .map_err(|err| IsolationError::Io(err.to_string()))?;
        if !temp.status.success() {
            return Err(IsolationError::Unavailable(
                String::from_utf8_lossy(&temp.stderr).into_owned(),
            ));
        }
        std::fs::canonicalize(String::from_utf8_lossy(&temp.stdout).trim())
            .map(Self)
            .map_err(|err| IsolationError::Io(err.to_string()))
    }

    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A packaged executable and the active command's private local endpoint.
#[derive(Debug, Clone)]
pub struct AgentCli {
    pub binary: std::path::PathBuf,
    pub socket: fn() -> Option<std::path::PathBuf>,
}

impl AgentCli {
    /// # Errors
    /// Reports an invalid executable directory or PATH.
    pub fn configure(
        &self,
        cmd: &mut std::process::Command,
        path: &str,
    ) -> Result<(), triage_proto::isolation::IsolationError> {
        use triage_proto::isolation::IsolationError;
        let dir = self
            .binary
            .parent()
            .ok_or_else(|| IsolationError::Unavailable("Missing triage binary directory".into()))?;
        let paths = std::iter::once(dir.to_owned()).chain(std::env::split_paths(path));
        cmd.env(
            "PATH",
            std::env::join_paths(paths).map_err(|e| IsolationError::Unavailable(e.to_string()))?,
        );
        if let Some(socket) = (self.socket)() {
            cmd.env("TRIAGE_SOCKET", socket);
        }
        Ok(())
    }
}
