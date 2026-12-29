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
