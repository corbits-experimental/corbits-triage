//! L2 macOS `sandbox-exec` (`Seatbelt`) isolation plugin implementing L0 [`Isolation`].
//!
//! Enforces read-only repository access, denied network egress, denied `$HOME` reads,
//! bounded stdout/stderr capture, and wall-clock timeout termination with child reaping.
//! Fails closed with [`IsolationError::Unavailable`] on non-macOS hosts.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use triage_process::worktree::{canonical_home, resolve_worktree_git_dirs};

use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy, NetworkPolicy,
};

/// No implicit command deadline.
pub const DEFAULT_SHELL_TIMEOUT: Duration = Duration::MAX;

/// Capture full command output unless configured otherwise.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = usize::MAX;

/// Concrete L2 [`Isolation`] plugin backed by macOS `/usr/bin/sandbox-exec`.
#[derive(Debug, Clone)]
pub struct MacOsSeatbeltIsolation {
    repo_root: PathBuf,
    cli: Option<triage_process::AgentCli>,
    cwd: PathBuf,
    scratch: std::sync::Arc<triage_process::Scratch>,
    timeout: Duration,
    max_output_bytes: usize,
}

impl MacOsSeatbeltIsolation {
    /// Make the installed agent executable available to shell commands.
    #[must_use]
    pub fn with_cli(mut self, binary: PathBuf, socket: fn() -> Option<PathBuf>) -> Self {
        self.cli = Some(triage_process::AgentCli { binary, socket });
        self
    }

    /// Creates an isolation adapter rooted at the canonical directory of `repo_root`.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError::Unavailable`] on non-macOS hosts or when
    /// `/usr/bin/sandbox-exec` is missing, [`IsolationError::Io`] if `repo_root` cannot be
    /// canonicalized or its linked-worktree git directory cannot be resolved, or
    /// [`IsolationError::InvalidCommand`] if `repo_root` is not a directory, contains unsafe
    /// path characters, or points to an unusable git directory.
    pub fn new(repo_root: impl AsRef<Path>) -> Result<Self, IsolationError> {
        let raw = repo_root.as_ref();
        let canonical = fs::canonicalize(raw).map_err(|err| {
            IsolationError::Io(format!(
                "failed to canonicalize repo_root '{}': {err}",
                raw.display()
            ))
        })?;
        if !canonical.is_dir() {
            return Err(IsolationError::InvalidCommand(format!(
                "repo_root '{}' must be a directory",
                canonical.display()
            )));
        }
        let _ = escape_sbpl_path(&canonical)?;
        ensure_seatbelt_available()?;
        resolve_worktree_git_dirs(&canonical, canonical_home().as_deref())?;

        Ok(Self {
            cwd: canonical.clone(),
            repo_root: canonical,
            cli: None,
            scratch: std::sync::Arc::new(triage_process::Scratch::new()?),
            timeout: DEFAULT_SHELL_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        })
    }

    /// Sets the working directory for command execution after verifying it stays inside `repo_root`.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError::InvalidCommand`] if `cwd` does not exist, is not a directory,
    /// or resolves (including through symlinks) outside `repo_root`.
    pub fn with_cwd(mut self, cwd: impl AsRef<Path>) -> Result<Self, IsolationError> {
        self.cwd = resolve_safe_cwd(&self.repo_root, cwd.as_ref())?;
        Ok(self)
    }

    /// Overrides the default wall-clock timeout (clamped to at least 1 millisecond).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(1));
        self
    }

    /// Overrides the default output capture cap in bytes (clamped to at least 1 byte).
    #[must_use]
    pub fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes.max(1);
        self
    }

    /// Returns the canonical repository root path.
    #[must_use]
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    /// Returns the validated working directory path inside `repo_root`.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Builds the Seatbelt SBPL profile enforcing read-only `repo_root` and denied network/$HOME reads.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError`] if `repo_root` cannot be escaped for SBPL or its
    /// linked-worktree git directories cannot be resolved.
    pub fn build_seatbelt_profile(&self) -> Result<String, IsolationError> {
        let escaped_root = escape_sbpl_path(&self.repo_root)?;
        let scratch = escape_sbpl_path(self.scratch.path())?;
        let home_path = canonical_home();
        let home_deny = home_path
            .as_deref()
            .and_then(|p| escape_sbpl_path(p).ok())
            .map_or_else(String::new, |escaped_home| {
                format!("(deny file-read* (subpath \"{escaped_home}\"))\n")
            });

        let worktree_dirs: std::collections::BTreeSet<_> =
            resolve_worktree_git_dirs(&self.repo_root, home_path.as_deref())?
                .into_iter()
                .flatten()
                .filter(|dir| !dir.starts_with(&self.repo_root))
                .collect();
        let mut extra_read_rules = String::new();
        let mut extra_write_denies = String::new();
        for dir in &worktree_dirs {
            let escaped = escape_sbpl_path(dir)?;
            let _ = writeln!(extra_read_rules, "  (subpath \"{escaped}\")");
            let _ = writeln!(
                extra_write_denies,
                "(deny file-write* (subpath \"{escaped}\"))"
            );
        }

        let mut cli_rules = String::new();
        if let Some(cli) = &self.cli {
            let binary = escape_sbpl_path(&cli.binary)?;
            let _ = writeln!(
                cli_rules,
                "(allow file-read* file-map-executable (literal \"{binary}\"))"
            );
            if let Some(socket) = (cli.socket)() {
                let path = escape_sbpl_path(&socket)?;
                let _ = writeln!(
                    cli_rules,
                    "(allow network-outbound (remote unix-socket (path \"{path}\")))"
                );
            }
        }
        Ok(format!(
            "(version 1)\n\
             (deny default)\n\
             (allow process-exec process-fork)\n\
             (allow process-info* (target self))\n\
             (allow signal (target self))\n\
             (allow sysctl-read)\n\
             (allow mach-lookup\n\
               (global-name \"com.apple.system.logger\")\n\
               (global-name \"com.apple.system.opendirectoryd.libinfo\")\n\
               (global-name \"com.apple.system.opendirectoryd.membership\")\n\
               (global-name \"com.apple.bsd.dirhelper\"))\n\
             (allow file-map-executable\n\
               (subpath \"/bin\")\n\
               (subpath \"/sbin\")\n\
               (subpath \"/usr\")\n\
               (subpath \"/System\")\n\
               (subpath \"/Library\")\n\
               (subpath \"/opt/homebrew\")\n\
               (subpath \"/Applications/Xcode.app/Contents/Developer\"))\n\
             (allow file-read-metadata)\n\
             {home_deny}\
             (allow file-read*\n\
               (literal \"/\")\n\
               (subpath \"{escaped_root}\")\n\
             {extra_read_rules}\
               (subpath \"/bin\")\n\
               (subpath \"/sbin\")\n\
               (subpath \"/usr\")\n\
               (subpath \"/System\")\n\
               (subpath \"/Library\")\n\
               (subpath \"/opt/homebrew\")\n\
               (subpath \"/Applications/Xcode.app/Contents/Developer\")\n\
               (subpath \"/private/etc\")\n\
               (subpath \"/etc\")\n\
               (subpath \"/private/var/db\")\n\
               (subpath \"{scratch}\")\n\
               (subpath \"/dev\"))\n\
             (allow file-write*\n\
               (subpath \"{scratch}\")\n\
               (literal \"/dev/null\")\n\
               (literal \"/dev/zero\"))\n\
             (deny file-write* (subpath \"{escaped_root}\"))\n\
             {extra_write_denies}\
             (deny network*)\n{cli_rules}"
        ))
    }
}

impl Isolation for MacOsSeatbeltIsolation {
    fn policy(&self) -> IsolationPolicy {
        IsolationPolicy {
            writable_scratch: true,
            network: NetworkPolicy::Denied,
        }
    }

    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        request.validate()?;
        let effective_cwd = resolve_safe_cwd(&self.repo_root, &self.cwd)?;
        let timeout = request
            .timeout_ms
            .map_or(self.timeout, Duration::from_millis)
            .max(Duration::from_millis(1));
        let max_bytes = request
            .max_output_bytes
            .unwrap_or(self.max_output_bytes)
            .max(1);
        run_sandboxed(self, &effective_cwd, &request.command, timeout, max_bytes)
    }
}

fn resolve_safe_cwd(repo_root: &Path, candidate: &Path) -> Result<PathBuf, IsolationError> {
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        repo_root.join(candidate)
    };
    let canonical = fs::canonicalize(&joined).map_err(|err| {
        IsolationError::InvalidCommand(format!(
            "cwd '{}' cannot be resolved inside repo_root: {err}",
            candidate.display()
        ))
    })?;
    if !canonical.starts_with(repo_root) {
        return Err(IsolationError::InvalidCommand(format!(
            "cwd '{}' escapes repo_root '{}'",
            candidate.display(),
            repo_root.display()
        )));
    }
    if !canonical.is_dir() {
        return Err(IsolationError::InvalidCommand(format!(
            "cwd '{}' is not a directory",
            candidate.display()
        )));
    }
    Ok(canonical)
}

fn escape_sbpl_path(path: &Path) -> Result<String, IsolationError> {
    let raw = path.to_str().ok_or_else(|| {
        IsolationError::InvalidCommand(format!(
            "path '{}' must be valid UTF-8 for Seatbelt profile",
            path.display()
        ))
    })?;
    if raw.chars().any(char::is_control) {
        return Err(IsolationError::InvalidCommand(
            "path must not contain control characters".to_owned(),
        ));
    }
    Ok(raw.replace('\\', "\\\\").replace('"', "\\\""))
}

#[cfg(not(target_os = "macos"))]
fn ensure_seatbelt_available() -> Result<(), IsolationError> {
    Err(IsolationError::Unavailable(
        "macOS sandbox-exec is not available on this host".to_owned(),
    ))
}

#[cfg(not(target_os = "macos"))]
fn run_sandboxed(
    _sandbox: &MacOsSeatbeltIsolation,
    _cwd: &Path,
    _command: &str,
    _timeout: Duration,
    _max_bytes: usize,
) -> Result<IsolatedOutput, IsolationError> {
    Err(IsolationError::Unavailable(
        "macOS sandbox-exec is not available on this host".to_owned(),
    ))
}

#[cfg(target_os = "macos")]
use macos::{ensure_seatbelt_available, run_sandboxed};

#[cfg(target_os = "macos")]
mod macos {
    use std::os::unix::process::CommandExt as _;
    use std::path::Path;
    use std::process::{Command, Stdio};
    use std::time::Duration;

    use triage_process::run_child_bounded;
    use triage_proto::isolation::{IsolatedOutput, IsolationError};

    use super::MacOsSeatbeltIsolation;

    const SANDBOX_EXEC_PATH: &str = "/usr/bin/sandbox-exec";
    const SANDBOX_PATH: &str = "/opt/homebrew/bin:/usr/local/bin:/Applications/Xcode.app/Contents/Developer/usr/bin:/Library/Developer/CommandLineTools/usr/bin:/usr/bin:/bin:/usr/sbin:/sbin";

    fn check_sandbox_exec_path(path: &Path) -> Result<(), IsolationError> {
        if !path.is_file() {
            return Err(IsolationError::Unavailable(format!(
                "{} is not available on this host",
                path.display()
            )));
        }
        Ok(())
    }

    pub(super) fn ensure_seatbelt_available() -> Result<(), IsolationError> {
        check_sandbox_exec_path(Path::new(SANDBOX_EXEC_PATH))
    }

    pub(super) fn run_sandboxed(
        sandbox: &MacOsSeatbeltIsolation,
        cwd: &Path,
        command: &str,
        timeout: Duration,
        max_bytes: usize,
    ) -> Result<IsolatedOutput, IsolationError> {
        ensure_seatbelt_available()?;

        let profile = sandbox.build_seatbelt_profile()?;
        let mut cmd = Command::new(SANDBOX_EXEC_PATH);
        cmd.args(["-p", &profile, "/bin/sh", "-c", command])
            .current_dir(cwd)
            .env_clear()
            .env("PATH", SANDBOX_PATH)
            .env("LANG", "C.UTF-8")
            .env("LC_ALL", "C.UTF-8")
            .env("HOME", sandbox.scratch.path())
            .env("TMPDIR", sandbox.scratch.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        if let Some(cli) = &sandbox.cli {
            cli.configure(&mut cmd, SANDBOX_PATH)?;
        }
        let spawned = cmd
            .spawn()
            .map_err(|err| IsolationError::Io(format!("failed to spawn sandbox-exec: {err}")))?;

        run_child_bounded("sandbox-exec", spawned, timeout, max_bytes)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn sandbox_exec_availability_fails_closed_when_missing_or_directory() {
            assert!(matches!(
                check_sandbox_exec_path(Path::new("/nonexistent/sandbox-exec")),
                Err(IsolationError::Unavailable(_))
            ));
            assert!(matches!(
                check_sandbox_exec_path(&std::env::temp_dir()),
                Err(IsolationError::Unavailable(_))
            ));
            assert!(ensure_seatbelt_available().is_ok());
        }
    }
}
