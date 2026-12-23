//! Direct host execution with bounded output and runtime, without OS isolation.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy, NetworkPolicy,
};

const DEFAULT_SHELL_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Runs commands with the host user's permissions in the specified repository.
#[derive(Debug)]
pub struct DirectShell(pub PathBuf);

impl Isolation for DirectShell {
    fn policy(&self) -> IsolationPolicy {
        IsolationPolicy {
            writable_scratch: true,
            network: NetworkPolicy::Unrestricted,
        }
    }

    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        request.validate()?;
        let timeout = request
            .timeout_ms
            .map_or(DEFAULT_SHELL_TIMEOUT, Duration::from_millis)
            .max(Duration::from_millis(1));
        let max_bytes = request
            .max_output_bytes
            .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES)
            .max(1);

        #[cfg(unix)]
        let mut shell = {
            use std::os::unix::process::CommandExt as _;
            let mut cmd = Command::new("/bin/sh");
            cmd.process_group(0)
                .env_clear()
                .env(
                    "PATH",
                    "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
                )
                .env("TMPDIR", "/tmp");
            cmd
        };
        #[cfg(windows)]
        let mut shell = git_for_windows_shell()?;
        let spawned = shell
            .args(["-c", &request.command])
            .current_dir(&self.0)
            // Never load user configuration from a shared temporary directory.
            .env("HOME", "/dev/null")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("LANG", "C.UTF-8")
            .env("LC_ALL", "C.UTF-8")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| IsolationError::Io(format!("failed to spawn host shell: {err}")))?;
        triage_process::run_child_bounded("host-shell", spawned, timeout, max_bytes)
    }
}

// Use the POSIX shell and tools bundled with Git for Windows. Keep the
// inherited PATH out of the child, including other user-installed programs.
#[cfg(windows)]
fn git_for_windows_shell() -> Result<Command, IsolationError> {
    use std::env;

    let root = env::var_os("SystemRoot")
        .ok_or_else(|| IsolationError::Unavailable("missing SystemRoot".to_owned()))?;
    let path = env::var_os("PATH").unwrap_or_default();
    for dir in env::split_paths(&path) {
        if !dir.is_absolute() || !dir.join("git.exe").is_file() {
            continue;
        }
        // Git may be on PATH via cmd, bin, or mingw64/bin.
        for prefix in dir.ancestors().skip(1).take(2) {
            let bin = prefix.join(r"usr\bin");
            let sh = bin.join("sh.exe");
            if sh.is_file() {
                let path = env::join_paths([&bin, &dir, &PathBuf::from(&root).join("System32")])
                    .map_err(|err| IsolationError::Unavailable(err.to_string()))?;
                let mut cmd = Command::new(sh);
                cmd.env_clear()
                    .env("SystemRoot", &root)
                    .env("PATH", path)
                    .env("TEMP", env::temp_dir())
                    .env("TMP", env::temp_dir());
                return Ok(cmd);
            }
        }
    }
    Err(IsolationError::Unavailable(
        "Git for Windows with sh.exe is required on PATH".to_owned(),
    ))
}
