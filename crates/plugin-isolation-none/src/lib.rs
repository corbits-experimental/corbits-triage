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
                .env("PATH", shell_path())
                .env("TMPDIR", "/tmp");
            // HOME stays empty below, so say where the Rust toolchain is: its launcher on PATH
            // cannot start `cargo` or `rustc` without it.
            // The same holds for the browsers that a test driver installed: a lens that
            // renders a screen cannot find them without their folder.
            for (name, folder) in [
                ("RUSTUP_HOME", ".rustup"),
                ("CARGO_HOME", ".cargo"),
                ("PLAYWRIGHT_BROWSERS_PATH", ".cache/ms-playwright"),
            ] {
                if let Some(home) = toolchain_home(name, folder) {
                    cmd.env(name, home);
                }
            }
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

/// Where the shell looks for programs: the standard folders first, then the folders of the
/// host's own `PATH`. Without them a review cannot run the repository's runtime when a version
/// manager installed it (mise, nvm, asdf, `~/.bun/bin`), so no lens can reproduce a finding.
#[cfg(unix)]
fn shell_path() -> std::ffi::OsString {
    const STANDARD: &str = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    let mut folders: Vec<PathBuf> = std::env::split_paths(STANDARD).collect();
    for folder in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        if folder.is_absolute() && !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    std::env::join_paths(folders).unwrap_or_else(|_| STANDARD.into())
}

/// The host's own setting for a toolchain folder, or that folder in the host's home when it exists.
#[cfg(unix)]
fn toolchain_home(name: &str, folder: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from).or_else(|| {
        let home = PathBuf::from(std::env::var_os("HOME")?).join(folder);
        home.is_dir().then_some(home)
    })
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn the_shell_runs_a_program_from_the_host_path() -> TestResult {
        // `cargo` is on the host PATH of every test run. When rustup installed it, it is in none
        // of the standard folders, and it starts only if it can find its toolchain folder.
        let out = DirectShell(std::env::current_dir()?)
            .exec(&IsolatedCommand::new("cargo --version && echo \"$HOME\""))?;
        assert_eq!(out.exit_code, 0, "{}", out.stderr);
        assert!(out.stdout.starts_with("cargo "), "{}", out.stdout);
        // The rest of the host environment stays out.
        assert!(out.stdout.contains("/dev/null"), "{}", out.stdout);
        Ok(())
    }
}
