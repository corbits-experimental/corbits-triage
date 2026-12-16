//! L2 macOS `sandbox-exec` (`Seatbelt`) isolation plugin implementing L0 [`Isolation`].
//!
//! Enforces read-only repository access, denied network egress, denied `$HOME` reads,
//! bounded stdout/stderr capture, and wall-clock timeout termination with child reaping.
//! Fails closed with [`IsolationError::Unavailable`] on non-macOS hosts.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy, NetworkPolicy,
};

/// Default per-command execution timeout (30 seconds).
pub const DEFAULT_SHELL_TIMEOUT: Duration = Duration::from_secs(30);

/// Default combined stdout/stderr capture cap (64 KiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Concrete L2 [`Isolation`] plugin backed by macOS `/usr/bin/sandbox-exec`.
#[derive(Debug, Clone)]
pub struct MacOsSeatbeltIsolation {
    repo_root: PathBuf,
    cwd: PathBuf,
    timeout: Duration,
    max_output_bytes: usize,
}

impl MacOsSeatbeltIsolation {
    /// Creates an isolation adapter rooted at the canonical directory of `repo_root`.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError::Unavailable`] on non-macOS hosts or when
    /// `/usr/bin/sandbox-exec` is missing, [`IsolationError::Io`] if `repo_root` cannot be
    /// canonicalized, or [`IsolationError::InvalidCommand`] if `repo_root` is not a directory
    /// or contains unsafe path characters.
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

        Ok(Self {
            cwd: canonical.clone(),
            repo_root: canonical,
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
    /// Returns [`IsolationError::InvalidCommand`] if `repo_root` cannot be escaped for SBPL.
    pub fn build_seatbelt_profile(&self) -> Result<String, IsolationError> {
        let escaped_root = escape_sbpl_path(&self.repo_root)?;
        let home_path = std::env::var_os("HOME")
            .map(PathBuf::from)
            .and_then(|p| fs::canonicalize(p).ok());
        let home_deny = home_path
            .as_deref()
            .and_then(|p| escape_sbpl_path(p).ok())
            .map_or_else(String::new, |escaped_home| {
                format!("(deny file-read* (subpath \"{escaped_home}\"))\n")
            });

        let worktree_dirs = resolve_worktree_git_dirs(&self.repo_root, home_path.as_deref());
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
               (subpath \"/private/tmp\")\n\
               (subpath \"/tmp\")\n\
               (subpath \"/dev\"))\n\
             (allow file-write*\n\
               (subpath \"/private/tmp\")\n\
               (subpath \"/tmp\")\n\
               (literal \"/dev/null\")\n\
               (literal \"/dev/zero\"))\n\
             (deny file-write* (subpath \"{escaped_root}\"))\n\
             {extra_write_denies}\
             (deny network*)\n"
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

fn is_valid_git_metadata_dir(dir: &Path, home_path: Option<&Path>) -> bool {
    if !dir.is_dir() || dir.parent().is_none() || home_path.is_some_and(|h| dir == h) {
        return false;
    }
    let has_head = dir.join("HEAD").is_file();
    let has_objects_or_common = dir.join("objects").is_dir() || dir.join("commondir").is_file();
    has_head && has_objects_or_common
}

fn resolve_relative_or_abs(base: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

fn verify_worktree_backpointer(canonical_gitdir: &Path, expected_dot_git: &Path) -> bool {
    let backpointer_file = canonical_gitdir.join("gitdir");
    if !backpointer_file.is_file() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(&backpointer_file) else {
        return false;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let candidate = resolve_relative_or_abs(canonical_gitdir, trimmed);
    fs::canonicalize(&candidate).is_ok_and(|resolved| resolved == expected_dot_git)
}

fn resolve_worktree_git_dirs(repo_root: &Path, home_path: Option<&Path>) -> Vec<PathBuf> {
    let dot_git = repo_root.join(".git");
    if !dot_git.is_file() {
        return Vec::new();
    }
    let Ok(canonical_dot_git) = fs::canonicalize(&dot_git) else {
        return Vec::new();
    };
    if canonical_dot_git != dot_git {
        return Vec::new();
    }
    let Ok(raw) = fs::read_to_string(&dot_git) else {
        return Vec::new();
    };
    let Some(gitdir_raw) = raw
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Vec::new();
    };
    let candidate = resolve_relative_or_abs(repo_root, gitdir_raw);
    let Ok(canonical_gitdir) = fs::canonicalize(&candidate) else {
        return Vec::new();
    };
    if !is_valid_git_metadata_dir(&canonical_gitdir, home_path)
        || !verify_worktree_backpointer(&canonical_gitdir, &canonical_dot_git)
    {
        return Vec::new();
    }

    let mut dirs = BTreeSet::new();
    if !canonical_gitdir.starts_with(repo_root) {
        dirs.insert(canonical_gitdir.clone());
    }

    let commondir_file = canonical_gitdir.join("commondir");
    if commondir_file.is_file()
        && let Ok(common_raw) = fs::read_to_string(&commondir_file)
    {
        let trimmed = common_raw.trim();
        if !trimmed.is_empty() {
            let common_candidate = resolve_relative_or_abs(&canonical_gitdir, trimmed);
            if let Ok(canonical_common) = fs::canonicalize(&common_candidate) {
                let worktrees_dir = canonical_common.join("worktrees");
                if is_valid_git_metadata_dir(&canonical_common, home_path)
                    && canonical_gitdir.starts_with(&worktrees_dir)
                    && canonical_gitdir != worktrees_dir
                    && !canonical_common.starts_with(repo_root)
                {
                    dirs.insert(canonical_common);
                }
            }
        }
    }
    dirs.into_iter().collect()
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
    use std::io::Read;
    use std::os::unix::process::CommandExt as _;
    use std::path::Path;
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, PoisonError, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use triage_proto::isolation::{IsolatedOutput, IsolationError};

    use super::MacOsSeatbeltIsolation;

    const MAX_DRAIN_OVERFLOW_BYTES: usize = 256 * 1024;
    const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(250);
    const SANDBOX_EXEC_PATH: &str = "/usr/bin/sandbox-exec";
    const SANDBOX_PATH: &str = "/opt/homebrew/bin:/usr/local/bin:/Applications/Xcode.app/Contents/Developer/usr/bin:/Library/Developer/CommandLineTools/usr/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(5);

    #[derive(Default)]
    struct StreamCapture {
        bytes: Vec<u8>,
        truncated: bool,
    }

    struct ShellChildGuard {
        child: Option<Child>,
    }

    impl ShellChildGuard {
        fn new(child: Child) -> Self {
            Self { child: Some(child) }
        }

        fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
            let Some(child) = self.child.as_mut() else {
                return Ok(None);
            };
            if let Some(status) = child.try_wait()? {
                self.child = None;
                return Ok(Some(status));
            }
            Ok(None)
        }

        fn kill_and_reap(&mut self) {
            if let Some(mut child) = self.child.take() {
                let pid = child.id();
                let _ = child.kill();
                // Signal the isolated process group before wait() reaps `pid` so
                // timed-out grandchildren cannot survive or collide with a reused PID.
                kill_process_group(pid);
                let _ = child.wait();
            }
        }
    }

    fn kill_process_group(pgid: u32) {
        if pgid > 0 {
            let _ = Command::new("/bin/kill")
                .args(["-KILL", "--", &format!("-{pgid}")])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    impl Drop for ShellChildGuard {
        fn drop(&mut self) {
            self.kill_and_reap();
        }
    }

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
        let spawned = Command::new(SANDBOX_EXEC_PATH)
            .args(["-p", &profile, "/bin/sh", "-c", command])
            .current_dir(cwd)
            .env_clear()
            .env("PATH", SANDBOX_PATH)
            .env("LANG", "C.UTF-8")
            .env("LC_ALL", "C.UTF-8")
            .env("HOME", "/tmp")
            .env("TMPDIR", "/tmp")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|err| IsolationError::Io(format!("failed to spawn sandbox-exec: {err}")))?;

        run_child_bounded("sandbox-exec", spawned, timeout, max_bytes)
    }

    fn run_child_bounded(
        label: &str,
        spawned: Child,
        timeout: Duration,
        max_bytes: usize,
    ) -> Result<IsolatedOutput, IsolationError> {
        let pgid = spawned.id();
        let mut child = ShellChildGuard::new(spawned);
        let stdout_pipe = child
            .child
            .as_mut()
            .and_then(|c| c.stdout.take())
            .ok_or_else(|| IsolationError::Io(format!("missing {label} stdout pipe")))?;
        let stderr_pipe = child
            .child
            .as_mut()
            .and_then(|c| c.stderr.take())
            .ok_or_else(|| IsolationError::Io(format!("missing {label} stderr pipe")))?;

        let overflow = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let stdout_thread = format!("{label}-stdout");
        let stderr_thread = format!("{label}-stderr");
        let (stdout_cap, stdout_done) = spawn_stream_reader(
            &stdout_thread,
            stdout_pipe,
            max_bytes,
            Arc::clone(&overflow),
            Arc::clone(&stop),
        )?;
        let (stderr_cap, stderr_done) = spawn_stream_reader(
            &stderr_thread,
            stderr_pipe,
            max_bytes,
            Arc::clone(&overflow),
            Arc::clone(&stop),
        )?;

        let (exit_code, timed_out) = match wait_with_timeout(label, &mut child, timeout, &overflow)
        {
            Ok(outcome) => outcome,
            Err(err) => {
                stop.store(true, Ordering::Relaxed);
                return Err(err);
            }
        };

        // Wait only a bounded grace window for pipe EOF so orphaned grandchildren holding
        // inherited stdout/stderr descriptors can never block the host indefinitely.
        let drain_start = Instant::now();
        let mut all_drained = true;
        for rx in [&stdout_done, &stderr_done] {
            let remaining = PIPE_DRAIN_GRACE.saturating_sub(drain_start.elapsed());
            if matches!(
                rx.recv_timeout(remaining),
                Err(mpsc::RecvTimeoutError::Timeout)
            ) {
                all_drained = false;
            }
        }
        stop.store(true, Ordering::Relaxed);
        if !all_drained {
            // A descendant is still holding stdout/stderr open, so `pgid` remains live.
            kill_process_group(pgid);
        }

        let stdout_buf =
            std::mem::take(&mut *stdout_cap.lock().unwrap_or_else(PoisonError::into_inner));
        let stderr_buf =
            std::mem::take(&mut *stderr_cap.lock().unwrap_or_else(PoisonError::into_inner));
        let (stdout, stderr, combined_truncated) =
            finalize_bounded_output(&stdout_buf.bytes, &stderr_buf.bytes, max_bytes);

        Ok(IsolatedOutput {
            exit_code,
            stdout,
            stderr,
            truncated: stdout_buf.truncated || stderr_buf.truncated || combined_truncated,
            timed_out,
        })
    }

    fn spawn_stream_reader<R: Read + Send + 'static>(
        thread_name: &str,
        reader: R,
        max_bytes: usize,
        overflow: Arc<AtomicBool>,
        stop: Arc<AtomicBool>,
    ) -> Result<(Arc<Mutex<StreamCapture>>, mpsc::Receiver<()>), IsolationError> {
        let capture = Arc::new(Mutex::new(StreamCapture::default()));
        let thread_capture = Arc::clone(&capture);
        let (done_tx, done_rx) = mpsc::channel();
        thread::Builder::new()
            .name(thread_name.to_owned())
            .spawn(move || {
                read_stream_bounded(reader, max_bytes, &overflow, &stop, &thread_capture);
                let _ = done_tx.send(());
            })
            .map_err(|err| {
                IsolationError::Io(format!(
                    "failed to spawn {thread_name} reader thread: {err}"
                ))
            })?;
        Ok((capture, done_rx))
    }

    fn read_stream_bounded<R: Read>(
        mut reader: R,
        max_bytes: usize,
        overflow: &AtomicBool,
        stop: &AtomicBool,
        capture: &Mutex<StreamCapture>,
    ) {
        let mut chunk = [0u8; 4096];
        let mut drained: usize = 0;

        while !stop.load(Ordering::Relaxed) {
            let Ok(n) = reader.read(&mut chunk) else {
                break;
            };
            let Some(slice) = chunk.get(..n).filter(|s| !s.is_empty()) else {
                break;
            };
            {
                let mut guard = capture.lock().unwrap_or_else(PoisonError::into_inner);
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let take = max_bytes.saturating_sub(guard.bytes.len()).min(slice.len());
                if let Some(head) = slice.get(..take) {
                    guard.bytes.extend_from_slice(head);
                }
                if slice.len() > take {
                    guard.truncated = true;
                    drained = drained.saturating_add(slice.len().saturating_sub(take));
                }
            }
            if drained >= MAX_DRAIN_OVERFLOW_BYTES {
                overflow.store(true, Ordering::Relaxed);
                break;
            }
        }
    }

    fn wait_with_timeout(
        label: &str,
        child: &mut ShellChildGuard,
        timeout: Duration,
        overflow: &AtomicBool,
    ) -> Result<(i32, bool), IsolationError> {
        let start = Instant::now();
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|err| IsolationError::Io(format!("failed polling {label}: {err}")))?
            {
                return Ok((status.code().unwrap_or(-1), false));
            }
            if overflow.load(Ordering::Relaxed) {
                child.kill_and_reap();
                return Ok((-1, false));
            }
            if start.elapsed() >= timeout {
                child.kill_and_reap();
                return Ok((-1, true));
            }
            thread::sleep(WAIT_POLL_INTERVAL);
        }
    }

    fn finalize_bounded_output(
        stdout_bytes: &[u8],
        stderr_bytes: &[u8],
        max_bytes: usize,
    ) -> (String, String, bool) {
        let stdout_raw = String::from_utf8_lossy(stdout_bytes);
        let stderr_raw = String::from_utf8_lossy(stderr_bytes);
        let mut truncated = false;
        let stdout = truncate_utf8_bytes(&stdout_raw, max_bytes, &mut truncated);
        let stderr = truncate_utf8_bytes(
            &stderr_raw,
            max_bytes.saturating_sub(stdout.len()),
            &mut truncated,
        );
        (stdout, stderr, truncated)
    }

    fn truncate_utf8_bytes(text: &str, max_bytes: usize, truncated: &mut bool) -> String {
        if text.len() <= max_bytes {
            return text.to_owned();
        }
        *truncated = true;
        let end = text.floor_char_boundary(max_bytes);
        text.get(..end).unwrap_or_default().to_owned()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::DEFAULT_MAX_OUTPUT_BYTES;

        type TestResult = Result<(), Box<dyn std::error::Error>>;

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

        #[test]
        fn orphaned_grandchild_holding_stdout_returns_within_drain_grace() -> TestResult {
            let spawned = Command::new("/bin/sh")
                .args(["-c", "(sleep 10) & echo done"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .process_group(0)
                .spawn()?;
            let pgid = spawned.id();

            let started = Instant::now();
            let output = run_child_bounded(
                "seatbelt",
                spawned,
                Duration::from_secs(5),
                DEFAULT_MAX_OUTPUT_BYTES,
            )?;
            let elapsed = started.elapsed();

            assert!(
                elapsed < Duration::from_secs(2),
                "pipe drain hung on orphaned grandchild: elapsed={elapsed:?}"
            );
            assert_eq!(output.exit_code, 0);
            assert!(!output.timed_out);
            assert_eq!(output.stdout.trim(), "done");
            // Ensure no orphaned process remains in the spawned process group.
            kill_process_group(pgid);

            // Timed-out command with a background grandchild also returns promptly with timed_out = true.
            let slow_spawned = Command::new("/bin/sh")
                .args(["-c", "(sleep 10) & sleep 10"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .process_group(0)
                .spawn()?;
            let slow_pgid = slow_spawned.id();

            let timeout_started = Instant::now();
            let timed_out = run_child_bounded(
                "seatbelt",
                slow_spawned,
                Duration::from_millis(150),
                DEFAULT_MAX_OUTPUT_BYTES,
            )?;
            let timeout_elapsed = timeout_started.elapsed();
            kill_process_group(slow_pgid);

            assert!(
                timeout_elapsed < Duration::from_secs(2),
                "timed-out child with grandchild hung: elapsed={timeout_elapsed:?}"
            );
            assert!(timed_out.timed_out);
            assert_eq!(timed_out.exit_code, -1);
            Ok(())
        }
    }
}
