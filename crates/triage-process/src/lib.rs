//! L1 bounded child-process runner shared by the native isolation plugins.
//!
//! Captures output up to a byte cap and enforces a wall-clock timeout.
//! Stops the Unix process group or Windows process tree on timeout or overflow.
#![cfg(any(unix, windows))]

use std::io::Read;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use triage_proto::isolation::{IsolatedOutput, IsolationError};

const MAX_DRAIN_OVERFLOW_BYTES: usize = 256 * 1024;
const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(250);
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(5);

#[derive(Default)]
struct StreamCapture {
    bytes: Vec<u8>,
    truncated: bool,
}

struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    const fn new(child: Child) -> Self {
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
            // Windows needs a live parent to locate its descendants.
            #[cfg(windows)]
            kill_process_tree(child.id());
            #[cfg(unix)]
            let pid = child.id();
            let _ = child.kill();
            // Signal the isolated process group before wait() reaps `pid` so
            // timed-out grandchildren cannot survive or collide with a reused PID.
            #[cfg(unix)]
            kill_process_group(pid);
            let _ = child.wait();
        }
    }
}

#[cfg(windows)]
fn kill_process_tree(pid: u32) {
    if let Some(root) = std::env::var_os("SystemRoot") {
        let Ok(mut taskkill) =
            Command::new(std::path::PathBuf::from(root).join(r"System32\taskkill.exe"))
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
        else {
            return;
        };
        // Fall back to Child::kill if the tree cleanup utility stalls.
        let start = Instant::now();
        while start.elapsed() < PIPE_DRAIN_GRACE {
            if !matches!(taskkill.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(WAIT_POLL_INTERVAL);
        }
        let _ = taskkill.kill();
        let _ = taskkill.wait();
    }
}

#[cfg(unix)]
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

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

/// Waits for `spawned` up to `timeout`, capturing at most `max_bytes` of its combined output.
///
/// `spawned` must have piped stdout and stderr. On Unix it must lead its own
/// process group (`process_group(0)`) for group cleanup.
///
/// # Errors
///
/// Returns [`IsolationError::Io`] if a pipe is missing, a reader thread cannot start,
/// or polling the child fails.
pub fn run_child_bounded(
    label: &str,
    spawned: Child,
    timeout: Duration,
    max_bytes: usize,
) -> Result<IsolatedOutput, IsolationError> {
    #[cfg(unix)]
    let pgid = spawned.id();
    let mut child = ChildGuard::new(spawned);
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

    let (exit_code, timed_out) = match wait_with_timeout(label, &mut child, timeout, &overflow) {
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
        #[cfg(unix)]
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
            drop(guard);
        }
        if drained >= MAX_DRAIN_OVERFLOW_BYTES {
            overflow.store(true, Ordering::Relaxed);
            break;
        }
    }
}

fn wait_with_timeout(
    label: &str,
    child: &mut ChildGuard,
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

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::process::CommandExt as _;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    const MAX_OUTPUT_BYTES: usize = 64 * 1024;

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
        let output = run_child_bounded("test", spawned, Duration::from_secs(5), MAX_OUTPUT_BYTES)?;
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
            "test",
            slow_spawned,
            Duration::from_millis(150),
            MAX_OUTPUT_BYTES,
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
