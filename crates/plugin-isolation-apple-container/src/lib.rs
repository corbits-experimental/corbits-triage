//! L2 Apple `container` CLI Linux microVM isolation plugin implementing L0 [`Isolation`].
//!
//! Launches one long-lived ephemeral Linux microVM per [`AppleContainerIsolation`]
//! instance with a read-only bind mount of the repository at `/workspace`, denied
//! network egress (`--network none`), optional ephemeral `/tmp` scratch (`--tmpfs /tmp`),
//! and bounded execution via `container exec`. Automatically destroys the microVM
//! with `container rm -f` on [`Drop`]. Fails closed with [`IsolationError::Unavailable`]
//! on non-macOS hosts, when the `container` CLI is missing, or when a requested
//! [`IsolationPolicy`] cannot be enforced.

use std::fs;
use std::path::{Path, PathBuf};
#[cfg(any(target_os = "macos", test))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
#[cfg(any(target_os = "macos", test))]
use std::time::{SystemTime, UNIX_EPOCH};

use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy, NetworkPolicy,
};

/// Default OCI image used for ephemeral Linux microVM execution.
pub const DEFAULT_CONTAINER_IMAGE: &str = "debian:bookworm-slim";

/// Default combined stdout/stderr capture cap (64 KiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Default per-command execution timeout (30 seconds).
pub const DEFAULT_SHELL_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(any(target_os = "macos", test))]
const CONTAINER_WORKSPACE_DIR: &str = "/workspace";
#[cfg(any(target_os = "macos", test))]
static CONTAINER_NAME_SEQ: AtomicU64 = AtomicU64::new(0);

/// Concrete L2 [`Isolation`] plugin backed by Apple's `container` CLI Linux microVM.
#[derive(Debug)]
pub struct AppleContainerIsolation {
    container_bin: PathBuf,
    container_id: String,
    repo_root: PathBuf,
    image: String,
    policy: IsolationPolicy,
    timeout: Duration,
    max_output_bytes: usize,
}

impl AppleContainerIsolation {
    /// Returns the default policy enforced by [`AppleContainerIsolation`]:
    /// read-only `/workspace`, writable `/tmp` scratch, and denied network egress.
    #[must_use]
    pub const fn default_policy() -> IsolationPolicy {
        IsolationPolicy {
            writable_scratch: true,
            network: NetworkPolicy::Denied,
        }
    }

    /// Launches an ephemeral Linux microVM rooted at `repo_root` using `image` and `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`IsolationError::Unavailable`] if `policy` cannot be enforced, the host is
    /// not macOS, the Apple `container` CLI is missing, or the microVM fails to start.
    /// Returns [`IsolationError::Io`] if `repo_root` cannot be canonicalized or spawning fails.
    /// Returns [`IsolationError::InvalidCommand`] if `repo_root` or `image` is invalid.
    pub fn new(
        repo_root: impl AsRef<Path>,
        image: impl Into<String>,
        policy: IsolationPolicy,
    ) -> Result<Self, IsolationError> {
        validate_policy(&policy)?;
        let canonical_root = validate_repo_root(repo_root.as_ref())?;
        let validated_image = validate_image(image.into())?;
        let container_bin = resolve_container_binary()?;
        let container_id =
            launch_container(&container_bin, &canonical_root, &validated_image, &policy)?;

        Ok(Self {
            container_bin,
            container_id,
            repo_root: canonical_root,
            image: validated_image,
            policy,
            timeout: DEFAULT_SHELL_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        })
    }

    /// Overrides the default wall-clock timeout per command (clamped to at least 1 millisecond).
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

    /// Returns the running container identifier managed by this adapter.
    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    /// Returns the OCI image backing this microVM.
    #[must_use]
    pub fn image(&self) -> &str {
        &self.image
    }

    /// Returns the canonical host repository root mounted read-only at `/workspace`.
    #[must_use]
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }
}

impl Isolation for AppleContainerIsolation {
    fn policy(&self) -> IsolationPolicy {
        self.policy.clone()
    }

    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        request.validate()?;
        let timeout = request
            .timeout_ms
            .map_or(self.timeout, Duration::from_millis)
            .max(Duration::from_millis(1));
        let max_bytes = request
            .max_output_bytes
            .unwrap_or(self.max_output_bytes)
            .max(1);
        exec_in_container(
            &self.container_bin,
            &self.container_id,
            &request.command,
            timeout,
            max_bytes,
        )
    }
}

impl Drop for AppleContainerIsolation {
    fn drop(&mut self) {
        remove_container(&self.container_bin, &self.container_id);
    }
}

fn validate_policy(policy: &IsolationPolicy) -> Result<(), IsolationError> {
    match &policy.network {
        NetworkPolicy::Denied => Ok(()),
        NetworkPolicy::Allowlist(_) => Err(IsolationError::Unavailable(
            "AppleContainerIsolation cannot enforce NetworkPolicy::Allowlist; only NetworkPolicy::Denied is supported"
                .to_owned(),
        )),
        NetworkPolicy::Unrestricted => Err(IsolationError::Unavailable(
            "AppleContainerIsolation only supports NetworkPolicy::Denied".to_owned(),
        )),
        NetworkPolicy::PublicNoPrivateIps => Err(IsolationError::Unavailable(
            "AppleContainerIsolation cannot enforce NetworkPolicy::PublicNoPrivateIps; only NetworkPolicy::Denied is supported"
                .to_owned(),
        )),
    }
}

fn validate_repo_root(raw: &Path) -> Result<PathBuf, IsolationError> {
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
    let path_str = canonical.to_str().ok_or_else(|| {
        IsolationError::InvalidCommand(format!(
            "repo_root '{}' must be valid UTF-8 for container mount",
            canonical.display()
        ))
    })?;
    if path_str.chars().any(char::is_control) {
        return Err(IsolationError::InvalidCommand(
            "repo_root must not contain control characters".to_owned(),
        ));
    }
    if path_str.contains(',') {
        return Err(IsolationError::InvalidCommand(
            "repo_root must not contain ',' (reserved by container --mount syntax)".to_owned(),
        ));
    }
    Ok(canonical)
}

fn validate_image(image: String) -> Result<String, IsolationError> {
    if image.is_empty() {
        return Err(IsolationError::InvalidCommand(
            "container image must not be empty".to_owned(),
        ));
    }
    if image
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(IsolationError::InvalidCommand(
            "container image must not contain whitespace or control characters".to_owned(),
        ));
    }
    if image.starts_with('-') {
        return Err(IsolationError::InvalidCommand(
            "container image must not start with '-'".to_owned(),
        ));
    }
    Ok(image)
}

#[cfg(any(target_os = "macos", test))]
fn next_container_name() -> String {
    let pid = std::process::id();
    let seq = CONTAINER_NAME_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("triage-{pid}-{nanos}-{seq}")
}

#[cfg(any(target_os = "macos", test))]
fn build_guest_timeout_script(timeout: Duration) -> String {
    let secs = timeout
        .as_secs()
        .saturating_add(u64::from(timeout.subsec_nanos() > 0))
        .max(1)
        .saturating_add(2);
    format!(
        "if command -v timeout >/dev/null 2>&1; then \
           exec timeout -k 2 {secs} /bin/sh -c \"$1\"; \
         else \
           exec /bin/sh -c \"$1\"; \
         fi"
    )
}

#[cfg(any(target_os = "macos", test))]
fn build_run_args(
    repo_root: &Path,
    image: &str,
    policy: &IsolationPolicy,
    name: &str,
) -> Result<Vec<String>, IsolationError> {
    let root_str = repo_root.to_str().ok_or_else(|| {
        IsolationError::InvalidCommand(format!(
            "repo_root '{}' must be valid UTF-8 for container mount",
            repo_root.display()
        ))
    })?;
    let mount = format!("type=bind,source={root_str},target={CONTAINER_WORKSPACE_DIR},readonly");
    let mut args = vec![
        "run".to_owned(),
        "-d".to_owned(),
        "--rm".to_owned(),
        "--name".to_owned(),
        name.to_owned(),
        "--progress".to_owned(),
        "none".to_owned(),
        "--network".to_owned(),
        "none".to_owned(),
        "--read-only".to_owned(),
    ];
    if policy.writable_scratch {
        args.push("--tmpfs".to_owned());
        args.push("/tmp".to_owned());
    }
    args.extend([
        "--entrypoint".to_owned(),
        "/bin/sh".to_owned(),
        "--mount".to_owned(),
        mount,
        "-w".to_owned(),
        CONTAINER_WORKSPACE_DIR.to_owned(),
        "--".to_owned(),
        image.to_owned(),
        "-c".to_owned(),
        "sleep 3600".to_owned(),
    ]);
    Ok(args)
}

#[cfg(not(target_os = "macos"))]
fn resolve_container_binary() -> Result<PathBuf, IsolationError> {
    Err(IsolationError::Unavailable(
        "Apple container CLI is only available on macOS".to_owned(),
    ))
}

#[cfg(not(target_os = "macos"))]
fn launch_container(
    _container_bin: &Path,
    _repo_root: &Path,
    _image: &str,
    _policy: &IsolationPolicy,
) -> Result<String, IsolationError> {
    Err(IsolationError::Unavailable(
        "Apple container CLI is only available on macOS".to_owned(),
    ))
}

#[cfg(not(target_os = "macos"))]
fn exec_in_container(
    _container_bin: &Path,
    _container_id: &str,
    _command: &str,
    _timeout: Duration,
    _max_bytes: usize,
) -> Result<IsolatedOutput, IsolationError> {
    Err(IsolationError::Unavailable(
        "Apple container CLI is only available on macOS".to_owned(),
    ))
}

#[cfg(not(target_os = "macos"))]
const fn remove_container(_container_bin: &Path, _container_id: &str) {}

#[cfg(target_os = "macos")]
use macos::{exec_in_container, launch_container, remove_container, resolve_container_binary};

#[cfg(target_os = "macos")]
mod macos {
    use std::os::unix::process::CommandExt as _;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::{Duration, Instant};

    use triage_process::run_child_bounded;
    use triage_proto::isolation::{IsolatedOutput, IsolationError, IsolationPolicy};

    use super::{
        CONTAINER_WORKSPACE_DIR, build_guest_timeout_script, build_run_args, next_container_name,
    };

    const CLEANUP_POLL_INTERVAL: Duration = Duration::from_millis(10);
    const CONTAINER_CANDIDATE_PATHS: [&str; 2] =
        ["/opt/homebrew/bin/container", "/usr/local/bin/container"];
    const CONTAINER_CLEANUP_TIMEOUT: Duration = Duration::from_secs(10);
    const CONTAINER_LAUNCH_TIMEOUT: Duration = Duration::from_secs(30);
    const MAX_LAUNCH_OUTPUT_BYTES: usize = 4_096;

    pub(super) fn resolve_container_binary() -> Result<PathBuf, IsolationError> {
        for candidate in CONTAINER_CANDIDATE_PATHS {
            let path = Path::new(candidate);
            if path.is_file() {
                return Ok(path.to_path_buf());
            }
        }
        Err(IsolationError::Unavailable(format!(
            "Apple container CLI not found at {}",
            CONTAINER_CANDIDATE_PATHS.join(" or ")
        )))
    }

    pub(super) fn launch_container(
        container_bin: &Path,
        repo_root: &Path,
        image: &str,
        policy: &IsolationPolicy,
    ) -> Result<String, IsolationError> {
        let name = next_container_name();
        let args = build_run_args(repo_root, image, policy, &name)?;
        let spawned = Command::new(container_bin)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|err| {
                IsolationError::Io(format!(
                    "failed to spawn '{}' run: {err}",
                    container_bin.display()
                ))
            })?;

        let output = match run_child_bounded(
            "container-run",
            spawned,
            CONTAINER_LAUNCH_TIMEOUT,
            MAX_LAUNCH_OUTPUT_BYTES,
        ) {
            Ok(out) => out,
            Err(err) => {
                remove_container(container_bin, &name);
                return Err(err);
            }
        };
        if output.timed_out {
            remove_container(container_bin, &name);
            return Err(IsolationError::Unavailable(
                "timed out launching Apple container microVM".to_owned(),
            ));
        }
        if output.exit_code != 0 {
            remove_container(container_bin, &name);
            let stderr = output.stderr.trim();
            let detail = if stderr.is_empty() {
                output.stdout.trim()
            } else {
                stderr
            };
            return Err(IsolationError::Unavailable(format!(
                "failed to start Apple container microVM (exit {}): {detail}",
                output.exit_code
            )));
        }

        let cid = output.stdout.trim();
        if cid.is_empty()
            || cid.chars().any(|ch| ch.is_whitespace() || ch.is_control())
            || cid.starts_with('-')
        {
            remove_container(container_bin, &name);
            return Err(IsolationError::Io(format!(
                "container run returned invalid container id: '{cid}'"
            )));
        }
        Ok(cid.to_owned())
    }

    pub(super) fn exec_in_container(
        container_bin: &Path,
        container_id: &str,
        command: &str,
        timeout: Duration,
        max_bytes: usize,
    ) -> Result<IsolatedOutput, IsolationError> {
        let guest_script = build_guest_timeout_script(timeout);
        let spawned = Command::new(container_bin)
            .args([
                "exec",
                "-w",
                CONTAINER_WORKSPACE_DIR,
                "--",
                container_id,
                "/bin/sh",
                "-c",
                &guest_script,
                "triage-exec",
                command,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|err| {
                IsolationError::Io(format!(
                    "failed to spawn '{}' exec: {err}",
                    container_bin.display()
                ))
            })?;

        run_child_bounded("container-exec", spawned, timeout, max_bytes)
    }

    pub(super) fn remove_container(container_bin: &Path, container_id: &str) {
        let Ok(mut child) = Command::new(container_bin)
            .args(["rm", "-f", "--", container_id])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
        else {
            return;
        };

        let started = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => return,
                Ok(None) => {
                    if started.elapsed() >= CONTAINER_CLEANUP_TIMEOUT {
                        let _ = child.kill();
                        let _ = child.wait();
                        return;
                    }
                    thread::sleep(CLEANUP_POLL_INTERVAL);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    static CONTAINER_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let pid = std::process::id();
        let seq = CONTAINER_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("triage-container-{label}-{pid}-{nanos}-{seq}"));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn policy_validation_fails_closed_for_unsupported_network_modes() -> TestResult {
        let dir = temp_dir("policy")?;

        let unsupported = [
            IsolationPolicy {
                writable_scratch: true,
                network: NetworkPolicy::Unrestricted,
            },
            IsolationPolicy {
                writable_scratch: true,
                network: NetworkPolicy::Allowlist(vec!["api.github.com".to_owned()]),
            },
            IsolationPolicy {
                writable_scratch: true,
                network: NetworkPolicy::PublicNoPrivateIps,
            },
        ];

        for policy in unsupported {
            let err = AppleContainerIsolation::new(&dir, DEFAULT_CONTAINER_IMAGE, policy);
            assert!(
                matches!(err, Err(IsolationError::Unavailable(_))),
                "expected IsolationError::Unavailable, got {err:?}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn repo_root_and_image_validation_reject_unsafe_inputs() -> TestResult {
        let dir = temp_dir("valid")?;
        let file_path = dir.join("not-a-dir.txt");
        fs::write(&file_path, "hello")?;
        let comma_dir = temp_dir("bad,comma")?;
        let missing = dir.join("does-not-exist");

        assert!(matches!(
            AppleContainerIsolation::new(
                &missing,
                DEFAULT_CONTAINER_IMAGE,
                AppleContainerIsolation::default_policy()
            ),
            Err(IsolationError::Io(_))
        ));
        assert!(matches!(
            AppleContainerIsolation::new(
                &file_path,
                DEFAULT_CONTAINER_IMAGE,
                AppleContainerIsolation::default_policy()
            ),
            Err(IsolationError::InvalidCommand(_))
        ));
        assert!(matches!(
            AppleContainerIsolation::new(
                &comma_dir,
                DEFAULT_CONTAINER_IMAGE,
                AppleContainerIsolation::default_policy()
            ),
            Err(IsolationError::InvalidCommand(_))
        ));

        for bad_image in [
            "",
            "   ",
            "debian:bookworm slim",
            "debian\nbookworm",
            "-flag",
        ] {
            assert!(
                matches!(
                    AppleContainerIsolation::new(
                        &dir,
                        bad_image,
                        AppleContainerIsolation::default_policy()
                    ),
                    Err(IsolationError::InvalidCommand(_))
                ),
                "expected InvalidCommand for image {bad_image:?}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&comma_dir);
        Ok(())
    }

    #[test]
    fn build_run_args_enforces_network_none_readonly_mount_and_tmpfs_toggle() -> TestResult {
        let repo = Path::new("/tmp/example-repo");
        let with_scratch = build_run_args(
            repo,
            DEFAULT_CONTAINER_IMAGE,
            &AppleContainerIsolation::default_policy(),
            "triage-test-1",
        )?;
        assert_eq!(
            with_scratch,
            vec![
                "run",
                "-d",
                "--rm",
                "--name",
                "triage-test-1",
                "--progress",
                "none",
                "--network",
                "none",
                "--read-only",
                "--tmpfs",
                "/tmp",
                "--entrypoint",
                "/bin/sh",
                "--mount",
                "type=bind,source=/tmp/example-repo,target=/workspace,readonly",
                "-w",
                "/workspace",
                "--",
                DEFAULT_CONTAINER_IMAGE,
                "-c",
                "sleep 3600",
            ]
        );

        let without_scratch = build_run_args(
            repo,
            DEFAULT_CONTAINER_IMAGE,
            &IsolationPolicy::read_only_offline(),
            "triage-test-2",
        )?;
        assert!(!without_scratch.iter().any(|arg| arg == "--tmpfs"));
        assert!(without_scratch.iter().any(|arg| arg == "--read-only"));
        assert!(without_scratch.iter().any(|arg| arg == "--network"));
        assert!(without_scratch.iter().any(|arg| arg == "--name"));

        let guest_script = build_guest_timeout_script(Duration::from_millis(2_500));
        assert!(guest_script.contains("timeout -k 2 5 /bin/sh -c \"$1\""));
        assert!(next_container_name().starts_with("triage-"));
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires live Apple container daemon with debian:bookworm-slim pulled"]
    fn live_microvm_enforces_ro_workspace_writable_tmp_no_network_and_drop_cleanup() -> TestResult {
        let dir = temp_dir("live-microvm")?;
        fs::write(dir.join("hello.txt"), "from-host\n")?;

        let iso = AppleContainerIsolation::new(
            &dir,
            DEFAULT_CONTAINER_IMAGE,
            AppleContainerIsolation::default_policy(),
        )?;
        let cid = iso.container_id().to_owned();
        let bin = iso.container_bin.clone();
        assert_eq!(iso.policy(), AppleContainerIsolation::default_policy());

        let read_out = iso.exec(&IsolatedCommand::new("cat /workspace/hello.txt"))?;
        assert_eq!(read_out.exit_code, 0, "stderr: {}", read_out.stderr);
        assert_eq!(read_out.stdout.trim(), "from-host");

        let ro_out = iso.exec(&IsolatedCommand::new("touch /workspace/should-fail"))?;
        assert_ne!(ro_out.exit_code, 0, "workspace mount must be read-only");

        let tmp_out = iso.exec(&IsolatedCommand::new(
            "echo ok > /tmp/scratch && cat /tmp/scratch",
        ))?;
        assert_eq!(tmp_out.exit_code, 0, "stderr: {}", tmp_out.stderr);
        assert_eq!(tmp_out.stdout.trim(), "ok");

        let route_out = iso.exec(&IsolatedCommand::new("cat /proc/net/route"))?;
        assert_eq!(route_out.exit_code, 0, "stderr: {}", route_out.stderr);
        let route_lines: Vec<&str> = route_out
            .stdout
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        assert_eq!(
            route_lines.len(),
            1,
            "expected header-only /proc/net/route with --network none, got: {route_lines:?}",
        );

        drop(iso);

        let list_out = std::process::Command::new(&bin)
            .args(["list", "-a"])
            .output()?;
        assert!(list_out.status.success());
        let listed = String::from_utf8_lossy(&list_out.stdout);
        assert!(
            !listed.contains(&cid),
            "container {cid} still present after drop:\n{listed}"
        );

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
