//! Integration tests for L2 `plugin-isolation-seatbelt`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use plugin_isolation_seatbelt::MacOsSeatbeltIsolation;
use triage_proto::isolation::{
    IsolatedCommand, Isolation, IsolationError, IsolationPolicy, NetworkPolicy,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn create(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let pid = std::process::id();
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root =
            std::env::temp_dir().join(format!("triage-seatbelt-{label}-{pid}-{nanos}-{seq}"));
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[cfg(target_os = "macos")]
fn sandbox_exec_supports_nested_apply() -> bool {
    if !Path::new("/usr/bin/sandbox-exec").is_file() {
        return false;
    }
    std::process::Command::new("/usr/bin/sandbox-exec")
        .args(["-p", "(version 1)(allow default)", "/usr/bin/true"])
        .output()
        .is_ok_and(|out| out.status.success())
}

#[cfg(not(target_os = "macos"))]
#[test]
fn seatbelt_isolation_fails_closed_on_non_macos() -> TestResult {
    let repo = TempDir::create("repo")?;
    assert!(matches!(
        MacOsSeatbeltIsolation::new(repo.path()),
        Err(IsolationError::Unavailable(_))
    ));
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn seatbelt_isolation_enforces_profile_and_cwd_bounds() -> TestResult {
    let repo = TempDir::create("repo")?;
    let outside = TempDir::create("outside")?;
    let isolation = MacOsSeatbeltIsolation::new(repo.path())?;
    assert_eq!(
        isolation.policy(),
        IsolationPolicy {
            writable_scratch: true,
            network: NetworkPolicy::Denied,
        }
    );

    let profile = isolation.build_seatbelt_profile()?;
    assert!(profile.contains("(deny default)"));
    assert!(profile.contains("(deny network*)"));
    assert!(profile.contains("(deny file-write*"));

    assert!(matches!(
        isolation.clone().with_cwd(outside.path()),
        Err(IsolationError::InvalidCommand(_))
    ));
    assert!(matches!(
        isolation.clone().with_cwd(".."),
        Err(IsolationError::InvalidCommand(_))
    ));
    #[cfg(unix)]
    {
        let link_path = repo.path().join("escape_link");
        std::os::unix::fs::symlink(outside.path(), &link_path)?;
        assert!(matches!(
            isolation.clone().with_cwd(&link_path),
            Err(IsolationError::InvalidCommand(_))
        ));
    }
    assert!(matches!(
        isolation.exec(&IsolatedCommand::new("   ")),
        Err(IsolationError::InvalidCommand(_))
    ));

    #[cfg(target_os = "macos")]
    if sandbox_exec_supports_nested_apply() {
        use std::time::{Duration, Instant};

        let out = isolation.exec(&IsolatedCommand::new("pwd").with_timeout_ms(5_000))?;
        assert_eq!(out.exit_code, 0, "pwd stderr: {}", out.stderr);
        assert!(!out.timed_out);
        assert_eq!(Path::new(out.stdout.trim()), isolation.repo_root());

        let orphan_start = Instant::now();
        let orphan_out = isolation
            .exec(&IsolatedCommand::new("(sleep 30) & echo done").with_timeout_ms(5_000))?;
        assert!(
            orphan_start.elapsed() < Duration::from_secs(2),
            "seatbelt exec hung on background grandchild: elapsed={:?}",
            orphan_start.elapsed()
        );
        assert_eq!(orphan_out.exit_code, 0, "stderr: {}", orphan_out.stderr);
        assert!(!orphan_out.timed_out);
        assert_eq!(orphan_out.stdout.trim(), "done");
    }

    Ok(())
}
