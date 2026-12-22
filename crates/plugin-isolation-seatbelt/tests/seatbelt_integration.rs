//! Integration tests for L2 `plugin-isolation-seatbelt`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use plugin_isolation_seatbelt::MacOsSeatbeltIsolation;
use triage_proto::isolation::IsolationError;
#[cfg(target_os = "macos")]
use triage_proto::isolation::{IsolatedCommand, Isolation as _, IsolationPolicy, NetworkPolicy};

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
    assert!(
        !profile.contains("(allow mach-lookup)\n"),
        "profile must not contain wildcard (allow mach-lookup)"
    );
    assert!(profile.contains("(global-name \"com.apple.system.logger\")"));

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

#[cfg(target_os = "macos")]
fn run_git_test_cmd(cwd: &Path, args: &[&str]) -> TestResult {
    let out = std::process::Command::new("git")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .arg("-C")
        .arg(cwd)
        .args(args)
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn seatbelt_profile_grants_readonly_worktree_git_dirs_and_blocks_ipc_services() -> TestResult {
    let main_repo = TempDir::create("wt-main")?;
    let worktree_parent = TempDir::create("wt-linked")?;
    let worktree_dir = worktree_parent.path().join("feature-wt");

    run_git_test_cmd(main_repo.path(), &["init", "-q", "-b", "main"])?;
    run_git_test_cmd(main_repo.path(), &["config", "user.name", "Triage Test"])?;
    run_git_test_cmd(
        main_repo.path(),
        &["config", "user.email", "triage@example.com"],
    )?;
    run_git_test_cmd(main_repo.path(), &["config", "commit.gpgsign", "false"])?;
    fs::write(main_repo.path().join("lib.rs"), "pub fn v1() {}\n")?;
    run_git_test_cmd(main_repo.path(), &["add", "-A"])?;
    run_git_test_cmd(main_repo.path(), &["commit", "-q", "-m", "base"])?;
    run_git_test_cmd(
        main_repo.path(),
        &[
            "worktree",
            "add",
            "-q",
            "-b",
            "feat/wt",
            worktree_dir.to_str().ok_or("utf8 worktree path")?,
        ],
    )?;
    fs::write(worktree_dir.join("lib.rs"), "pub fn v2() {}\n")?;
    run_git_test_cmd(&worktree_dir, &["add", "-A"])?;
    run_git_test_cmd(&worktree_dir, &["commit", "-q", "-m", "wt change"])?;

    let isolation = MacOsSeatbeltIsolation::new(&worktree_dir)?;
    let profile = isolation.build_seatbelt_profile()?;
    let canonical_main_git = fs::canonicalize(main_repo.path().join(".git"))?;
    let main_git_str = canonical_main_git.to_str().ok_or("utf8 main git dir")?;
    assert!(
        !profile.contains("(allow mach-lookup)\n"),
        "wildcard mach-lookup must not be present"
    );
    assert!(
        profile.contains(&format!("(subpath \"{main_git_str}\")")),
        "expected read-only worktree common gitdir in profile:\n{profile}"
    );
    assert!(
        profile.contains(&format!("(deny file-write* (subpath \"{main_git_str}\"))")),
        "expected write-deny for worktree common gitdir in profile:\n{profile}"
    );

    if sandbox_exec_supports_nested_apply() {
        let git_out = isolation.exec(
            &IsolatedCommand::new("git diff HEAD~1 HEAD && git status --short")
                .with_timeout_ms(5_000),
        )?;
        assert_eq!(git_out.exit_code, 0, "git stderr: {}", git_out.stderr);
        assert!(git_out.stdout.contains("+pub fn v2()"));

        let py_out = isolation
            .exec(&IsolatedCommand::new("python3 -c 'print(1)'").with_timeout_ms(5_000))?;
        assert_eq!(py_out.exit_code, 0, "python3 stderr: {}", py_out.stderr);
        assert_eq!(py_out.stdout.trim(), "1");

        let pbpaste_out =
            isolation.exec(&IsolatedCommand::new("/usr/bin/pbpaste").with_timeout_ms(5_000))?;
        assert_ne!(
            pbpaste_out.exit_code, 0,
            "pbpaste must fail closed under narrowed mach-lookup"
        );

        let open_out =
            isolation.exec(&IsolatedCommand::new("/usr/bin/open /tmp").with_timeout_ms(5_000))?;
        assert_ne!(
            open_out.exit_code, 0,
            "open must fail closed under narrowed mach-lookup"
        );
    }

    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn broken_worktree_pointers_are_reported_when_the_sandbox_is_created() -> TestResult {
    let repo = TempDir::create("wt-broken")?;
    let not_git = TempDir::create("wt-not-git")?;
    let cases = [
        ("no pointer here\n".to_owned(), "has no 'gitdir:' entry"),
        ("gitdir: missing-dir\n".to_owned(), "cannot be resolved"),
        (
            format!("gitdir: {}\n", not_git.path().display()),
            "not a usable git directory",
        ),
    ];
    for (pointer, expected) in cases {
        fs::write(repo.path().join(".git"), &pointer)?;
        let err = MacOsSeatbeltIsolation::new(repo.path())
            .err()
            .ok_or_else(|| format!("expected an error for {pointer:?}"))?;
        assert!(err.to_string().contains(expected), "{pointer:?}: {err}");
    }
    Ok(())
}
