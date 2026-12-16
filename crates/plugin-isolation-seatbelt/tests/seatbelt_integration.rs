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
fn seatbelt_profile_rejects_forged_worktree_git_pointers() -> TestResult {
    // Malicious `.git` file pointing at a non-git directory must NOT be added to profile.
    let spoof_repo = TempDir::create("wt-spoof")?;
    let secret_dir = TempDir::create("wt-secret")?;
    fs::write(secret_dir.path().join("id_rsa"), "secret")?;
    fs::write(
        spoof_repo.path().join(".git"),
        format!("gitdir: {}\n", secret_dir.path().display()),
    )?;
    let spoof_iso = MacOsSeatbeltIsolation::new(spoof_repo.path())?;
    let spoof_profile = spoof_iso.build_seatbelt_profile()?;
    let canonical_secret = fs::canonicalize(secret_dir.path())?;
    assert!(
        !spoof_profile.contains(canonical_secret.to_str().ok_or("utf8 secret dir")?),
        "non-git directory referenced by .git must not be allowed in profile"
    );

    // Malicious `.git` file pointing at an unrelated REAL sibling git repository (without a
    // reverse `gitdir` back-pointer to `repo_root/.git`) must NOT receive read access.
    let victim_repo = TempDir::create("wt-victim")?;
    run_git_test_cmd(victim_repo.path(), &["init", "-q", "-b", "main"])?;
    fs::write(
        victim_repo.path().join(".git/secret-token"),
        "ghp_secret_victim_token\n",
    )?;
    let forged_repo = TempDir::create("wt-forged")?;
    fs::write(
        forged_repo.path().join(".git"),
        format!("gitdir: {}\n", victim_repo.path().join(".git").display()),
    )?;
    let forged_iso = MacOsSeatbeltIsolation::new(forged_repo.path())?;
    let forged_profile = forged_iso.build_seatbelt_profile()?;
    let canonical_victim_git = fs::canonicalize(victim_repo.path().join(".git"))?;
    let victim_git_str = canonical_victim_git.to_str().ok_or("utf8 victim git dir")?;
    assert!(
        !forged_profile.contains(victim_git_str),
        "forged .git pointing at an unrelated real git repo must not be allowed in profile:\n{forged_profile}"
    );

    // Malicious `.git` file pointing at a local fake gitdir whose `commondir` points at the
    // victim repo must NOT grant read access to the victim repo either.
    let forged_common_repo = TempDir::create("wt-forged-common")?;
    let local_fake_gitdir = forged_common_repo.path().join("fake-gitdir");
    fs::create_dir_all(&local_fake_gitdir)?;
    fs::write(local_fake_gitdir.join("HEAD"), "ref: refs/heads/main\n")?;
    fs::write(
        local_fake_gitdir.join("gitdir"),
        format!("{}\n", forged_common_repo.path().join(".git").display()),
    )?;
    fs::write(
        local_fake_gitdir.join("commondir"),
        format!("{}\n", canonical_victim_git.display()),
    )?;
    fs::write(
        forged_common_repo.path().join(".git"),
        format!("gitdir: {}\n", local_fake_gitdir.display()),
    )?;
    let forged_common_iso = MacOsSeatbeltIsolation::new(forged_common_repo.path())?;
    let forged_common_profile = forged_common_iso.build_seatbelt_profile()?;
    assert!(
        !forged_common_profile.contains(victim_git_str),
        "forged commondir pointing outside worktrees/ must not allow victim git dir:\n{forged_common_profile}"
    );

    Ok(())
}
