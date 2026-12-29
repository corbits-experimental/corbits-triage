//! Linux Bubblewrap isolation and explicit, unrestricted host execution.
use std::path::{Path, PathBuf};
use triage_proto::isolation::{
    IsolatedCommand, IsolatedOutput, Isolation, IsolationError, IsolationPolicy, NetworkPolicy,
};

#[derive(Debug)]
pub struct Shell {
    root: PathBuf,
    #[cfg(target_os = "linux")]
    sandbox: Option<Bubblewrap>,
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
struct Bubblewrap {
    scratch: triage_process::Scratch,
    metadata: Option<(PathBuf, PathBuf)>,
}

impl Shell {
    /// Explicit host execution. Commands have the operator's file and network access.
    #[must_use]
    pub fn unrestricted(root: &Path) -> Self {
        Self {
            root: root.to_owned(),
            #[cfg(target_os = "linux")]
            sandbox: None,
        }
    }

    /// Start a review with one private scratch directory shared by its commands.
    ///
    /// # Errors
    /// Fails when Git metadata or Linux namespaces are unavailable.
    #[cfg(target_os = "linux")]
    pub fn bubblewrap(root: &Path) -> Result<Self, IsolationError> {
        use triage_process::worktree::{canonical_home, resolve_worktree_git_dirs};
        let root = root
            .canonicalize()
            .map_err(|err| IsolationError::Io(err.to_string()))?;
        let metadata = resolve_worktree_git_dirs(&root, canonical_home().as_deref())?;
        let metadata = if let [Some(dir), common] = metadata {
            let source = common.as_ref().unwrap_or(&dir);
            let relative = dir.strip_prefix(source).map_err(|_| {
                IsolationError::InvalidCommand(
                    "Git metadata is outside its shared directory".into(),
                )
            })?;
            Some((source.clone(), Path::new("/git").join(relative)))
        } else {
            None
        };
        let scratch = triage_process::Scratch::new()?;
        let shell = Self {
            root,
            sandbox: Some(Bubblewrap { scratch, metadata }),
        };
        let probe = shell.exec(&IsolatedCommand::new("git rev-parse --verify HEAD"))?;
        if probe.exit_code != 0 {
            return Err(IsolationError::Unavailable(format!(
                "Check Bubblewrap, user namespaces and the Git checkout. {}",
                probe.stderr.trim()
            )));
        }
        Ok(shell)
    }

    /// # Errors
    /// Bubblewrap requires Linux.
    #[cfg(not(target_os = "linux"))]
    pub fn bubblewrap(_: &Path) -> Result<Self, IsolationError> {
        Err(IsolationError::Unavailable(
            "Bubblewrap requires Linux".into(),
        ))
    }

    #[cfg(unix)]
    fn command(&self) -> std::process::Command {
        #[cfg(target_os = "linux")]
        if let Some(sandbox) = &self.sandbox {
            let mut cmd = std::process::Command::new("/usr/bin/bwrap");
            cmd.args([
                "--unshare-all",
                "--new-session",
                "--die-with-parent",
                "--ro-bind",
                "/usr",
                "/usr",
            ]);
            for dir in ["/bin", "/lib", "/lib64"] {
                if Path::new(dir).exists() {
                    cmd.args(["--ro-bind", dir, dir]);
                }
            }
            // Retain the relative commondir link in a linked Git worktree.
            if let Some((source, git_dir)) = &sandbox.metadata {
                cmd.arg("--ro-bind")
                    .arg(source)
                    .args(["/git", "--setenv", "GIT_DIR"])
                    .arg(git_dir)
                    .args(["--setenv", "GIT_WORK_TREE", "/repo"]);
            }
            cmd.args(["--proc", "/proc", "--dev", "/dev", "--bind"])
                .arg(sandbox.scratch.path())
                .args(["/tmp", "--ro-bind"])
                .arg(&self.root)
                .args(["/repo", "--chdir", "/repo", "/bin/sh"]);
            return cmd;
        }
        let mut cmd = std::process::Command::new("/bin/sh");
        cmd.current_dir(&self.root);
        cmd
    }
}

impl Isolation for Shell {
    fn policy(&self) -> IsolationPolicy {
        #[cfg(target_os = "linux")]
        if self.sandbox.is_some() {
            return IsolationPolicy {
                writable_scratch: true,
                network: NetworkPolicy::Denied,
            };
        }
        IsolationPolicy {
            writable_scratch: true,
            network: NetworkPolicy::Unrestricted,
        }
    }

    #[cfg(unix)]
    fn exec(&self, request: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        use std::{os::unix::process::CommandExt as _, process::Stdio, time::Duration};
        request.validate()?;
        let child = self
            .command()
            .env_clear()
            .env("HOME", "/tmp")
            .env("PATH", "/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin")
            .args(["-c", &request.command])
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| IsolationError::Io(err.to_string()))?;
        triage_process::run_child_bounded(
            "shell",
            child,
            request
                .timeout_ms
                .map_or(Duration::MAX, Duration::from_millis),
            request.max_output_bytes.unwrap_or(usize::MAX),
        )
    }

    #[cfg(not(unix))]
    fn exec(&self, _: &IsolatedCommand) -> Result<IsolatedOutput, IsolationError> {
        Err(IsolationError::Unavailable(
            "A Unix shell is required".into(),
        ))
    }
}
