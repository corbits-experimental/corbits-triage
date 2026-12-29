//! Resolve Git metadata before a sandbox hides the host filesystem.
use std::{
    fs,
    path::{Path, PathBuf},
};
use triage_proto::isolation::IsolationError;

/// Canonical home path for the host user.
#[must_use]
pub fn canonical_home() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    fs::canonicalize(home).ok()
}

fn resolve_relative_or_abs(base: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

fn read_git_pointer(file: &Path) -> Result<String, IsolationError> {
    fs::read_to_string(file).map_err(|err| {
        IsolationError::Io(format!(
            "failed to read git worktree file '{}': {err}",
            file.display()
        ))
    })
}

fn resolve_git_metadata_dir(
    pointer: &Path,
    target: &Path,
    home_path: Option<&Path>,
) -> Result<PathBuf, IsolationError> {
    let dir = fs::canonicalize(target).map_err(|err| {
        IsolationError::Io(format!(
            "'{}' points to git directory '{}', which cannot be resolved: {err}",
            pointer.display(),
            target.display()
        ))
    })?;
    let is_git_dir = dir.join("HEAD").is_file()
        && (dir.join("objects").is_dir() || dir.join("commondir").is_file());
    if !is_git_dir || dir.parent().is_none() || home_path == Some(dir.as_path()) {
        return Err(IsolationError::InvalidCommand(format!(
            "'{}' points to '{}', which is not a usable git directory",
            pointer.display(),
            dir.display()
        )));
    }
    Ok(dir)
}

/// Locate the Git directory and its optional shared metadata for a linked checkout.
///
/// # Errors
/// Rejects unreadable pointers and targets that are not Git directories.
pub fn resolve_worktree_git_dirs(
    repo_root: &Path,
    home_path: Option<&Path>,
) -> Result<[Option<PathBuf>; 2], IsolationError> {
    let mut common = None;
    let dot_git = repo_root.join(".git");
    if !dot_git.is_file() {
        return Ok([None, None]);
    }
    let raw = read_git_pointer(&dot_git)?;
    let gitdir_raw = raw
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            IsolationError::InvalidCommand(format!(
                "'{}' has no 'gitdir:' entry",
                dot_git.display()
            ))
        })?;
    let gitdir = resolve_git_metadata_dir(
        &dot_git,
        &resolve_relative_or_abs(repo_root, gitdir_raw),
        home_path,
    )?;

    let commondir_file = gitdir.join("commondir");
    if commondir_file.is_file() {
        let common_raw = read_git_pointer(&commondir_file)?;
        common = Some(resolve_git_metadata_dir(
            &commondir_file,
            &resolve_relative_or_abs(&gitdir, common_raw.trim()),
            home_path,
        )?);
    }
    Ok([Some(gitdir), common])
}
