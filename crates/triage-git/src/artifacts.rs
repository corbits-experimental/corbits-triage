//! Shared typed [`ArtifactSpec`] payloads exchanged by L2 code-review plugins.

use serde::{Deserialize, Serialize};
use triage_proto::artifact::{ArtifactSpec, Audience};

use crate::diff::{FileStatus, ParsedDiff};
use crate::domain::LinkedDoc;

macro_rules! impl_artifact_spec {
    ($ty:ty, $plugin:literal, $name:literal, $schema:literal, $audience:expr) => {
        impl ArtifactSpec for $ty {
            const PLUGIN: &'static str = $plugin;
            const NAME: &'static str = $name;
            const SCHEMA: &'static str = $schema;
            const AUDIENCE: Audience = $audience;
        }
        const _: [(); 1] = [(); <$ty as ArtifactSpec>::IS_VALID as usize];
    };
}

/// Lean parsed unified diff artifact (`triage.git/diff`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffArtifact {
    pub base_ref: String,
    pub head_ref: String,
    pub diff: ParsedDiff,
}
impl_artifact_spec!(
    DiffArtifact,
    "triage.git",
    "diff",
    "triage.git.diff.v1",
    Audience::Lean
);

/// Per-file summary entry inside [`ChangedFilesArtifact`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangedFileEntry {
    pub path: String,
    pub status: FileStatus,
    pub additions: u32,
    pub deletions: u32,
}

/// Lean changed-files manifest artifact (`triage.git/changed-files`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangedFilesArtifact {
    pub files: Vec<ChangedFileEntry>,
}
impl_artifact_spec!(
    ChangedFilesArtifact,
    "triage.git",
    "changed-files",
    "triage.git.changed-files.v1",
    Audience::Lean
);

/// Renderable change-flow diagram artifact (`triage.git/flowchart`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlowchartArtifact {
    pub title: String,
    pub mermaid: String,
}
impl_artifact_spec!(
    FlowchartArtifact,
    "triage.git",
    "flowchart",
    "triage.git.flowchart.v1",
    Audience::Renderable
);

/// Compact commit summary inside [`LineageArtifact`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineageCommit {
    pub short_sha: String,
    pub subject: String,
}

/// Full-audience git commit and stack lineage artifact (`triage.git/git.lineage`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineageArtifact {
    pub default_branch: Option<String>,
    pub base_ref: String,
    pub head_ref: String,
    pub head_sha: String,
    pub merge_base_sha: String,
    pub behind_base_count: usize,
    pub own_commit_count: usize,
    pub own_commits: Vec<LineageCommit>,
    pub is_stacked: bool,
    pub stack_merge_base_sha: Option<String>,
    pub stack_commit_count: usize,
    pub stack_commits: Vec<LineageCommit>,
    pub stack_changed_file_count: usize,
    pub stack_changed_files: Vec<String>,
    /// Lineage facts git failed to report, so their fields hold defaults.
    #[serde(default)]
    pub unresolved: Vec<String>,
}
impl_artifact_spec!(
    LineageArtifact,
    "triage.git",
    "git.lineage",
    "triage.git.lineage.v1",
    Audience::Full
);

/// A merged change on the base that touched files this change also changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileHistoryEntry {
    pub short_sha: String,
    pub pr_number: Option<u64>,
    pub title: String,
    pub files: Vec<String>,
}

/// Full-audience history of the changed files (`triage.git/file-history`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileHistoryArtifact {
    pub entries: Vec<FileHistoryEntry>,
}
impl_artifact_spec!(
    FileHistoryArtifact,
    "triage.git",
    "file-history",
    "triage.git.file-history.v1",
    Audience::Full
);

/// A strict schema in a changed file: a reader that rejects fields it does not know.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrictSchemaHit {
    pub path: String,
    pub line: u32,
}

/// Unchanged files that import a changed file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangedFileDependents {
    pub path: String,
    pub importers: Vec<String>,
}

/// A test file whose checks this change removes or skips.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeakenedTest {
    pub path: String,
    pub deleted_file: bool,
    pub removed_checks: u32,
    pub added_checks: u32,
    pub skips: Vec<String>,
}

/// A changed file whose content after the change is, byte for byte, an older version of itself on
/// the base branch: the change undoes what later merges did to it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleFile {
    pub path: String,
    /// Short sha of the base-branch commit whose version the change brings back.
    pub same_as: String,
    /// Merged pull requests whose changes to the file the change undoes, newest first.
    pub undone: Vec<UndonePr>,
}

/// A merged pull request, by number and title.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndonePr {
    pub number: u64,
    pub title: String,
}

/// Lean regression surface: existing behavior the change can break (`triage.git/regression-surface`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegressionSurfaceArtifact {
    pub strict_schemas: Vec<StrictSchemaHit>,
    pub dependents: Vec<ChangedFileDependents>,
    pub weakened_tests: Vec<WeakenedTest>,
    pub stale_files: Vec<StaleFile>,
}
impl_artifact_spec!(
    RegressionSurfaceArtifact,
    "triage.git",
    "regression-surface",
    "triage.git.regression-surface.v1",
    Audience::Lean
);

/// Full-audience grouped change-clusters artifact (`triage.git/change-clusters`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangeClustersArtifact {
    pub total_files: usize,
    pub cluster_count: usize,
}
impl_artifact_spec!(
    ChangeClustersArtifact,
    "triage.git",
    "change-clusters",
    "triage.git.change-clusters.v1",
    Audience::Full
);

/// The `source` of the document in a [`DocsBundleArtifact`] that holds the pull request's own
/// title and text. A reader can tell the author's words from a ticket or a decision by it.
pub const PR_DESCRIPTION_SOURCE: &str = "pull-request";

/// Full-audience linked-documents bundle artifact (`triage.docs/context`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocsBundleArtifact {
    pub docs: Vec<LinkedDoc>,
}
impl_artifact_spec!(
    DocsBundleArtifact,
    "triage.docs",
    "context",
    "triage.docs.context.v1",
    Audience::Full
);
