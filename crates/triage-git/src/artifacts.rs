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
