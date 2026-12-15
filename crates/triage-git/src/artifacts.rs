//! Shared typed [`ArtifactSpec`] payloads exchanged by L2 code-review plugins.

use serde::{Deserialize, Serialize};
use triage_proto::artifact::{ArtifactSpec, Audience};

use crate::diff::{FileStatus, ParsedDiff};
use crate::domain::{CodeAnchor, LinkedDoc};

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

/// Single deterministic regression signal extracted during Stage 2 Gather.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegressionSignal {
    pub path: String,
    pub kind: String,
    pub detail: String,
    pub anchor: Option<CodeAnchor>,
}

/// Lean regression-signals artifact (`triage.git/regressions`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegressionsArtifact {
    pub signals: Vec<RegressionSignal>,
}
impl_artifact_spec!(
    RegressionsArtifact,
    "triage.git",
    "regressions",
    "triage.git.regressions.v1",
    Audience::Lean
);

/// Single typed fact entry inside [`FactsArtifact`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrFact {
    pub key: String,
    pub value: String,
}

/// Lean deterministic pull-request facts artifact (`triage.git/facts`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactsArtifact {
    pub facts: Vec<PrFact>,
}
impl_artifact_spec!(
    FactsArtifact,
    "triage.git",
    "facts",
    "triage.git.facts.v1",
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
