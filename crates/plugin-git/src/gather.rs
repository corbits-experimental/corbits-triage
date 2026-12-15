//! Stage 2 Gather plugin deriving typed git diff, changed-files, regression,
//! facts, and flowchart artifacts in one repository pass.

use triage_git::CodePrDomain;
use triage_git::artifacts::{
    ChangedFileEntry, ChangedFilesArtifact, DiffArtifact, FactsArtifact, FlowchartArtifact,
    RegressionsArtifact,
};
use triage_git::diff::{ParsedDiff, parse_unified_diff};
use triage_git::git::{git_diff_bounded, git_rev_parse};
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec,
};
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

use crate::facts::build_facts;
use crate::flowchart::build_mermaid_flowchart;
use crate::regressions::detect_regressions;
use crate::{PLUGIN_ID, PLUGIN_VERSION};

/// Extracts a deterministic [`ChangedFilesArtifact`] manifest from `diff`.
#[must_use]
pub fn extract_changed_files(diff: &ParsedDiff) -> ChangedFilesArtifact {
    let files = diff
        .files
        .iter()
        .filter_map(|file| {
            Some(ChangedFileEntry {
                path: file.display_path()?.to_owned(),
                status: file.status,
                additions: file.additions,
                deletions: file.deletions,
            })
        })
        .collect();
    ChangedFilesArtifact { files }
}

/// Optional resource limits for [`GitContextGatherPlugin`] (`None` = unlimited).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GitGatherConfig {
    pub max_diff_bytes: Option<usize>,
    pub max_flowchart_nodes: Option<usize>,
    pub max_signals: Option<usize>,
    pub max_constraints: Option<usize>,
    pub max_missing_symbols: Option<usize>,
}

impl GitGatherConfig {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_diff_bytes: None,
            max_flowchart_nodes: None,
            max_signals: None,
            max_constraints: None,
            max_missing_symbols: None,
        }
    }

    #[must_use]
    pub const fn with_max_diff_bytes(mut self, max_diff_bytes: Option<usize>) -> Self {
        self.max_diff_bytes = max_diff_bytes;
        self
    }

    #[must_use]
    pub const fn with_max_flowchart_nodes(mut self, max_flowchart_nodes: Option<usize>) -> Self {
        self.max_flowchart_nodes = max_flowchart_nodes;
        self
    }

    #[must_use]
    pub const fn with_max_signals(mut self, max_signals: Option<usize>) -> Self {
        self.max_signals = max_signals;
        self
    }

    #[must_use]
    pub const fn with_max_constraints(mut self, max_constraints: Option<usize>) -> Self {
        self.max_constraints = max_constraints;
        self
    }

    #[must_use]
    pub const fn with_max_missing_symbols(mut self, max_missing_symbols: Option<usize>) -> Self {
        self.max_missing_symbols = max_missing_symbols;
        self
    }
}

/// Stage 2 [`GatherPlugin`] computing all five `triage.git/*` artifacts in one pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitContextGatherPlugin {
    plugin_id: PluginId,
    version: PluginVersion,
    config: GitGatherConfig,
}

impl GitContextGatherPlugin {
    /// Constructs a validated [`GitContextGatherPlugin`] with id `triage.git`.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or version is invalid.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            config: GitGatherConfig::new(),
        })
    }

    #[must_use]
    pub const fn with_config(mut self, config: GitGatherConfig) -> Self {
        self.config = config;
        self
    }

    #[must_use]
    pub const fn config(&self) -> GitGatherConfig {
        self.config
    }
}

impl GatherPlugin<CodePrDomain> for GitContextGatherPlugin {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![
            DiffArtifact::descriptor()?,
            ChangedFilesArtifact::descriptor()?,
            RegressionsArtifact::descriptor()?,
            FactsArtifact::descriptor()?,
            FlowchartArtifact::descriptor()?,
        ])
    }

    fn cache_input_hash(&self, meta: &RunMeta<CodePrDomain>) -> Option<ContentHash> {
        let r = &meta.review;
        let base_sha = git_rev_parse(&r.repo_root, &r.base_ref).ok()?;
        let head_sha = git_rev_parse(&r.repo_root, &r.head_ref).ok()?;
        let len_le = r.linked_docs.len().to_le_bytes();
        let opt_bytes: [Option<[u8; 8]>; 5] = [
            self.config.max_diff_bytes,
            self.config.max_flowchart_nodes,
            self.config.max_signals,
            self.config.max_constraints,
            self.config.max_missing_symbols,
        ]
        .map(|o| o.map(|n| u64::try_from(n).unwrap_or(u64::MAX).to_le_bytes()));
        let mut parts: Vec<&[u8]> = vec![
            b"plugin-git:gather:v2",
            base_sha.as_bytes(),
            head_sha.as_bytes(),
            r.pr_body.as_bytes(),
            &len_le,
        ];
        for doc in &r.linked_docs {
            parts.extend([doc.id.as_bytes(), doc.content.as_bytes()]);
        }
        for opt in &opt_bytes {
            parts.push(opt.as_ref().map_or(b"none".as_slice(), <[u8; 8]>::as_slice));
        }
        Some(ContentHash::from_parts(&parts))
    }

    fn gather(&self, meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let r = &meta.review;
        let raw_diff = git_diff_bounded(
            &r.repo_root,
            &r.base_ref,
            &r.head_ref,
            self.config.max_diff_bytes.unwrap_or(usize::MAX),
        )
        .map_err(|err| StageError::execution("gather", err.to_string()))?;
        let parsed = parse_unified_diff(&raw_diff);
        let changed_files = extract_changed_files(&parsed);
        let regressions = detect_regressions(&parsed, self.config.max_signals);
        let facts = build_facts(
            &parsed,
            &changed_files,
            r,
            self.config.max_constraints,
            self.config.max_missing_symbols,
        );
        let flowchart = build_mermaid_flowchart(&changed_files, self.config.max_flowchart_nodes);
        let diff_artifact = DiffArtifact {
            base_ref: r.base_ref.clone(),
            head_ref: r.head_ref.clone(),
            diff: parsed,
        };
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        builder.put(&diff_artifact)?;
        builder.put(&changed_files)?;
        builder.put(&regressions)?;
        builder.put(&facts)?;
        builder.put(&flowchart)?;
        Ok(builder.finish())
    }
}
