//! Optional native-Rust `tree-sitter` L2 Gather plugin extracting symbol
//! definitions, imports, 1-hop callers, and 1-hop callees/referenced types
//! for pull-request reviews.

mod callees;
mod extract;
mod render;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use triage_git::CodePrDomain;
use triage_git::git::{
    git_diff_name_only, git_diff_numstat_churn, git_resolve_diff_base, git_rev_parse,
    git_show_bounded,
};
use triage_proto::PluginPack;
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience, ContextSection,
};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

use crate::callees::{
    collect_callees, collect_callers, is_test_path, rank_callee_symbols, rank_caller_symbols,
};
use crate::extract::{
    LanguageKind, analyze_file_source, collect_changed_hunk_ranges, compiled_language_mask,
    ensure_parser,
};

/// Canonical plugin identifier owning [`CodeGraphArtifact`] (`"triage.code_graph"`).
pub const PLUGIN_ID: &str = "triage.code_graph";
/// Semantic version reported by [`CodeGraphGatherer`].
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-code-graph:gather:v8";
const MAX_DIFF_NAMES_BYTES: usize = 1024 * 1024;
const MAX_PARSED_SOURCE_FILES: usize = 64;
pub(crate) const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;

/// Top-level or member symbol definition extracted via `tree-sitter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: String,
    pub line: u32,
}

/// Extracted symbol definitions and imports for one changed source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSymbolSummary {
    pub path: String,
    pub language: String,
    pub definitions: Vec<SymbolDef>,
    pub imports: Vec<String>,
}

/// Cross-file 1-hop caller or importer reference to a changed symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallerEdge {
    pub symbol: String,
    pub defined_in: String,
    pub caller_path: String,
    pub caller_line: u32,
    pub snippet: String,
}

/// 1-hop callee function/method or referenced type/class/struct definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalleeDef {
    pub symbol: String,
    pub path: String,
    pub line: u32,
    pub signature: String,
}

/// Lean code-graph artifact (`triage.code_graph/git.code_graph`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeGraphArtifact {
    pub languages_loaded: Vec<String>,
    pub files: Vec<FileSymbolSummary>,
    pub callers: Vec<CallerEdge>,
    #[serde(default)]
    pub callees: Vec<CalleeDef>,
}

impl ArtifactSpec for CodeGraphArtifact {
    const PLUGIN: &'static str = PLUGIN_ID;
    const NAME: &'static str = "git.code_graph";
    const SCHEMA: &'static str = "triage.code_graph.v1";
    const AUDIENCE: Audience = Audience::Lean;
}

const _: [(); 1] = [(); CodeGraphArtifact::IS_VALID as usize];

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CallerLimits {
    pub(crate) callers: Option<usize>,
    pub(crate) callers_per_symbol: Option<usize>,
    pub(crate) matches_per_file: Option<usize>,
}

#[derive(Clone, Copy)]
pub(crate) struct RepoRef<'a> {
    pub(crate) root: &'a Path,
    pub(crate) head_sha: &'a str,
}

/// Stage 2 [`GatherPlugin`] building [`CodeGraphArtifact`] with lazy `tree-sitter` grammars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeGraphGatherer {
    plugin_id: PluginId,
    version: PluginVersion,
    limits: CallerLimits,
    max_markdown_bytes: Option<usize>,
}

impl CodeGraphGatherer {
    /// Creates a validated [`CodeGraphGatherer`] with unlimited defaults.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or package version is invalid.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            limits: CallerLimits::default(),
            max_markdown_bytes: None,
        })
    }

    #[must_use]
    pub const fn with_max_callers(mut self, max_callers: Option<usize>) -> Self {
        self.limits.callers = max_callers;
        self
    }

    #[must_use]
    pub const fn max_callers(&self) -> Option<usize> {
        self.limits.callers
    }

    #[must_use]
    pub const fn with_max_callers_per_symbol(mut self, limit: Option<usize>) -> Self {
        self.limits.callers_per_symbol = limit;
        self
    }

    #[must_use]
    pub const fn max_callers_per_symbol(&self) -> Option<usize> {
        self.limits.callers_per_symbol
    }

    #[must_use]
    pub const fn with_max_matches_per_file(mut self, limit: Option<usize>) -> Self {
        self.limits.matches_per_file = limit;
        self
    }

    #[must_use]
    pub const fn max_matches_per_file(&self) -> Option<usize> {
        self.limits.matches_per_file
    }

    #[must_use]
    pub const fn with_max_markdown_bytes(mut self, limit: Option<usize>) -> Self {
        self.max_markdown_bytes = limit;
        self
    }

    #[must_use]
    pub const fn max_markdown_bytes(&self) -> Option<usize> {
        self.max_markdown_bytes
    }
}

impl GatherPlugin<CodePrDomain> for CodeGraphGatherer {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![CodeGraphArtifact::descriptor()?])
    }

    fn cache_input_hash(&self, meta: &RunMeta<CodePrDomain>) -> Option<ContentHash> {
        let r = &meta.review;
        let base_sha = git_rev_parse(&r.repo_root, &r.base_ref).ok()?;
        let head_sha = git_rev_parse(&r.repo_root, &r.head_ref).ok()?;
        let diff_base = git_resolve_diff_base(&r.repo_root, &base_sha, &head_sha);
        let paths = resolve_changed_paths(
            &r.repo_root,
            &diff_base,
            &head_sha,
            r.changed_paths_override.as_deref(),
        )
        .ok()?;
        let mask = [compiled_language_mask()];
        let len_le = paths.len().to_le_bytes();
        let opt_bytes: [Option<[u8; 8]>; 4] = [
            self.limits.callers,
            self.limits.callers_per_symbol,
            self.limits.matches_per_file,
            self.max_markdown_bytes,
        ]
        .map(|o| o.map(|n| u64::try_from(n).unwrap_or(u64::MAX).to_le_bytes()));
        let mut parts: Vec<&[u8]> = vec![
            CACHE_INPUT_DOMAIN,
            &mask,
            diff_base.as_bytes(),
            head_sha.as_bytes(),
            &len_le,
        ];
        parts.extend(paths.iter().map(String::as_bytes));
        for opt in &opt_bytes {
            parts.push(opt.as_ref().map_or(b"none".as_slice(), <[u8; 8]>::as_slice));
        }
        Some(ContentHash::from_parts(&parts))
    }

    fn gather(&self, meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let r = &meta.review;
        let base_sha =
            git_rev_parse(&r.repo_root, &r.base_ref).map_err(|e| gather_err(e.to_string()))?;
        let head_sha =
            git_rev_parse(&r.repo_root, &r.head_ref).map_err(|e| gather_err(e.to_string()))?;
        let diff_base = git_resolve_diff_base(&r.repo_root, &base_sha, &head_sha);
        let paths = resolve_changed_paths(
            &r.repo_root,
            &diff_base,
            &head_sha,
            r.changed_paths_override.as_deref(),
        )?;
        let repo = RepoRef {
            root: &r.repo_root,
            head_sha: &head_sha,
        };
        let artifact = build_code_graph(repo, &diff_base, &paths, self.limits)?;
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        if artifact.is_empty() {
            builder.put(&artifact)?;
        } else {
            builder.put_with_section(
                &artifact,
                ContextSection::new(
                    "Code Graph",
                    artifact.render_markdown_body(self.max_markdown_bytes),
                ),
            )?;
        }
        Ok(builder.finish())
    }
}

/// [`PluginPack`] registering [`CodeGraphGatherer`] onto a [`TriageEngine`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CodeGraphPluginPack {
    limits: CallerLimits,
    max_markdown_bytes: Option<usize>,
}

impl CodeGraphPluginPack {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            limits: CallerLimits {
                callers: None,
                callers_per_symbol: None,
                matches_per_file: None,
            },
            max_markdown_bytes: None,
        }
    }

    #[must_use]
    pub const fn with_max_callers(mut self, max_callers: Option<usize>) -> Self {
        self.limits.callers = max_callers;
        self
    }

    #[must_use]
    pub const fn with_max_callers_per_symbol(mut self, limit: Option<usize>) -> Self {
        self.limits.callers_per_symbol = limit;
        self
    }

    #[must_use]
    pub const fn with_max_matches_per_file(mut self, limit: Option<usize>) -> Self {
        self.limits.matches_per_file = limit;
        self
    }

    #[must_use]
    pub const fn with_max_markdown_bytes(mut self, limit: Option<usize>) -> Self {
        self.max_markdown_bytes = limit;
        self
    }

    #[must_use]
    pub const fn max_markdown_bytes(&self) -> Option<usize> {
        self.max_markdown_bytes
    }
}

impl PluginPack<CodePrDomain> for CodeGraphPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        engine.add_gather_plugin(
            CodeGraphGatherer::new()?
                .with_max_callers(self.limits.callers)
                .with_max_callers_per_symbol(self.limits.callers_per_symbol)
                .with_max_matches_per_file(self.limits.matches_per_file)
                .with_max_markdown_bytes(self.max_markdown_bytes),
        );
        Ok(())
    }
}

fn build_code_graph(
    repo: RepoRef<'_>,
    diff_base: &str,
    changed_paths: &[String],
    limits: CallerLimits,
) -> Result<CodeGraphArtifact, StageError> {
    let mut targets: Vec<(&str, LanguageKind)> = changed_paths
        .iter()
        .filter_map(|p| LanguageKind::from_path(p).map(|k| (p.as_str(), k)))
        .collect();
    // Expected: fall back to zero churn if numstat fails.
    let churn = if targets.is_empty() {
        BTreeMap::new()
    } else {
        git_diff_numstat_churn(repo.root, diff_base, repo.head_sha, MAX_DIFF_NAMES_BYTES)
            .unwrap_or_default()
    };
    if targets.len() > MAX_PARSED_SOURCE_FILES {
        targets.sort_by(|(path_a, _), (path_b, _)| {
            let test_a = is_test_path(path_a);
            let test_b = is_test_path(path_b);
            let churn_a = churn.get(*path_a).copied().unwrap_or(0);
            let churn_b = churn.get(*path_b).copied().unwrap_or(0);
            test_a
                .cmp(&test_b)
                .then_with(|| churn_b.cmp(&churn_a))
                .then_with(|| path_a.cmp(path_b))
        });
        targets.truncate(MAX_PARSED_SOURCE_FILES);
    }
    let target_paths: Vec<&str> = targets.iter().map(|(p, _)| *p).collect();
    let hunk_ranges_by_file = collect_changed_hunk_ranges(repo, diff_base, &target_paths);
    let fallback_full_file = [(1_u32, u32::MAX)];

    let mut parsers = BTreeMap::new();
    let mut loaded = BTreeSet::new();
    let mut files = Vec::new();
    let mut file_refs = Vec::new();
    for (path, kind) in targets {
        ensure_parser(kind, &mut parsers, &mut loaded)?;
        let Some(parser) = parsers.get_mut(&kind) else {
            continue;
        };
        // Expected: skip deleted, binary, non-UTF-8, or oversized generated files.
        let Ok(source) = git_show_bounded(repo.root, repo.head_sha, path, MAX_SOURCE_BYTES) else {
            continue;
        };
        let hunk_ranges = match &hunk_ranges_by_file {
            Some(map) => map.get(path).map_or(&[][..], Vec::as_slice),
            None => &fallback_full_file[..],
        };
        let parsed = analyze_file_source(parser, kind, &source, hunk_ranges);
        if !parsed.referenced_symbols.is_empty() {
            file_refs.push((path.to_owned(), parsed.referenced_symbols));
        }
        files.push(FileSymbolSummary {
            path: path.to_owned(),
            language: kind.label().to_owned(),
            definitions: parsed.definitions,
            imports: parsed.imports,
        });
    }
    let ranked_symbols = rank_caller_symbols(&files, &churn);
    let callers = collect_callers(repo, &ranked_symbols, limits)?;
    let ranked_callees = rank_callee_symbols(&file_refs, &churn);
    let callee_defs = collect_callees(repo, &ranked_callees, &files)?;
    Ok(CodeGraphArtifact {
        languages_loaded: loaded.into_iter().collect(),
        files,
        callers,
        callees: callee_defs,
    })
}

fn resolve_changed_paths(
    repo_root: &Path,
    base_sha: &str,
    head_sha: &str,
    override_paths: Option<&[String]>,
) -> Result<Vec<String>, StageError> {
    if let Some(paths) = override_paths {
        return Ok(paths
            .iter()
            .filter(|p| !p.is_empty())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect());
    }
    git_diff_name_only(repo_root, base_sha, head_sha, MAX_DIFF_NAMES_BYTES)
        .map_err(|e| gather_err(e.to_string()))
}

pub(crate) fn gather_err(msg: impl Into<String>) -> StageError {
    StageError::execution("gather", msg)
}
