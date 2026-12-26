//! Optional native-Rust `tree-sitter` L2 Gather plugin extracting symbol
//! definitions, imports, 1-hop callers, 1-hop callees/referenced types, and
//! the full production calls of changed functions for pull-request reviews.

mod callees;
mod calls;
mod extract;
pub mod format_delta;
mod render;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use triage_git::CodePrDomain;
use triage_git::diff::is_test_path;
use triage_git::git::{
    git_diff_name_only, git_diff_numstat_churn, git_ls_tree_files, git_resolve_diff_base,
    git_rev_parse, git_show_bounded,
};
use triage_proto::PluginPack;
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience, ContextSection,
};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

use crate::callees::{collect_callees, collect_callers, rank_callee_symbols, rank_caller_symbols};
use crate::calls::collect_production_calls;
use crate::extract::{
    ChangedLines, LanguageKind, analyze_file_source, collect_changed_lines, compiled_language_mask,
    ensure_parser,
};
pub use crate::format_delta::{FormatDeltaAnalyzer, FormatDeltaArtifact, FormatDeltaGatherer};

/// Canonical plugin identifier owning [`CodeGraphArtifact`] (`"triage.code_graph"`).
pub const PLUGIN_ID: &str = "triage.code_graph";
/// Semantic version reported by [`CodeGraphGatherer`].
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-code-graph:gather:v10";
const MAX_DIFF_NAMES_BYTES: usize = 1024 * 1024;
const MAX_LS_TREE_BYTES: usize = 256 * 1024;
const MAX_SIBLING_DIR_LOOKUPS: usize = 16;
const MAX_SIBLING_FILES: usize = 6;
pub(crate) const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;

/// Top-level or member symbol definition extracted via `tree-sitter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: String,
    pub line: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

/// Extracted symbol definitions and imports for one changed source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSymbolSummary {
    pub path: String,
    pub language: String,
    pub definitions: Vec<SymbolDef>,
    pub imports: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub siblings: Vec<String>,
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

/// Full call of a changed function outside the test files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductionCall {
    pub symbol: String,
    pub defined_in: String,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    /// The source lines of the whole call expression.
    pub text: String,
    /// How the function reaches this call, when the call does not use the function's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
}

/// Definition of a function or constant that the arguments of a [`ProductionCall`] name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArgumentDef {
    pub symbol: String,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    /// The source lines of the whole definition.
    pub text: String,
}

/// Lean code-graph artifact (`triage.code_graph/git.code_graph`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeGraphArtifact {
    pub languages_loaded: Vec<String>,
    pub files: Vec<FileSymbolSummary>,
    pub callers: Vec<CallerEdge>,
    #[serde(default)]
    pub callees: Vec<CalleeDef>,
    /// Sorted by path, then line.
    #[serde(default)]
    pub production_calls: Vec<ProductionCall>,
    /// Sorted by path, then line.
    #[serde(default)]
    pub argument_defs: Vec<ArgumentDef>,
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
    pub const fn max_markdown_bytes(&self) -> Option<usize> {
        self.max_markdown_bytes
    }
}

macro_rules! impl_code_graph_setters {
    ($($ty:ty),+ $(,)?) => {
        $(impl $ty {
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
        })+
    };
}

impl_code_graph_setters!(CodeGraphGatherer, CodeGraphPluginPack);

impl PluginPack<CodePrDomain> for CodeGraphPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        let mut gatherer = CodeGraphGatherer::new()?;
        gatherer.limits = self.limits;
        gatherer.max_markdown_bytes = self.max_markdown_bytes;
        engine.add_gather_plugin(gatherer);
        engine.add_gather_plugin(FormatDeltaGatherer::new()?);
        engine.add_analyzer(FormatDeltaAnalyzer::new()?);
        Ok(())
    }
}

fn build_code_graph(
    repo: RepoRef<'_>,
    diff_base: &str,
    changed_paths: &[String],
    limits: CallerLimits,
) -> Result<CodeGraphArtifact, StageError> {
    let targets: Vec<(&str, LanguageKind)> = changed_paths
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
    let target_paths: Vec<&str> = targets.iter().map(|(p, _)| *p).collect();
    let changed_by_file = collect_changed_lines(repo, diff_base, &target_paths);
    // Without the diff, every line counts as near a change, and no function counts as changed.
    let fallback_full_file = ChangedLines {
        hunks: vec![(1, u32::MAX)],
        edits: Vec::new(),
    };
    let untouched = ChangedLines::default();

    let mut parsers = BTreeMap::new();
    let mut loaded = BTreeSet::new();
    let mut files = Vec::new();
    let mut file_refs = Vec::new();
    let mut changed_functions: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (path, kind) in targets {
        ensure_parser(kind, &mut parsers, &mut loaded)?;
        let Some(parser) = parsers.get_mut(&kind) else {
            continue;
        };
        // Expected: skip deleted, binary, non-UTF-8, or oversized generated files.
        let Ok(source) = git_show_bounded(repo.root, repo.head_sha, path, MAX_SOURCE_BYTES) else {
            continue;
        };
        let changed = match &changed_by_file {
            Some(map) => map.get(path).unwrap_or(&untouched),
            None => &fallback_full_file,
        };
        let parsed = analyze_file_source(parser, kind, &source, changed);
        if !parsed.referenced_symbols.is_empty() {
            file_refs.push((path.to_owned(), parsed.referenced_symbols));
        }
        if !is_test_path(path) {
            for name in parsed.changed_functions {
                changed_functions
                    .entry(name)
                    .or_default()
                    .insert(path.to_owned());
            }
        }
        files.push(FileSymbolSummary {
            path: path.to_owned(),
            language: kind.label().to_owned(),
            definitions: parsed.definitions,
            imports: parsed.imports,
            siblings: Vec::new(),
        });
    }
    collect_siblings(repo, &mut files, changed_paths, &churn);
    let ranked_symbols = rank_caller_symbols(&files, &churn);
    let callers = collect_callers(repo, &ranked_symbols, limits)?;
    let ranked_callees = rank_callee_symbols(&file_refs, &churn);
    let callee_defs = collect_callees(repo, &ranked_callees, &files)?;
    let (production_calls, argument_defs) =
        collect_production_calls(repo, &changed_functions, &mut parsers)?;
    Ok(CodeGraphArtifact {
        languages_loaded: loaded.into_iter().collect(),
        files,
        callers,
        callees: callee_defs,
        production_calls,
        argument_defs,
    })
}

fn collect_siblings(
    repo: RepoRef<'_>,
    files: &mut [FileSymbolSummary],
    changed_paths: &[String],
    churn: &BTreeMap<String, u64>,
) {
    if files.is_empty() {
        return;
    }
    let changed_set: BTreeSet<&str> = changed_paths.iter().map(String::as_str).collect();
    let mut dir_scores: BTreeMap<String, (bool, u64)> = BTreeMap::new();
    for file in files.iter() {
        let dir = parent_dir(&file.path);
        let non_test = !is_test_path(&file.path);
        let file_churn = churn.get(&file.path).copied().unwrap_or(0);
        let entry = dir_scores.entry(dir.to_owned()).or_insert((false, 0));
        if non_test && !entry.0 {
            *entry = (true, file_churn);
        } else if non_test == entry.0 {
            entry.1 = entry.1.max(file_churn);
        }
    }
    let mut ranked_dirs: Vec<(String, bool, u64)> = dir_scores
        .into_iter()
        .map(|(dir, (non_test, max_churn))| (dir, non_test, max_churn))
        .collect();
    ranked_dirs.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked_dirs.truncate(MAX_SIBLING_DIR_LOOKUPS);

    let mut dir_entries: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (dir, _, _) in ranked_dirs {
        // Expected: skip sibling lookup if ls-tree fails or directory is absent at head.
        let Ok(entries) = git_ls_tree_files(repo.root, repo.head_sha, &dir, MAX_LS_TREE_BYTES)
        else {
            continue;
        };
        let filtered: Vec<String> = entries
            .into_iter()
            .filter(|p| !changed_set.contains(p.as_str()) && is_sibling_source_file(p))
            .collect();
        dir_entries.insert(dir, filtered);
    }

    for file in files.iter_mut() {
        let dir = parent_dir(&file.path);
        let Some(candidates) = dir_entries.get(dir) else {
            continue;
        };
        let file_ext = path_ext(&file.path);
        let mut ranked: Vec<&str> = candidates.iter().map(String::as_str).collect();
        ranked.sort_by_key(|p| (is_test_path(p), path_ext(p) != file_ext, file_basename(p)));
        ranked.truncate(MAX_SIBLING_FILES);
        file.siblings = ranked
            .into_iter()
            .map(|p| file_basename(p).to_owned())
            .collect();
    }
}

fn parent_dir(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(dir, _)| dir)
}

fn file_basename(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, name)| name)
}

fn path_ext(path: &str) -> Option<&str> {
    Path::new(path).extension().and_then(|e| e.to_str())
}

fn is_sibling_source_file(path: &str) -> bool {
    let lower_name = file_basename(path).to_ascii_lowercase();
    if lower_name.ends_with(".min.js")
        || lower_name.ends_with(".min.mjs")
        || lower_name.ends_with(".min.cjs")
    {
        return false;
    }
    if LanguageKind::from_path(path).is_some() {
        return true;
    }
    path_ext(path).is_some_and(|ext| {
        matches!(
            ext.to_ascii_lowercase().as_str(),
            "mts"
                | "cts"
                | "pyi"
                | "rb"
                | "kt"
                | "kts"
                | "scala"
                | "cs"
                | "c"
                | "h"
                | "cc"
                | "cpp"
                | "hpp"
                | "php"
                | "swift"
                | "sql"
                | "proto"
                | "graphql"
                | "gql"
        )
    })
}

pub(crate) fn resolve_changed_paths(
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
