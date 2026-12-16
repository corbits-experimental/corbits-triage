//! Optional native-Rust `tree-sitter` L2 Gather plugin extracting symbol
//! definitions, imports, 1-hop callers, 1-hop callees, referenced types, and
//! potentially unresolved local imports for pull-request reviews.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tree_sitter::{Language, Node, Parser};
use triage_git::CodePrDomain;
use triage_git::diff::parse_unified_diff;
use triage_git::git::{
    git_diff_bounded_paths, git_diff_name_only, git_diff_numstat_churn, git_grep_bounded,
    git_resolve_diff_base, git_rev_parse, git_show_bounded,
};
use triage_proto::PluginPack;
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience, ContextSection,
};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

/// Canonical plugin identifier owning [`CodeGraphArtifact`] (`"triage.code_graph"`).
pub const PLUGIN_ID: &str = "triage.code_graph";
/// Semantic version reported by [`CodeGraphGatherer`].
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

const BUILTIN_TYPES: &str = "any arc array arraylist bigint bool boolean box btreemap byte \
    bytearray bytes char class comparable console date dict document double error exception false \
    float float32 float64 frozenset hashmap hashset illegalargumentexception int16 int32 int64 \
    int8 integer ioexception isize json linkedlist list long map math never none null \
    nullpointerexception number object option optional partial promise rc readonly record regexp \
    required result rune runtimeexception self set str stream string stringbuilder super symbol \
    this throwable true tuple uint uint16 uint32 uint64 uint8 uint8array uintptr undefined union \
    unknown usize vec void weakmap weakset window";
const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-code-graph:gather:v7";
const DECL_MODIFIERS: &str = "abstract async const data declare default export extern final get \
    inline internal native open override private protected pub public readonly sealed set static \
    strictfp suspend synchronized unsafe virtual";
const GENERIC_CALLER_SYMBOLS: &str = "__eq__ __hash__ __init__ __repr__ __str__ apply build call \
    check clear clone close constructor count create default delete destroy dispose empty equals \
    error exec execute from get handle hashcode index init into is_empty isempty items length \
    load main new open parse process read render reset run save send set setup size start stop \
    teardown test to_string tostring update valid value valueof values write";
const GREP_EXCLUDED_PATHSPECS: &[&str] = &[
    ".",
    ":(exclude)*.lock",
    ":(exclude)*.min.css",
    ":(exclude)*.min.js",
    ":(exclude)*Cargo.lock",
    ":(exclude)*package-lock.json",
    ":(exclude)*pnpm-lock.yaml",
    ":(exclude)*yarn.lock",
];
const HUNK_LINE_PADDING: u32 = 5;
const MAX_CALLEE_DEFS: usize = 32;
const MAX_CALLEE_GREP_INVOCATIONS: usize = 48;
const MAX_CALLEE_MATCHES_PER_FILE: usize = 16;
const MAX_CALLEE_SNIPPET_CHARS: usize = 240;
const MAX_CALLEE_SNIPPET_LINES: usize = 4;
const MAX_DIFF_BYTES: usize = 4 * 1024 * 1024;
const MAX_DIFF_NAMES_BYTES: usize = 1024 * 1024;
const MAX_GREP_BYTES_PER_SYMBOL: usize = 256 * 1024;
const MAX_GREP_INVOCATIONS: usize = 48;
const MAX_IMPORT_BLOB_CACHE_ENTRIES: usize = 32;
const MAX_PARSED_SOURCE_FILES: usize = 64;
const MAX_SNIPPET_CHARS: usize = 120;
const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;
const MAX_UNRESOLVED_IMPORT_CHECKS: usize = 96;
const MAX_UNRESOLVED_IMPORTS: usize = 12;
const MIN_CALLER_SYMBOL_LEN: usize = 4;
const TRUNCATION_NOTICE: &str = "\n... (code graph truncated to budget)\n";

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

/// Potentially unresolved explicit local import in a changed source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnresolvedImport {
    pub source_path: String,
    pub symbol: String,
    pub target_path: String,
}

/// Lean code-graph artifact (`triage.code_graph/git.code_graph`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeGraphArtifact {
    pub languages_loaded: Vec<String>,
    pub files: Vec<FileSymbolSummary>,
    pub callers: Vec<CallerEdge>,
    #[serde(default)]
    pub callees: Vec<CalleeDef>,
    #[serde(default)]
    pub unresolved_imports: Vec<UnresolvedImport>,
}

impl CodeGraphArtifact {
    const fn is_empty(&self) -> bool {
        self.files.is_empty()
            && self.callers.is_empty()
            && self.callees.is_empty()
            && self.unresolved_imports.is_empty()
    }

    /// Renders this code graph as unlimited markdown.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        self.render_markdown_bounded(None)
    }

    /// Renders this code graph as markdown, optionally truncating to at most `max_bytes`
    /// UTF-8 bytes at a newline boundary (`None` = unlimited).
    #[must_use]
    pub fn render_markdown_bounded(&self, max_bytes: Option<usize>) -> String {
        if self.is_empty() {
            let msg = "No supported source files changed.".to_owned();
            return match max_bytes {
                Some(lim) => truncate_markdown_to_budget(msg, lim),
                None => msg,
            };
        }
        let mut out = String::from("## Code Graph\n\n");
        self.write_markdown_body(&mut out, max_bytes);
        match max_bytes {
            Some(lim) => truncate_markdown_to_budget(out, lim),
            None => out,
        }
    }

    fn render_markdown_body(&self, max_bytes: Option<usize>) -> String {
        let mut out = String::new();
        self.write_markdown_body(&mut out, max_bytes);
        match max_bytes {
            Some(lim) => truncate_markdown_to_budget(out, lim),
            None => out,
        }
    }

    fn write_markdown_body(&self, out: &mut String, max_bytes: Option<usize>) {
        let _ = writeln!(
            out,
            "Languages loaded: {}",
            if self.languages_loaded.is_empty() {
                "none".to_owned()
            } else {
                self.languages_loaded.join(", ")
            }
        );
        let callers_full = self.render_callers_section(max_bytes);
        let callee_defs_full = self.render_callees_section(max_bytes);
        let unresolved_full = self.render_unresolved_section(max_bytes);
        let has_symbols = !self.files.is_empty();
        let has_callers = !callers_full.is_empty();
        let has_callee_defs = !callee_defs_full.is_empty();
        let has_unresolved = !unresolved_full.is_empty();
        let has_tail = has_callee_defs || has_unresolved;

        let avail = max_bytes.map(|lim| lim.saturating_sub(out.len()));
        let total_weight = usize::from(has_symbols) * 30
            + usize::from(has_callers) * 35
            + usize::from(has_tail) * 35;
        let tail_full_len = callee_defs_full.len().saturating_add(unresolved_full.len());

        if has_symbols {
            if has_callers || has_tail {
                let symbols_limit = max_bytes.map(|lim| {
                    let body_avail = avail.unwrap_or(0);
                    let denom = total_weight.max(1);
                    let callers_share = if has_callers {
                        callers_full
                            .len()
                            .min(body_avail.saturating_mul(35) / denom)
                    } else {
                        0
                    };
                    let tail_share = if has_tail {
                        tail_full_len.min(body_avail.saturating_mul(35) / denom)
                    } else {
                        0
                    };
                    lim.saturating_sub(callers_share.saturating_add(tail_share))
                });
                self.write_changed_symbols_reserved(out, symbols_limit);
            } else {
                self.write_changed_symbols_unreserved(out, max_bytes);
            }
        }

        if has_callers && max_bytes.is_none_or(|lim| out.len() <= lim) {
            if has_tail {
                let callers_limit = max_bytes.map(|lim| {
                    let body_avail = avail.unwrap_or(0);
                    let denom = total_weight.max(1);
                    let tail_share = tail_full_len.min(body_avail.saturating_mul(35) / denom);
                    lim.saturating_sub(tail_share)
                });
                self.write_callers_reserved(out, callers_limit);
            } else {
                out.push_str(&callers_full);
            }
        }

        if has_callee_defs && max_bytes.is_none_or(|lim| out.len() <= lim) {
            if has_unresolved {
                let callees_limit = max_bytes.map(|lim| {
                    let rem = lim.saturating_sub(out.len());
                    let unresolved_share = unresolved_full.len().min(rem.saturating_mul(35) / 100);
                    lim.saturating_sub(unresolved_share)
                });
                self.write_callees_reserved(out, callees_limit);
            } else {
                out.push_str(&callee_defs_full);
            }
        }

        if has_unresolved && max_bytes.is_none_or(|lim| out.len() <= lim) {
            out.push_str(&unresolved_full);
        }
    }

    fn write_changed_symbols_unreserved(&self, out: &mut String, max_bytes: Option<usize>) {
        out.push_str("\n### Changed Symbols\n");
        for file in &self.files {
            if max_bytes.is_some_and(|lim| out.len() > lim) {
                break;
            }
            write_file_symbol_entry(out, file);
        }
    }

    fn write_changed_symbols_reserved(&self, out: &mut String, symbols_limit: Option<usize>) {
        write_bounded_section(
            out,
            symbols_limit,
            &BoundedSection {
                heading: "\n### Changed Symbols\n",
                items: &self.files,
                write_item: write_file_symbol_entry,
                format_omitted: format_omitted_files_notice,
            },
        );
    }

    fn write_callers_reserved(&self, out: &mut String, callers_limit: Option<usize>) {
        write_bounded_section(
            out,
            callers_limit,
            &BoundedSection {
                heading: "\n### 1-Hop Callers\n\n| Symbol | Defined In | Caller | Line | Snippet |\n| --- | --- | --- | --- | --- |\n",
                items: &self.callers,
                write_item: write_caller_row,
                format_omitted: |n| format_omitted_items_notice(n, "caller", "callers"),
            },
        );
    }

    fn write_callees_reserved(&self, out: &mut String, callees_limit: Option<usize>) {
        write_bounded_section(
            out,
            callees_limit,
            &BoundedSection {
                heading: "\n### Referenced Callee & Type Definitions\n\n| Symbol | Defined In | Line | Signature |\n| --- | --- | --- | --- |\n",
                items: &self.callees,
                write_item: write_callee_row,
                format_omitted: |n| {
                    format_omitted_items_notice(n, "callee definition", "callee definitions")
                },
            },
        );
    }

    fn render_callers_section(&self, max_bytes: Option<usize>) -> String {
        if self.callers.is_empty() {
            return String::new();
        }
        let mut buf = String::from(
            "\n### 1-Hop Callers\n\n| Symbol | Defined In | Caller | Line | Snippet |\n| --- | --- | --- | --- | --- |\n",
        );
        for edge in &self.callers {
            if max_bytes.is_some_and(|lim| buf.len() > lim) {
                break;
            }
            write_caller_row(&mut buf, edge);
        }
        buf
    }

    fn render_callees_section(&self, max_bytes: Option<usize>) -> String {
        if self.callees.is_empty() {
            return String::new();
        }
        let mut buf = String::from(
            "\n### Referenced Callee & Type Definitions\n\n| Symbol | Defined In | Line | Signature |\n| --- | --- | --- | --- |\n",
        );
        for callee in &self.callees {
            if max_bytes.is_some_and(|lim| buf.len() > lim) {
                break;
            }
            write_callee_row(&mut buf, callee);
        }
        buf
    }

    fn render_unresolved_section(&self, max_bytes: Option<usize>) -> String {
        if self.unresolved_imports.is_empty() {
            return String::new();
        }
        let mut buf = String::from(
            "\n### Potentially Unresolved Imports\n\n| Source | Symbol | Target |\n| --- | --- | --- |\n",
        );
        for item in &self.unresolved_imports {
            if max_bytes.is_some_and(|lim| buf.len() > lim) {
                break;
            }
            let _ = writeln!(
                buf,
                "| {} | {} | {} |",
                sanitize_md(&item.source_path),
                sanitize_md(&item.symbol),
                sanitize_md(&item.target_path),
            );
        }
        buf
    }
}

impl ArtifactSpec for CodeGraphArtifact {
    const PLUGIN: &'static str = PLUGIN_ID;
    const NAME: &'static str = "git.code_graph";
    const SCHEMA: &'static str = "triage.code_graph.v1";
    const AUDIENCE: Audience = Audience::Lean;
}

const _: [(); 1] = [(); CodeGraphArtifact::IS_VALID as usize];

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CallerLimits {
    callers: Option<usize>,
    callers_per_symbol: Option<usize>,
    matches_per_file: Option<usize>,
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
        let artifact = build_code_graph(&r.repo_root, &diff_base, &head_sha, &paths, self.limits)?;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LanguageKind {
    TypeScript,
    Tsx,
    Python,
    Rust,
    Go,
    Java,
}

impl LanguageKind {
    fn from_path(path: &str) -> Option<Self> {
        match Path::new(path).extension()?.to_str()? {
            "ts" | "js" | "mjs" | "cjs" => Some(Self::TypeScript),
            "tsx" | "jsx" => Some(Self::Tsx),
            "py" => Some(Self::Python),
            "rs" => Some(Self::Rust),
            "go" => Some(Self::Go),
            "java" => Some(Self::Java),
            _ => None,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::TypeScript | Self::Tsx => "typescript",
            Self::Python => "python",
            Self::Rust => "rust",
            Self::Go => "go",
            Self::Java => "java",
        }
    }
}

const fn compiled_language_mask() -> u8 {
    (cfg!(feature = "lang-ts") as u8)
        | ((cfg!(feature = "lang-py") as u8) << 1)
        | ((cfg!(feature = "lang-rust") as u8) << 2)
        | ((cfg!(feature = "lang-go") as u8) << 3)
        | ((cfg!(feature = "lang-java") as u8) << 4)
}

fn ensure_parser(
    kind: LanguageKind,
    parsers: &mut BTreeMap<LanguageKind, Parser>,
    loaded: &mut BTreeSet<String>,
) -> Result<(), StageError> {
    if parsers.contains_key(&kind) {
        return Ok(());
    }
    let grammar: Option<Language> = match kind {
        #[cfg(feature = "lang-ts")]
        LanguageKind::TypeScript => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
        #[cfg(feature = "lang-ts")]
        LanguageKind::Tsx => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        #[cfg(feature = "lang-py")]
        LanguageKind::Python => Some(tree_sitter_python::LANGUAGE.into()),
        #[cfg(feature = "lang-rust")]
        LanguageKind::Rust => Some(tree_sitter_rust::LANGUAGE.into()),
        #[cfg(feature = "lang-go")]
        LanguageKind::Go => Some(tree_sitter_go::LANGUAGE.into()),
        #[cfg(feature = "lang-java")]
        LanguageKind::Java => Some(tree_sitter_java::LANGUAGE.into()),
        #[cfg(not(all(
            feature = "lang-ts",
            feature = "lang-py",
            feature = "lang-rust",
            feature = "lang-go",
            feature = "lang-java"
        )))]
        _ => None,
    };
    let Some(grammar) = grammar else {
        return Ok(());
    };
    let mut parser = Parser::new();
    parser
        .set_language(&grammar)
        .map_err(|e| gather_err(format!("grammar error: {e}")))?;
    loaded.insert(kind.label().to_owned());
    parsers.insert(kind, parser);
    Ok(())
}

fn is_test_path(path: &str) -> bool {
    let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
    let lower_name = name.to_ascii_lowercase();
    dir.split('/').any(|s| {
        s.eq_ignore_ascii_case("test")
            || s.eq_ignore_ascii_case("tests")
            || s.eq_ignore_ascii_case("__tests__")
            || s.eq_ignore_ascii_case("__snapshots__")
            || s.eq_ignore_ascii_case("fixtures")
            || s.eq_ignore_ascii_case("testdata")
    }) || lower_name.starts_with("test_")
        || lower_name.contains(".test.")
        || lower_name.contains(".spec.")
        || lower_name.contains("_test.")
}

#[derive(Clone, Copy)]
struct RepoRef<'a> {
    root: &'a Path,
    head_sha: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExplicitLocalImport {
    kind: LanguageKind,
    module_spec: String,
    symbol: String,
}

struct ParsedFile {
    definitions: Vec<SymbolDef>,
    imports: Vec<String>,
    referenced_symbols: BTreeSet<String>,
    explicit_imports: Vec<ExplicitLocalImport>,
}

struct BoundedSection<'a, T, F, N> {
    heading: &'a str,
    items: &'a [T],
    write_item: F,
    format_omitted: N,
}

fn is_generic_caller_symbol(name: &str) -> bool {
    GENERIC_CALLER_SYMBOLS
        .split(' ')
        .any(|g| g.eq_ignore_ascii_case(name))
}

fn is_builtin_type(name: &str) -> bool {
    BUILTIN_TYPES
        .split(' ')
        .any(|b| b.eq_ignore_ascii_case(name))
}

fn is_eligible_callee_symbol(name: &str) -> bool {
    name.chars().count() >= MIN_CALLER_SYMBOL_LEN
        && !is_generic_caller_symbol(name)
        && !is_builtin_type(name)
}

fn rank_symbols_by_origin<'a>(
    origins: BTreeMap<&'a str, BTreeSet<&'a str>>,
    churn: &BTreeMap<String, u64>,
) -> Vec<(&'a str, BTreeSet<&'a str>)> {
    let mut ranked: Vec<(&'a str, BTreeSet<&'a str>, bool, u64)> = origins
        .into_iter()
        .map(|(symbol, sym_origins)| {
            let has_non_test = sym_origins.iter().any(|p| !is_test_path(p));
            let max_churn = sym_origins
                .iter()
                .filter(|p| !has_non_test || !is_test_path(p))
                .map(|p| churn.get(*p).copied().unwrap_or(0))
                .max()
                .unwrap_or(0);
            (symbol, sym_origins, has_non_test, max_churn)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.0.cmp(b.0))
    });
    ranked
        .into_iter()
        .map(|(symbol, sym_origins, _, _)| (symbol, sym_origins))
        .collect()
}

fn rank_caller_symbols<'a>(
    files: &'a [FileSymbolSummary],
    churn: &BTreeMap<String, u64>,
) -> Vec<(&'a str, BTreeSet<&'a str>)> {
    let mut origins: BTreeMap<&'a str, BTreeSet<&'a str>> = BTreeMap::new();
    for file in files {
        for def in &file.definitions {
            if def.name.chars().count() >= MIN_CALLER_SYMBOL_LEN
                && !is_generic_caller_symbol(&def.name)
            {
                origins.entry(&def.name).or_default().insert(&file.path);
            }
        }
    }
    rank_symbols_by_origin(origins, churn)
}

fn rank_callee_symbols<'a>(
    file_refs: &'a [(String, BTreeSet<String>)],
    churn: &BTreeMap<String, u64>,
) -> Vec<(&'a str, BTreeSet<&'a str>)> {
    let mut origins: BTreeMap<&'a str, BTreeSet<&'a str>> = BTreeMap::new();
    for (path, symbols) in file_refs {
        for symbol in symbols {
            origins
                .entry(symbol.as_str())
                .or_default()
                .insert(path.as_str());
        }
    }
    rank_symbols_by_origin(origins, churn)
}

fn merge_line_ranges(mut ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(end);
            continue;
        }
        merged.push((start, end));
    }
    merged
}

fn collect_changed_hunk_ranges(
    repo: RepoRef<'_>,
    diff_base: &str,
    target_paths: &[&str],
) -> Option<BTreeMap<String, Vec<(u32, u32)>>> {
    if target_paths.is_empty() {
        return Some(BTreeMap::new());
    }
    // Expected: fall back to full-file scanning if diff exceeds MAX_DIFF_BYTES or fails.
    let raw = git_diff_bounded_paths(
        repo.root,
        diff_base,
        repo.head_sha,
        target_paths,
        MAX_DIFF_BYTES,
    )
    .ok()?;
    let parsed = parse_unified_diff(&raw);
    let mut map: BTreeMap<String, Vec<(u32, u32)>> = BTreeMap::new();
    for file in parsed.files {
        let Some(path) = file.new_path else {
            continue;
        };
        let mut ranges = Vec::new();
        for hunk in &file.hunks {
            if let Some((start, end)) = hunk.new_line_range() {
                ranges.push((
                    start.saturating_sub(HUNK_LINE_PADDING).max(1),
                    end.saturating_add(HUNK_LINE_PADDING),
                ));
            } else if hunk.new_start > 0 {
                ranges.push((
                    hunk.new_start.saturating_sub(HUNK_LINE_PADDING).max(1),
                    hunk.new_start.saturating_add(HUNK_LINE_PADDING),
                ));
            }
        }
        if !ranges.is_empty() {
            map.insert(path, merge_line_ranges(ranges));
        }
    }
    Some(map)
}

fn build_code_graph(
    repo_root: &Path,
    diff_base: &str,
    head_sha: &str,
    changed_paths: &[String],
    limits: CallerLimits,
) -> Result<CodeGraphArtifact, StageError> {
    let repo = RepoRef {
        root: repo_root,
        head_sha,
    };
    let mut targets: Vec<(&str, LanguageKind)> = changed_paths
        .iter()
        .filter_map(|p| LanguageKind::from_path(p).map(|k| (p.as_str(), k)))
        .collect();
    // Expected: fall back to zero churn if numstat fails.
    let churn = if targets.is_empty() {
        BTreeMap::new()
    } else {
        git_diff_numstat_churn(repo_root, diff_base, head_sha, MAX_DIFF_NAMES_BYTES)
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
    let mut file_explicit_imports = Vec::new();
    for (path, kind) in targets {
        ensure_parser(kind, &mut parsers, &mut loaded)?;
        let Some(parser) = parsers.get_mut(&kind) else {
            continue;
        };
        // Expected: skip deleted, binary, non-UTF-8, or oversized generated files.
        let Ok(source) = git_show_bounded(repo_root, head_sha, path, MAX_SOURCE_BYTES) else {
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
        if !parsed.explicit_imports.is_empty() {
            file_explicit_imports.push((path.to_owned(), parsed.explicit_imports));
        }
        files.push(FileSymbolSummary {
            path: path.to_owned(),
            language: kind.label().to_owned(),
            definitions: parsed.definitions,
            imports: parsed.imports,
        });
    }
    let ranked_symbols = rank_caller_symbols(&files, &churn);
    let callers = collect_callers(repo_root, head_sha, &ranked_symbols, limits)?;
    let ranked_callees = rank_callee_symbols(&file_refs, &churn);
    let callee_defs = collect_callees(repo, &ranked_callees, &files)?;
    let unresolved_imports = collect_unresolved_imports(repo, &file_explicit_imports);
    Ok(CodeGraphArtifact {
        languages_loaded: loaded.into_iter().collect(),
        files,
        callers,
        callees: callee_defs,
        unresolved_imports,
    })
}

fn analyze_file_source(
    parser: &mut Parser,
    kind: LanguageKind,
    source: &str,
    hunk_ranges: &[(u32, u32)],
) -> ParsedFile {
    let Some(tree) = parser.parse(source, None) else {
        return ParsedFile {
            definitions: Vec::new(),
            imports: Vec::new(),
            referenced_symbols: BTreeSet::new(),
            explicit_imports: Vec::new(),
        };
    };
    let mut definitions = Vec::new();
    let mut imports = BTreeSet::new();
    let mut explicit_imports = Vec::new();
    let mut cursor = tree.walk();
    loop {
        let node = cursor.node();
        if let Some(sym_kind) = symbol_kind(kind, node)
            && let Some(name_node) = node.child_by_field_name("name")
            && let Some(name) = name_node.utf8_text(source.as_bytes()).ok().map(str::trim)
            && !name.is_empty()
        {
            definitions.push(SymbolDef {
                name: name.to_owned(),
                kind: sym_kind.to_owned(),
                line: u32::try_from(name_node.start_position().row)
                    .unwrap_or(u32::MAX)
                    .saturating_add(1),
            });
        }
        collect_import(kind, node, source, &mut imports);
        collect_explicit_imports(kind, node, source, &mut explicit_imports);
        let descend = match kind {
            LanguageKind::TypeScript | LanguageKind::Tsx => node.kind() != "statement_block",
            LanguageKind::Python => {
                !(node.kind() == "block"
                    && node
                        .parent()
                        .is_some_and(|p| p.kind() == "function_definition"))
            }
            LanguageKind::Rust | LanguageKind::Go | LanguageKind::Java => node.kind() != "block",
        };
        if descend && cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                let local_defs: BTreeSet<&str> =
                    definitions.iter().map(|d| d.name.as_str()).collect();
                let mut referenced_symbols = BTreeSet::new();
                if !hunk_ranges.is_empty() {
                    collect_referenced_symbols(
                        tree.root_node(),
                        RefQuery {
                            kind,
                            source,
                            hunk_ranges,
                        },
                        &mut referenced_symbols,
                    );
                    referenced_symbols.retain(|sym| {
                        is_eligible_callee_symbol(sym) && !local_defs.contains(sym.as_str())
                    });
                }
                return ParsedFile {
                    definitions,
                    imports: imports.into_iter().collect(),
                    referenced_symbols,
                    explicit_imports,
                };
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RefQuery<'a> {
    kind: LanguageKind,
    source: &'a str,
    hunk_ranges: &'a [(u32, u32)],
}

fn ranges_overlap(ranges: &[(u32, u32)], start: u32, end: u32) -> bool {
    ranges.iter().any(|&(lo, hi)| start <= hi && end >= lo)
}

fn node_text<'a>(node: Node<'_>, source: &'a str) -> Option<&'a str> {
    node.utf8_text(source.as_bytes())
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn collect_referenced_symbols(root: Node<'_>, query: RefQuery<'_>, out: &mut BTreeSet<String>) {
    let mut cursor = root.walk();
    loop {
        let node = cursor.node();
        let start = u32::try_from(node.start_position().row)
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        let end = u32::try_from(node.end_position().row)
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        let overlaps = ranges_overlap(query.hunk_ranges, start, end);
        if overlaps {
            extract_node_references(query.kind, node, query.source, out);
            if cursor.goto_first_child() {
                continue;
            }
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                return;
            }
        }
    }
}

fn extract_node_references(
    kind: LanguageKind,
    node: Node<'_>,
    source: &str,
    out: &mut BTreeSet<String>,
) {
    use LanguageKind as L;
    let mut push_node = |target: Node<'_>| {
        if let Some(name) = node_text(target, source) {
            out.insert(name.to_owned());
        }
    };
    match (kind, node.kind()) {
        (L::TypeScript | L::Tsx, "call_expression") => {
            if let Some(func) = node.child_by_field_name("function") {
                extract_ts_callable(func, source, out);
            }
        }
        (L::TypeScript | L::Tsx, "new_expression") => {
            if let Some(ctor) = node.child_by_field_name("constructor") {
                extract_ts_callable(ctor, source, out);
            }
        }
        (L::TypeScript | L::Tsx, "extends_clause") => {
            let mut walk = node.walk();
            for child in node.named_children(&mut walk) {
                extract_ts_callable(child, source, out);
            }
        }
        (L::TypeScript | L::Tsx | L::Rust | L::Go | L::Java, "type_identifier") => {
            push_node(node);
        }
        (L::Python, "call") => {
            if let Some(func) = node.child_by_field_name("function") {
                extract_py_callable(func, source, out);
            }
        }
        (L::Python, "type") => {
            collect_python_type_names(node, source, out);
        }
        (L::Python, "class_definition") => {
            if let Some(supers) = node.child_by_field_name("superclasses") {
                let mut walk = supers.walk();
                for child in supers.named_children(&mut walk) {
                    extract_py_callable(child, source, out);
                }
            }
        }
        (L::Python, "decorator") => {
            let mut walk = node.walk();
            for child in node.named_children(&mut walk) {
                if child.kind() != "call" {
                    extract_py_callable(child, source, out);
                }
            }
        }
        (L::Rust, "call_expression") => {
            if let Some(func) = node.child_by_field_name("function") {
                extract_rust_callable(func, source, out);
            }
        }
        (L::Go, "call_expression") => {
            if let Some(func) = node.child_by_field_name("function") {
                match func.kind() {
                    "identifier" => push_node(func),
                    "selector_expression" => {
                        if let Some(field) = func.child_by_field_name("field") {
                            push_node(field);
                        }
                    }
                    _ => {}
                }
            }
        }
        (L::Java, "method_invocation") => {
            if let Some(name) = node.child_by_field_name("name") {
                push_node(name);
            }
        }
        _ => {}
    }
}

fn extract_ts_callable(node: Node<'_>, source: &str, out: &mut BTreeSet<String>) {
    match node.kind() {
        "identifier" => {
            if let Some(name) = node_text(node, source) {
                out.insert(name.to_owned());
            }
        }
        "member_expression" => {
            if let Some(prop) = node.child_by_field_name("property")
                && let Some(name) = node_text(prop, source)
            {
                out.insert(name.to_owned());
            }
        }
        _ => {}
    }
}

fn extract_py_callable(node: Node<'_>, source: &str, out: &mut BTreeSet<String>) {
    match node.kind() {
        "identifier" => {
            if let Some(name) = node_text(node, source) {
                out.insert(name.to_owned());
            }
        }
        "attribute" => {
            if let Some(attr) = node.child_by_field_name("attribute")
                && let Some(name) = node_text(attr, source)
            {
                out.insert(name.to_owned());
            }
        }
        _ => {}
    }
}

fn collect_python_type_names(root: Node<'_>, source: &str, out: &mut BTreeSet<String>) {
    let mut cursor = root.walk();
    loop {
        let node = cursor.node();
        let descend = match node.kind() {
            "identifier" => {
                if let Some(name) = node_text(node, source) {
                    out.insert(name.to_owned());
                }
                false
            }
            "attribute" => {
                if let Some(attr) = node.child_by_field_name("attribute")
                    && let Some(name) = node_text(attr, source)
                {
                    out.insert(name.to_owned());
                }
                false
            }
            "string" => false,
            _ => true,
        };
        if descend && cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() || cursor.node() == root {
                return;
            }
        }
    }
}

fn extract_rust_callable(node: Node<'_>, source: &str, out: &mut BTreeSet<String>) {
    match node.kind() {
        "identifier" => {
            if let Some(name) = node_text(node, source) {
                out.insert(name.to_owned());
            }
        }
        "field_expression" => {
            if let Some(field) = node.child_by_field_name("field")
                && let Some(name) = node_text(field, source)
            {
                out.insert(name.to_owned());
            }
        }
        "scoped_identifier" => {
            if let Some(name_node) = node.child_by_field_name("name")
                && let Some(name) = node_text(name_node, source)
            {
                out.insert(name.to_owned());
            }
        }
        "generic_function" => {
            if let Some(inner) = node.child_by_field_name("function") {
                extract_rust_callable(inner, source, out);
            }
        }
        _ => {}
    }
}

fn collect_explicit_imports(
    kind: LanguageKind,
    node: Node<'_>,
    source: &str,
    out: &mut Vec<ExplicitLocalImport>,
) {
    use LanguageKind as L;
    match (kind, node.kind()) {
        (L::Python, "import_from_statement") => {
            let Some(module_spec) = node
                .child_by_field_name("module_name")
                .and_then(|n| node_text(n, source))
            else {
                return;
            };
            if module_spec.ends_with('.') {
                return;
            }
            let mut walk = node.walk();
            for child in node.children_by_field_name("name", &mut walk) {
                let target = match child.kind() {
                    "aliased_import" => child.child_by_field_name("name"),
                    "dotted_name" | "identifier" => Some(child),
                    _ => None,
                };
                if let Some(sym) = target.and_then(|n| node_text(n, source))
                    && !sym.contains('.')
                    && sym != "*"
                {
                    out.push(ExplicitLocalImport {
                        kind,
                        module_spec: module_spec.to_owned(),
                        symbol: sym.to_owned(),
                    });
                }
            }
        }
        (L::TypeScript | L::Tsx, "import_statement") => {
            let Some(raw_src) = node
                .child_by_field_name("source")
                .and_then(|n| node_text(n, source))
            else {
                return;
            };
            let module_spec = raw_src.trim_matches(['"', '\'', '`']);
            if !module_spec.starts_with("./") && !module_spec.starts_with("../") {
                return;
            }
            collect_ts_named_imports(node, source, module_spec, out);
        }
        (L::Rust, "use_declaration") => {
            if let Some(arg) = node.child_by_field_name("argument") {
                collect_rust_use_items(arg, source, "", out);
            }
        }
        _ => {}
    }
}

fn collect_ts_named_imports(
    import_node: Node<'_>,
    source: &str,
    module_spec: &str,
    out: &mut Vec<ExplicitLocalImport>,
) {
    let mut walk = import_node.walk();
    for child in import_node.named_children(&mut walk) {
        if child.kind() != "import_clause" {
            continue;
        }
        let mut clause_walk = child.walk();
        for clause_child in child.named_children(&mut clause_walk) {
            if clause_child.kind() != "named_imports" {
                continue;
            }
            let mut spec_walk = clause_child.walk();
            for spec in clause_child.named_children(&mut spec_walk) {
                if spec.kind() == "import_specifier"
                    && let Some(sym) = spec
                        .child_by_field_name("name")
                        .and_then(|n| node_text(n, source))
                    && sym != "default"
                {
                    out.push(ExplicitLocalImport {
                        kind: LanguageKind::TypeScript,
                        module_spec: module_spec.to_owned(),
                        symbol: sym.to_owned(),
                    });
                }
            }
        }
    }
}

fn join_rust_path(prefix: &str, segment: &str) -> String {
    if prefix.is_empty() {
        segment.to_owned()
    } else if segment.is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}::{segment}")
    }
}

fn collect_rust_use_items(
    node: Node<'_>,
    source: &str,
    prefix: &str,
    out: &mut Vec<ExplicitLocalImport>,
) {
    match node.kind() {
        "use_as_clause" => {
            if let Some(path) = node.child_by_field_name("path") {
                collect_rust_use_items(path, source, prefix, out);
            }
        }
        "scoped_identifier" => {
            let path_seg = node
                .child_by_field_name("path")
                .and_then(|n| node_text(n, source))
                .unwrap_or("");
            let Some(sym) = node
                .child_by_field_name("name")
                .and_then(|n| node_text(n, source))
            else {
                return;
            };
            let full_mod = join_rust_path(prefix, path_seg);
            if is_rust_local_prefix(&full_mod) && sym != "self" {
                out.push(ExplicitLocalImport {
                    kind: LanguageKind::Rust,
                    module_spec: full_mod,
                    symbol: sym.to_owned(),
                });
            }
        }
        "scoped_use_list" => {
            let path_seg = node
                .child_by_field_name("path")
                .and_then(|n| node_text(n, source))
                .unwrap_or("");
            let next_prefix = join_rust_path(prefix, path_seg);
            if let Some(list) = node.child_by_field_name("list") {
                let mut walk = list.walk();
                for child in list.named_children(&mut walk) {
                    collect_rust_use_items(child, source, &next_prefix, out);
                }
            }
        }
        "use_list" => {
            let mut walk = node.walk();
            for child in node.named_children(&mut walk) {
                collect_rust_use_items(child, source, prefix, out);
            }
        }
        "identifier" => {
            if let Some(sym) = node_text(node, source)
                && is_rust_local_prefix(prefix)
                && sym != "self"
            {
                out.push(ExplicitLocalImport {
                    kind: LanguageKind::Rust,
                    module_spec: prefix.to_owned(),
                    symbol: sym.to_owned(),
                });
            }
        }
        _ => {}
    }
}

fn is_rust_local_prefix(spec: &str) -> bool {
    spec == "crate"
        || spec == "super"
        || spec == "self"
        || spec.starts_with("crate::")
        || spec.starts_with("super::")
        || spec.starts_with("self::")
}

fn symbol_kind(lang: LanguageKind, node: Node<'_>) -> Option<&'static str> {
    use LanguageKind as L;
    match (lang, node.kind()) {
        (L::TypeScript | L::Tsx, "function_declaration" | "generator_function_declaration")
        | (L::Go, "function_declaration") => Some("function"),
        (L::TypeScript | L::Tsx, "variable_declarator")
            if node
                .child_by_field_name("value")
                .is_some_and(|v| matches!(v.kind(), "arrow_function" | "function_expression")) =>
        {
            Some("function")
        }
        (L::TypeScript | L::Tsx, "class_declaration" | "abstract_class_declaration")
        | (L::Python, "class_definition")
        | (L::Java, "class_declaration") => Some("class"),
        (L::TypeScript | L::Tsx, "method_definition") | (L::Go | L::Java, "method_declaration") => {
            Some("method")
        }
        (L::TypeScript | L::Tsx | L::Java, "interface_declaration") => Some("interface"),
        (L::TypeScript | L::Tsx | L::Java, "enum_declaration") | (L::Rust, "enum_item") => {
            Some("enum")
        }
        (L::TypeScript | L::Tsx, "type_alias_declaration") | (L::Rust, "type_item") => Some("type"),
        (L::Rust, "struct_item") => Some("struct"),
        (L::Rust, "trait_item") => Some("trait"),
        (L::Rust, "function_item") => Some(
            if node
                .parent()
                .is_some_and(|p| p.kind() == "declaration_list")
            {
                "method"
            } else {
                "function"
            },
        ),
        (L::Python, "function_definition") => {
            let mut cur = node.parent();
            while let Some(p) = cur {
                if p.kind() == "class_definition" {
                    return Some("method");
                } else if p.kind() == "function_definition" {
                    break;
                }
                cur = p.parent();
            }
            Some("function")
        }
        (L::Go, "type_spec") => Some(match node.child_by_field_name("type").map(|n| n.kind()) {
            Some("struct_type") => "struct",
            Some("interface_type") => "interface",
            _ => "type",
        }),
        (L::Java, "record_declaration") => Some("record"),
        _ => None,
    }
}

fn collect_import(
    lang: LanguageKind,
    node: Node<'_>,
    source: &str,
    imports: &mut BTreeSet<String>,
) {
    use LanguageKind as L;
    let field = |name| {
        node.child_by_field_name(name)
            .and_then(|n| n.utf8_text(source.as_bytes()).ok())
    };
    let mut push = |val: &str| {
        if !val.is_empty() {
            imports.insert(val.to_owned());
        }
    };
    match (lang, node.kind()) {
        (L::TypeScript | L::Tsx, "import_statement" | "export_statement") => {
            if let Some(raw) = field("source") {
                push(raw.trim().trim_matches(['"', '\'', '`']));
            }
        }
        (L::Python, "import_from_statement") => {
            if let Some(m) = field("module_name") {
                push(m.trim());
            }
        }
        (L::Python, "import_statement") => {
            let mut walk = node.walk();
            for child in node.named_children(&mut walk) {
                let target = match child.kind() {
                    "aliased_import" => child.child_by_field_name("name"),
                    "dotted_name" => Some(child),
                    _ => None,
                };
                if let Some(name) = target.and_then(|n| n.utf8_text(source.as_bytes()).ok()) {
                    push(name.trim());
                }
            }
        }
        (L::Rust, "use_declaration") => {
            if let Some(arg) = field("argument") {
                push(arg.trim());
            }
        }
        (L::Go, "import_spec") => {
            if let Some(path) = field("path") {
                push(path.trim().trim_matches(['"', '`']));
            }
        }
        (L::Java, "import_declaration") => {
            if let Ok(raw) = node.utf8_text(source.as_bytes()) {
                let rest = raw.trim().strip_prefix("import").unwrap_or(raw).trim();
                push(
                    rest.strip_prefix("static")
                        .unwrap_or(rest)
                        .trim()
                        .trim_end_matches(';')
                        .trim(),
                );
            }
        }
        _ => {}
    }
}

fn collect_callers(
    repo_root: &Path,
    head_sha: &str,
    ranked_symbols: &[(&str, BTreeSet<&str>)],
    limits: CallerLimits,
) -> Result<Vec<CallerEdge>, StageError> {
    if limits.callers == Some(0)
        || limits.callers_per_symbol == Some(0)
        || limits.matches_per_file == Some(0)
    {
        return Ok(Vec::new());
    }
    let prefix = format!("{head_sha}:");
    let (mut callers, mut seen, mut grep_calls) = (Vec::new(), BTreeSet::new(), 0_usize);
    for (symbol, sym_origins) in ranked_symbols {
        if grep_calls >= MAX_GREP_INVOCATIONS
            || limits.callers.is_some_and(|lim| callers.len() >= lim)
        {
            break;
        }
        grep_calls = grep_calls.saturating_add(1);
        let raw = git_grep_bounded(
            repo_root,
            head_sha,
            symbol,
            limits.matches_per_file,
            GREP_EXCLUDED_PATHSPECS,
            MAX_GREP_BYTES_PER_SYMBOL,
        )
        .map_err(|e| gather_err(e.to_string()))?;
        let mut sym_count = 0_usize;
        for line in raw.lines() {
            if limits
                .callers_per_symbol
                .is_some_and(|lim| sym_count >= lim)
            {
                break;
            }
            let Some((caller_path, rest)) =
                line.strip_prefix(&prefix).and_then(|s| s.split_once(':'))
            else {
                continue;
            };
            let Some((line_str, snippet_raw)) = (!sym_origins.contains(caller_path))
                .then(|| rest.split_once(':'))
                .flatten()
            else {
                continue;
            };
            let Ok(caller_line) = line_str.parse::<u32>() else {
                continue;
            };
            let Some(&defined_in) = sym_origins.first() else {
                continue;
            };
            if !seen.insert(((*symbol).to_owned(), caller_path.to_owned(), caller_line)) {
                continue;
            }
            let trimmed = snippet_raw.trim();
            let mut snippet: String = trimmed.chars().take(MAX_SNIPPET_CHARS).collect();
            if trimmed.chars().count() > MAX_SNIPPET_CHARS {
                snippet.push_str("...");
            }
            callers.push(CallerEdge {
                symbol: (*symbol).to_owned(),
                defined_in: defined_in.to_owned(),
                caller_path: caller_path.to_owned(),
                caller_line,
                snippet,
            });
            sym_count += 1;
            if limits.callers.is_some_and(|lim| callers.len() >= lim) {
                return Ok(callers);
            }
        }
    }
    Ok(callers)
}

struct DefinitionCandidate {
    rank: (bool, bool, usize),
    path: String,
    line: u32,
    fallback_line: String,
}

fn collect_callees(
    repo: RepoRef<'_>,
    ranked_callees: &[(&str, BTreeSet<&str>)],
    files: &[FileSymbolSummary],
) -> Result<Vec<CalleeDef>, StageError> {
    if ranked_callees.is_empty() {
        return Ok(Vec::new());
    }
    let imports_by_file: BTreeMap<&str, &[String]> = files
        .iter()
        .map(|f| (f.path.as_str(), f.imports.as_slice()))
        .collect();
    let prefix = format!("{}:", repo.head_sha);
    let mut callees = Vec::new();
    let mut blob_cache: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut grep_calls = 0_usize;

    for (symbol, sym_origins) in ranked_callees {
        if grep_calls >= MAX_CALLEE_GREP_INVOCATIONS || callees.len() >= MAX_CALLEE_DEFS {
            break;
        }
        grep_calls = grep_calls.saturating_add(1);
        let raw = git_grep_bounded(
            repo.root,
            repo.head_sha,
            symbol,
            Some(MAX_CALLEE_MATCHES_PER_FILE),
            GREP_EXCLUDED_PATHSPECS,
            MAX_GREP_BYTES_PER_SYMBOL,
        )
        .map_err(|e| gather_err(e.to_string()))?;

        let mut best: Option<DefinitionCandidate> = None;
        for line in raw.lines() {
            let Some((def_path, rest)) = line.strip_prefix(&prefix).and_then(|s| s.split_once(':'))
            else {
                continue;
            };
            if sym_origins.contains(def_path) {
                continue;
            }
            let Some((line_str, content_raw)) = rest.split_once(':') else {
                continue;
            };
            let Ok(def_line) = line_str.parse::<u32>() else {
                continue;
            };
            if !is_definition_line(content_raw, symbol) {
                continue;
            }
            let rank = score_definition_candidate(def_path, sym_origins, &imports_by_file);
            let replace = match &best {
                None => true,
                Some(prev) => {
                    rank > prev.rank
                        || (rank == prev.rank
                            && (def_path < prev.path.as_str()
                                || (def_path == prev.path.as_str() && def_line < prev.line)))
                }
            };
            if replace {
                best = Some(DefinitionCandidate {
                    rank,
                    path: def_path.to_owned(),
                    line: def_line,
                    fallback_line: content_raw.to_owned(),
                });
            }
        }

        if let Some(winner) = best {
            let signature = load_cached_blob(repo, &winner.path, &mut blob_cache).map_or_else(
                || normalize_callee_snippet(&winner.fallback_line),
                |content| extract_callee_signature(content, winner.line),
            );
            callees.push(CalleeDef {
                symbol: (*symbol).to_owned(),
                path: winner.path,
                line: winner.line,
                signature,
            });
        }
    }
    Ok(callees)
}

fn load_cached_blob<'a>(
    repo: RepoRef<'_>,
    path: &str,
    cache: &'a mut BTreeMap<String, Option<String>>,
) -> Option<&'a str> {
    if !cache.contains_key(path) {
        if cache.len() >= MAX_IMPORT_BLOB_CACHE_ENTRIES {
            cache.clear();
        }
        // Expected: missing, binary, non-UTF-8, or oversized blobs resolve to None.
        let loaded = git_show_bounded(repo.root, repo.head_sha, path, MAX_SOURCE_BYTES).ok();
        cache.insert(path.to_owned(), loaded);
    }
    cache.get(path).and_then(Option::as_deref)
}

fn score_definition_candidate(
    def_path: &str,
    sym_origins: &BTreeSet<&str>,
    imports_by_file: &BTreeMap<&str, &[String]>,
) -> (bool, bool, usize) {
    let non_test = !is_test_path(def_path);
    let matches_import = sym_origins.iter().any(|origin| {
        imports_by_file.get(origin).is_some_and(|imps| {
            imps.iter()
                .any(|imp| path_matches_import(def_path, origin, imp))
        })
    });
    let shared_dir_depth = sym_origins
        .iter()
        .map(|origin| shared_directory_depth(def_path, origin))
        .max()
        .unwrap_or(0);
    (non_test, matches_import, shared_dir_depth)
}

fn shared_directory_depth(path_a: &str, path_b: &str) -> usize {
    let dir_a = path_a.rsplit_once('/').map_or("", |(d, _)| d);
    let dir_b = path_b.rsplit_once('/').map_or("", |(d, _)| d);
    if dir_a.is_empty() || dir_b.is_empty() {
        return usize::from(dir_a.is_empty() && dir_b.is_empty());
    }
    dir_a
        .split('/')
        .zip(dir_b.split('/'))
        .take_while(|(a, b)| a == b)
        .count()
}

fn strip_known_source_ext(path: &str) -> &str {
    for ext in [
        ".tsx", ".mts", ".cts", ".jsx", ".mjs", ".cjs", ".java", ".ts", ".js", ".py", ".rs", ".go",
        ".rb",
    ] {
        if let Some(stem) = path.strip_suffix(ext) {
            return stem;
        }
    }
    path
}

fn path_matches_import(def_path: &str, origin_path: &str, import_str: &str) -> bool {
    let def_stem = strip_known_source_ext(def_path);
    if import_str.starts_with("./") || import_str.starts_with("../") {
        if let Some(resolved) = normalize_relative_path(origin_path, import_str) {
            let imp_stem = strip_known_source_ext(&resolved);
            return def_stem == imp_stem
                || def_stem
                    .strip_suffix("/index")
                    .is_some_and(|dir| dir == imp_stem);
        }
        return false;
    }
    if import_str.contains("::") {
        let cleaned = import_str
            .trim_start_matches("crate::")
            .trim_start_matches("super::")
            .trim_start_matches("self::");
        let mod_part = cleaned.split("::{").next().unwrap_or(cleaned);
        let segs: Vec<&str> = mod_part.split("::").filter(|s| !s.is_empty()).collect();
        if segs.is_empty() {
            return false;
        }
        let full = segs.join("/");
        if def_stem.ends_with(&full) {
            return true;
        }
        if segs.len() > 1 {
            let parent = segs
                .get(..segs.len().saturating_sub(1))
                .map(|s| s.join("/"))
                .unwrap_or_default();
            return !parent.is_empty() && def_stem.ends_with(&parent);
        }
        return false;
    }
    if import_str.starts_with('.') {
        if let Some(resolved) = resolve_python_relative_stem(origin_path, import_str) {
            return def_stem == resolved
                || def_stem
                    .strip_suffix("/__init__")
                    .is_some_and(|dir| dir == resolved);
        }
        return false;
    }
    if import_str.contains('/') {
        let def_dir = def_path.rsplit_once('/').map_or("", |(d, _)| d);
        return !def_dir.is_empty() && import_str.ends_with(def_dir);
    }
    let as_path = import_str.replace('.', "/");
    def_stem == as_path
        || def_stem.ends_with(&format!("/{as_path}"))
        || def_stem
            .strip_suffix("/__init__")
            .is_some_and(|dir| dir == as_path || dir.ends_with(&format!("/{as_path}")))
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn starts_with_symbol_token<'a>(s: &'a str, symbol: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(symbol)?;
    if rest.as_bytes().first().copied().is_some_and(is_ident_byte) {
        return None;
    }
    Some(rest)
}

fn is_decl_modifier_prefix(prefix: &str) -> bool {
    let mut rest = prefix.trim();
    while !rest.is_empty() {
        if let Some(after_pub) = rest.strip_prefix("pub(") {
            let Some((_, after_close)) = after_pub.split_once(')') else {
                return false;
            };
            rest = after_close.trim_start();
            continue;
        }
        if let Some(after_extern) = rest.strip_prefix("extern \"") {
            let Some((_, after_quote)) = after_extern.split_once('"') else {
                return false;
            };
            rest = after_quote.trim_start();
            continue;
        }
        let (tok, tail) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        if !DECL_MODIFIERS.split(' ').any(|m| m == tok) {
            return false;
        }
        rest = tail.trim_start();
    }
    true
}

fn is_definition_line(line: &str, symbol: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.starts_with('#')
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || trimmed.starts_with("import ")
        || trimmed.starts_with("from ")
        || trimmed.starts_with("use ")
        || trimmed.starts_with("export {")
        || trimmed.starts_with("export type {")
    {
        return false;
    }
    match_keyword_definition(trimmed, symbol)
        || match_const_definition(trimmed, symbol)
        || match_go_receiver_definition(trimmed, symbol)
        || match_method_declaration_line(trimmed, symbol)
}

fn match_keyword_definition(trimmed: &str, symbol: &str) -> bool {
    const KEYWORDS: &[&str] = &[
        "fn",
        "struct",
        "enum",
        "trait",
        "type",
        "def",
        "class",
        "function",
        "interface",
        "record",
        "module",
        "func",
    ];
    for kw in KEYWORDS {
        let mut offset = 0_usize;
        while let Some(rel) = trimmed.get(offset..).and_then(|s| s.find(kw)) {
            let pos = offset.saturating_add(rel);
            let after_pos = pos.saturating_add(kw.len());
            offset = after_pos;
            let prev_ok = pos == 0
                || trimmed
                    .as_bytes()
                    .get(pos.saturating_sub(1))
                    .is_some_and(u8::is_ascii_whitespace);
            if !prev_ok {
                continue;
            }
            let Some(prefix) = trimmed.get(..pos) else {
                continue;
            };
            if !is_decl_modifier_prefix(prefix) {
                continue;
            }
            let Some(after_kw) = trimmed.get(after_pos..) else {
                continue;
            };
            let had_star = *kw == "function" && after_kw.trim_start().starts_with('*');
            let after_star = if had_star {
                after_kw.trim_start().strip_prefix('*').unwrap_or(after_kw)
            } else {
                after_kw
            };
            if !had_star && !after_star.starts_with(char::is_whitespace) {
                continue;
            }
            let candidate = after_star.trim_start();
            let candidate = if *kw == "def" {
                candidate.strip_prefix("self.").unwrap_or(candidate)
            } else {
                candidate
            };
            if starts_with_symbol_token(candidate, symbol).is_some() {
                return true;
            }
        }
    }
    false
}

fn match_const_definition(trimmed: &str, symbol: &str) -> bool {
    for kw in ["const ", "let ", "var "] {
        let Some((prefix, after_kw)) = trimmed.split_once(kw) else {
            continue;
        };
        if !is_decl_modifier_prefix(prefix) {
            continue;
        }
        let Some(after_sym) = starts_with_symbol_token(after_kw.trim_start(), symbol) else {
            continue;
        };
        let tail = after_sym.trim_start();
        if tail.starts_with('=') && !tail.starts_with("==") {
            return true;
        }
        if tail.starts_with(':')
            && (tail.contains(" = ")
                || tail.contains("=(")
                || prefix.split_whitespace().any(|w| w == "declare"))
        {
            return true;
        }
    }
    false
}

fn match_go_receiver_definition(trimmed: &str, symbol: &str) -> bool {
    let Some(after_func) = trimmed
        .strip_prefix("func ")
        .or_else(|| trimmed.strip_prefix("func("))
    else {
        return false;
    };
    let rest = if trimmed.starts_with("func(") {
        after_func
    } else {
        let Some(inner) = after_func.trim_start().strip_prefix('(') else {
            return false;
        };
        inner
    };
    let Some((_, after_recv)) = rest.split_once(')') else {
        return false;
    };
    starts_with_symbol_token(after_recv.trim_start(), symbol)
        .is_some_and(|tail| tail.starts_with('(') || tail.starts_with('['))
}

fn match_method_declaration_line(trimmed: &str, symbol: &str) -> bool {
    let mut offset = 0_usize;
    while let Some(rel) = trimmed.get(offset..).and_then(|s| s.find(symbol)) {
        let pos = offset.saturating_add(rel);
        offset = pos.saturating_add(symbol.len());
        let prev_ok = pos == 0
            || trimmed
                .as_bytes()
                .get(pos.saturating_sub(1))
                .is_some_and(|b| !is_ident_byte(*b));
        if !prev_ok {
            continue;
        }
        let Some(after_sym) = trimmed.get(offset..) else {
            continue;
        };
        if after_sym
            .as_bytes()
            .first()
            .copied()
            .is_some_and(is_ident_byte)
        {
            continue;
        }
        let after_generics = skip_leading_generics(after_sym.trim_start());
        if !after_generics.starts_with('(') {
            continue;
        }
        let Some(prefix) = trimmed.get(..pos).map(str::trim) else {
            continue;
        };
        if prefix.contains([
            '.', '=', '(', ',', ';', '!', '?', ':', '+', '-', '*', '/', '&', '|',
        ]) {
            continue;
        }
        if prefix.split_whitespace().any(|w| {
            matches!(
                w,
                "return"
                    | "await"
                    | "new"
                    | "throw"
                    | "yield"
                    | "if"
                    | "else"
                    | "while"
                    | "for"
                    | "switch"
                    | "catch"
                    | "case"
                    | "assert"
            )
        }) {
            continue;
        }
        let open_multiline_params =
            !after_generics.contains(')') && (trimmed.ends_with(',') || trimmed.ends_with('('));
        let looks_like_decl_tail = after_generics.contains("):")
            || after_generics.contains(") :")
            || after_generics.contains(") throws ")
            || trimmed.ends_with('{')
            || open_multiline_params;
        if is_decl_modifier_prefix(prefix) {
            if looks_like_decl_tail {
                return true;
            }
            continue;
        }
        // Java-style method with return type before the method name.
        if looks_like_decl_tail || trimmed.ends_with(';') {
            return true;
        }
    }
    false
}

fn skip_leading_generics(s: &str) -> &str {
    if !s.starts_with('<') {
        return s;
    }
    let mut depth = 0_usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '<' => depth = depth.saturating_add(1),
            '>' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return s.get(idx.saturating_add(1)..).unwrap_or("").trim_start();
                }
            }
            _ => {}
        }
    }
    s
}

fn indent_width(line: &str) -> usize {
    line.chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum()
}

fn normalize_callee_snippet(raw: &str) -> String {
    let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = compact.chars().take(MAX_CALLEE_SNIPPET_CHARS).collect();
    if compact.chars().count() > MAX_CALLEE_SNIPPET_CHARS {
        out.push_str("...");
    }
    out
}

fn extract_callee_signature(content: &str, line: u32) -> String {
    let start_idx = usize::try_from(line.saturating_sub(1)).unwrap_or(0);
    let mut lines_iter = content.lines().skip(start_idx);
    let Some(first_raw) = lines_iter.next() else {
        return String::new();
    };
    let first_indent = indent_width(first_raw);
    let mut parts = vec![first_raw.trim().to_owned()];

    for next_raw in lines_iter.take(MAX_CALLEE_SNIPPET_LINES.saturating_sub(1)) {
        let trimmed = next_raw.trim();
        if trimmed.is_empty() {
            break;
        }
        let next_indent = indent_width(next_raw);
        let continuation = trimmed.starts_with(')')
            || trimmed.starts_with('}')
            || trimmed.starts_with(']')
            || trimmed.starts_with('{')
            || trimmed.starts_with("where ");
        if next_indent <= first_indent && !continuation {
            break;
        }
        parts.push(trimmed.to_owned());
        if next_indent <= first_indent && trimmed.starts_with('}') {
            break;
        }
    }

    let mut joined = String::new();
    for part in parts {
        let compact = part.split_whitespace().collect::<Vec<_>>().join(" ");
        if compact.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            let needs_space = joined.ends_with(['(', ',', '{', '[', ':', ';', '='])
                || joined.ends_with("->")
                || joined.ends_with("=>")
                || compact.starts_with([')', '}', ']', '{']);
            joined.push_str(if needs_space { " " } else { "; " });
        }
        joined.push_str(&compact);
    }
    let mut out: String = joined.chars().take(MAX_CALLEE_SNIPPET_CHARS).collect();
    if joined.chars().count() > MAX_CALLEE_SNIPPET_CHARS {
        out.push_str("...");
    }
    out
}

fn collect_unresolved_imports(
    repo: RepoRef<'_>,
    file_imports: &[(String, Vec<ExplicitLocalImport>)],
) -> Vec<UnresolvedImport> {
    let mut unresolved = Vec::new();
    let mut seen = BTreeSet::new();
    let mut blob_cache: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut checks = 0_usize;

    for (source_path, imports) in file_imports {
        for imp in imports {
            if unresolved.len() >= MAX_UNRESOLVED_IMPORTS || checks >= MAX_UNRESOLVED_IMPORT_CHECKS
            {
                return unresolved;
            }
            checks = checks.saturating_add(1);
            let Some((target_path, target_content)) =
                resolve_local_import_target(repo, source_path, imp, &mut blob_cache)
            else {
                continue;
            };
            if has_dynamic_or_wildcard_exports(imp.kind, &target_content)
                || contains_word_token(&target_content, &imp.symbol)
            {
                continue;
            }
            let key = (source_path.clone(), imp.symbol.clone(), target_path.clone());
            if seen.insert(key) {
                unresolved.push(UnresolvedImport {
                    source_path: source_path.clone(),
                    symbol: imp.symbol.clone(),
                    target_path,
                });
            }
        }
    }
    unresolved
}

fn resolve_local_import_target(
    repo: RepoRef<'_>,
    source_path: &str,
    imp: &ExplicitLocalImport,
    cache: &mut BTreeMap<String, Option<String>>,
) -> Option<(String, String)> {
    let candidates = match imp.kind {
        LanguageKind::Python => python_import_candidates(source_path, &imp.module_spec),
        LanguageKind::TypeScript | LanguageKind::Tsx => {
            ts_import_candidates(source_path, &imp.module_spec)
        }
        LanguageKind::Rust => {
            let (cands, submod_paths) =
                rust_import_candidates(source_path, &imp.module_spec, &imp.symbol);
            if submod_paths
                .iter()
                .any(|sub| load_cached_blob(repo, sub, cache).is_some())
            {
                return None;
            }
            cands
        }
        LanguageKind::Go | LanguageKind::Java => Vec::new(),
    };
    let mut resolved: Option<(String, String)> = None;
    for path in candidates {
        if let Some(content) = load_cached_blob(repo, &path, cache) {
            if resolved.is_some() {
                return None;
            }
            resolved = Some((path, content.to_owned()));
        }
    }
    resolved
}

fn python_import_candidates(source_path: &str, module_spec: &str) -> Vec<String> {
    if module_spec.starts_with('.') {
        return resolve_python_relative_stem(source_path, module_spec)
            .map(|stem| vec![format!("{stem}.py")])
            .unwrap_or_default();
    }
    let rel = module_spec.replace('.', "/");
    if rel.is_empty() {
        return Vec::new();
    }
    vec![format!("{rel}.py"), format!("src/{rel}.py")]
}

fn resolve_python_relative_stem(source_path: &str, module_spec: &str) -> Option<String> {
    let dots = module_spec.bytes().take_while(|&b| b == b'.').count();
    let tail = module_spec.get(dots..)?.trim();
    if dots == 0 || tail.is_empty() {
        return None;
    }
    let dir = source_path.rsplit_once('/').map_or("", |(d, _)| d);
    let mut segs: Vec<&str> = if dir.is_empty() {
        Vec::new()
    } else {
        dir.split('/').collect()
    };
    let pops = dots.saturating_sub(1);
    if pops > segs.len() {
        return None;
    }
    segs.truncate(segs.len().saturating_sub(pops));
    for part in tail.split('.') {
        if part.is_empty() {
            return None;
        }
        segs.push(part);
    }
    Some(segs.join("/"))
}

fn normalize_relative_path(source_path: &str, rel_spec: &str) -> Option<String> {
    let dir = source_path.rsplit_once('/').map_or("", |(d, _)| d);
    let mut segs: Vec<&str> = if dir.is_empty() {
        Vec::new()
    } else {
        dir.split('/').collect()
    };
    for part in rel_spec.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                segs.pop()?;
            }
            normal => segs.push(normal),
        }
    }
    if segs.is_empty() {
        return None;
    }
    Some(segs.join("/"))
}

fn ts_import_candidates(source_path: &str, module_spec: &str) -> Vec<String> {
    let Some(resolved) = normalize_relative_path(source_path, module_spec) else {
        return Vec::new();
    };
    for ext in [".ts", ".tsx", ".mts", ".cts"] {
        if resolved.ends_with(ext) {
            return vec![resolved];
        }
    }
    for ext in [".js", ".jsx", ".mjs", ".cjs"] {
        if let Some(stem) = resolved.strip_suffix(ext) {
            let mut out = vec![
                format!("{stem}.ts"),
                format!("{stem}.tsx"),
                format!("{stem}.mts"),
                format!("{stem}.cts"),
            ];
            out.push(resolved);
            return out;
        }
    }
    vec![
        format!("{resolved}.ts"),
        format!("{resolved}.tsx"),
        format!("{resolved}.mts"),
        format!("{resolved}.cts"),
        format!("{resolved}.js"),
        format!("{resolved}.jsx"),
        format!("{resolved}.mjs"),
        format!("{resolved}.cjs"),
    ]
}

fn rust_import_candidates(
    source_path: &str,
    module_spec: &str,
    symbol: &str,
) -> (Vec<String>, Vec<String>) {
    let Some(crate_src) = find_rust_crate_src_root(source_path) else {
        return (Vec::new(), Vec::new());
    };
    if let Some(rest) = module_spec.strip_prefix("crate::") {
        let rel = rest.replace("::", "/");
        return (
            vec![format!("{crate_src}{rel}.rs")],
            vec![
                format!("{crate_src}{rel}/{symbol}.rs"),
                format!("{crate_src}{rel}/{symbol}/mod.rs"),
            ],
        );
    }
    if module_spec == "crate" {
        return (
            vec![format!("{crate_src}lib.rs"), format!("{crate_src}main.rs")],
            vec![
                format!("{crate_src}{symbol}.rs"),
                format!("{crate_src}{symbol}/mod.rs"),
            ],
        );
    }
    if let Some(rest) = module_spec.strip_prefix("super::") {
        let Some(base_dir) = rust_super_dir(source_path) else {
            return (Vec::new(), Vec::new());
        };
        let rel = rest.replace("::", "/");
        let prefix = if base_dir.is_empty() {
            String::new()
        } else {
            format!("{base_dir}/")
        };
        return (
            vec![format!("{prefix}{rel}.rs")],
            vec![
                format!("{prefix}{rel}/{symbol}.rs"),
                format!("{prefix}{rel}/{symbol}/mod.rs"),
            ],
        );
    }
    (Vec::new(), Vec::new())
}

fn find_rust_crate_src_root(source_path: &str) -> Option<String> {
    if source_path.starts_with("src/") {
        return Some("src/".to_owned());
    }
    source_path
        .find("/src/")
        .and_then(|idx| source_path.get(..idx.saturating_add(5)))
        .map(str::to_owned)
}

fn rust_super_dir(source_path: &str) -> Option<String> {
    let (dir, file) = source_path.rsplit_once('/')?;
    if matches!(file, "mod.rs" | "lib.rs" | "main.rs") {
        let parent = dir.rsplit_once('/').map_or("", |(p, _)| p);
        if parent.is_empty() {
            return None;
        }
        return Some(parent.to_owned());
    }
    Some(dir.to_owned())
}

fn has_dynamic_or_wildcard_exports(kind: LanguageKind, content: &str) -> bool {
    match kind {
        LanguageKind::Python => {
            content.contains("import *")
                || content.contains("def __getattr__")
                || content.contains("globals()")
                || content.contains("setattr(sys.modules")
        }
        LanguageKind::TypeScript | LanguageKind::Tsx => {
            content.contains("export *")
                || content.contains("export*")
                || content.contains("module.exports")
                || content.contains("Object.assign(exports")
        }
        LanguageKind::Rust => content.contains("::*") || content.contains("include!("),
        LanguageKind::Go | LanguageKind::Java => true,
    }
}

fn contains_word_token(content: &str, symbol: &str) -> bool {
    if symbol.is_empty() {
        return true;
    }
    let bytes = content.as_bytes();
    let mut offset = 0_usize;
    while let Some(rel) = content.get(offset..).and_then(|s| s.find(symbol)) {
        let start = offset.saturating_add(rel);
        let end = start.saturating_add(symbol.len());
        offset = end;
        let prev_ok = start == 0
            || bytes
                .get(start.saturating_sub(1))
                .is_none_or(|b| !is_ident_byte(*b));
        let next_ok = bytes.get(end).is_none_or(|b| !is_ident_byte(*b));
        if prev_ok && next_ok {
            return true;
        }
    }
    false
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

fn gather_err(msg: impl Into<String>) -> StageError {
    StageError::execution("gather", msg)
}

fn format_omitted_files_notice(remaining: usize) -> String {
    let word = if remaining == 1 { "file" } else { "files" };
    format!("\n... ({remaining} more changed {word} omitted)\n")
}

fn format_omitted_items_notice(remaining: usize, singular: &str, plural: &str) -> String {
    let word = if remaining == 1 { singular } else { plural };
    format!("... ({remaining} more {word} omitted)\n")
}

fn write_bounded_section<T, F, N>(
    out: &mut String,
    limit: Option<usize>,
    spec: &BoundedSection<'_, T, F, N>,
) where
    F: Fn(&mut String, &T),
    N: Fn(usize) -> String,
{
    if limit.is_some_and(|lim| out.len().saturating_add(spec.heading.len()) > lim) {
        return;
    }
    out.push_str(spec.heading);
    let mut entry = String::new();
    let mut checkpoints = Vec::new();
    for (idx, item) in spec.items.iter().enumerate() {
        entry.clear();
        (spec.write_item)(&mut entry, item);
        if let Some(lim) = limit
            && out.len().saturating_add(entry.len()) > lim
        {
            let mut remaining = spec.items.len().saturating_sub(idx);
            loop {
                let notice = (spec.format_omitted)(remaining);
                if out.len().saturating_add(notice.len()) <= lim {
                    out.push_str(&notice);
                    break;
                }
                let Some(prev_len) = checkpoints.pop() else {
                    break;
                };
                out.truncate(prev_len);
                remaining = remaining.saturating_add(1);
            }
            break;
        }
        checkpoints.push(out.len());
        out.push_str(&entry);
    }
}

fn write_caller_row(out: &mut String, edge: &CallerEdge) {
    let _ = writeln!(
        out,
        "| {} | {} | {} | {} | `{}` |",
        sanitize_md(&edge.symbol),
        sanitize_md(&edge.defined_in),
        sanitize_md(&edge.caller_path),
        edge.caller_line,
        sanitize_md(&edge.snippet),
    );
}

fn write_callee_row(out: &mut String, callee: &CalleeDef) {
    let _ = writeln!(
        out,
        "| {} | {} | {} | `{}` |",
        sanitize_md(&callee.symbol),
        sanitize_md(&callee.path),
        callee.line,
        sanitize_md(&callee.signature),
    );
}

fn write_file_symbol_entry(out: &mut String, file: &FileSymbolSummary) {
    let _ = writeln!(
        out,
        "\n- **{}** (`{}`)",
        sanitize_md(&file.path),
        file.language
    );
    if !file.definitions.is_empty() {
        let defs = file
            .definitions
            .iter()
            .map(|d| format!("`{} {}` (L{})", d.kind, sanitize_md(&d.name), d.line))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "  - Definitions: {defs}");
    }
    if !file.imports.is_empty() {
        let imps = file
            .imports
            .iter()
            .map(|i| format!("`{}`", sanitize_md(i)))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "  - Imports: {imps}");
    }
}

fn truncate_markdown_to_budget(mut out: String, max_bytes: usize) -> String {
    if out.len() <= max_bytes {
        return out;
    }
    let Some(budget) = max_bytes.checked_sub(TRUNCATION_NOTICE.len()) else {
        out.truncate(out.floor_char_boundary(max_bytes));
        return out;
    };
    let safe_end = out.floor_char_boundary(budget);
    let cut = if out.as_bytes().get(safe_end) == Some(&b'\n') {
        safe_end
    } else {
        out.get(..safe_end)
            .and_then(|p| p.rfind('\n'))
            .unwrap_or(safe_end)
    };
    out.truncate(cut);
    out.push_str(TRUNCATION_NOTICE);
    out
}

fn sanitize_md(s: &str) -> String {
    s.replace('|', "\\|").replace(['\r', '\n'], " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_caller_symbols_prioritizes_non_test_files_and_higher_churn() {
        let files = vec![
            FileSymbolSummary {
                path: "tests/huge_test.rs".to_owned(),
                language: "rust".to_owned(),
                definitions: vec![SymbolDef {
                    name: "aaa_test_helper".to_owned(),
                    kind: "function".to_owned(),
                    line: 1,
                }],
                imports: Vec::new(),
            },
            FileSymbolSummary {
                path: "src/low_churn.rs".to_owned(),
                language: "rust".to_owned(),
                definitions: vec![SymbolDef {
                    name: "alpha_prod".to_owned(),
                    kind: "function".to_owned(),
                    line: 1,
                }],
                imports: Vec::new(),
            },
            FileSymbolSummary {
                path: "src/hot_path.rs".to_owned(),
                language: "rust".to_owned(),
                definitions: vec![SymbolDef {
                    name: "zeta_prod".to_owned(),
                    kind: "function".to_owned(),
                    line: 1,
                }],
                imports: Vec::new(),
            },
        ];
        let churn = BTreeMap::from([
            ("tests/huge_test.rs".to_owned(), 500),
            ("src/low_churn.rs".to_owned(), 10),
            ("src/hot_path.rs".to_owned(), 120),
        ]);
        let ranked = rank_caller_symbols(&files, &churn);
        let names: Vec<&str> = ranked.iter().map(|(sym, _)| *sym).collect();
        assert_eq!(names, vec!["zeta_prod", "alpha_prod", "aaa_test_helper"]);
    }

    #[test]
    fn is_definition_line_matches_polyglot_decls_and_rejects_calls() {
        assert!(is_definition_line(
            "pub async fn verify_sig(a: &[u8]) {",
            "verify_sig"
        ));
        assert!(is_definition_line(
            "pub(crate) struct InvoiceRecord {",
            "InvoiceRecord"
        ));
        assert!(is_definition_line(
            "export const formatCurrency = (n: number) => n;",
            "formatCurrency"
        ));
        assert!(is_definition_line(
            "async def fetch_records(self, limit: int):",
            "fetch_records"
        ));
        assert!(is_definition_line(
            "func (h *Handler) ServeHTTP(w ResponseWriter) {",
            "ServeHTTP"
        ));
        assert!(is_definition_line(
            "public int computeInvoice(List<Integer> items) {",
            "computeInvoice"
        ));
        assert!(is_definition_line(
            "def self.build_client(url)",
            "build_client"
        ));
        assert!(is_definition_line(
            "  recordEntry(total: number): void {",
            "recordEntry"
        ));

        assert!(!is_definition_line(
            "return computeInvoice(items);",
            "computeInvoice"
        ));
        assert!(!is_definition_line(
            "ledger.recordEntry(tax);",
            "recordEntry"
        ));
        assert!(!is_definition_line(
            "from app.models import InvoiceRecord",
            "InvoiceRecord"
        ));
        assert!(!is_definition_line(
            "// fn verify_sig(a: &[u8])",
            "verify_sig"
        ));
        assert!(!is_definition_line(
            "if (verify_sig(payload)) {",
            "verify_sig"
        ));
        assert!(!is_definition_line("functionName(payload);", "Name"));
        assert!(!is_definition_line("  computeTax(order),", "computeTax"));
        assert!(is_definition_line(
            "  async fetchUser(userId: string,",
            "fetchUser"
        ));
    }
}
