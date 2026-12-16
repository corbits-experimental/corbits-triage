//! Optional native-Rust `tree-sitter` L2 Gather plugin extracting symbol
//! definitions, imports, and 1-hop callers for pull-request reviews.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tree_sitter::{Language, Node, Parser};
use triage_git::CodePrDomain;
use triage_git::git::{
    git_diff_name_only, git_diff_numstat_churn, git_grep_bounded, git_resolve_diff_base,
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

/// Canonical plugin identifier owning [`CodeGraphArtifact`] (`"triage.code_graph"`).
pub const PLUGIN_ID: &str = "triage.code_graph";
/// Semantic version reported by [`CodeGraphGatherer`].
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-code-graph:gather:v6";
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
const MAX_DIFF_NAMES_BYTES: usize = 1024 * 1024;
const MAX_GREP_BYTES_PER_SYMBOL: usize = 256 * 1024;
const MAX_GREP_INVOCATIONS: usize = 48;
const MAX_PARSED_SOURCE_FILES: usize = 64;
const MAX_SNIPPET_CHARS: usize = 120;
const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;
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

/// Lean code-graph artifact (`triage.code_graph/git.code_graph`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeGraphArtifact {
    pub languages_loaded: Vec<String>,
    pub files: Vec<FileSymbolSummary>,
    pub callers: Vec<CallerEdge>,
}

impl CodeGraphArtifact {
    /// Renders this code graph as unlimited markdown.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        self.render_markdown_bounded(None)
    }

    /// Renders this code graph as markdown, optionally truncating to at most `max_bytes`
    /// UTF-8 bytes at a newline boundary (`None` = unlimited).
    #[must_use]
    pub fn render_markdown_bounded(&self, max_bytes: Option<usize>) -> String {
        if self.files.is_empty() && self.callers.is_empty() {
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
        let callers_section = self.render_callers_section(max_bytes);
        if !self.files.is_empty() {
            if callers_section.is_empty() {
                self.write_changed_symbols_unreserved(out, max_bytes);
            } else {
                let symbols_limit = max_bytes.map(|lim| {
                    let reserved = callers_section.len().min(lim / 2);
                    lim.saturating_sub(reserved)
                });
                self.write_changed_symbols_reserved(out, symbols_limit);
            }
        }
        if !callers_section.is_empty() && max_bytes.is_none_or(|lim| out.len() <= lim) {
            out.push_str(&callers_section);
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
        let heading = "\n### Changed Symbols\n";
        if symbols_limit.is_some_and(|lim| out.len().saturating_add(heading.len()) > lim) {
            return;
        }
        out.push_str(heading);
        let mut entry = String::new();
        let mut checkpoints = Vec::new();
        for (idx, file) in self.files.iter().enumerate() {
            entry.clear();
            write_file_symbol_entry(&mut entry, file);
            if let Some(lim) = symbols_limit
                && out.len().saturating_add(entry.len()) > lim
            {
                let mut remaining = self.files.len().saturating_sub(idx);
                loop {
                    let notice = format_omitted_files_notice(remaining);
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

    fn render_callers_section(&self, max_bytes: Option<usize>) -> String {
        if self.callers.is_empty() {
            return String::new();
        }
        let mut buf = String::from(
            "\n### 1-Hop Callers\n\n| Symbol | Defined In | Caller | Line | Snippet |\n| --- | --- | --- | --- | --- |",
        );
        for edge in &self.callers {
            if max_bytes.is_some_and(|lim| buf.len() > lim) {
                break;
            }
            let _ = write!(
                buf,
                "\n| {} | {} | {} | {} | `{}` |",
                sanitize_md(&edge.symbol),
                sanitize_md(&edge.defined_in),
                sanitize_md(&edge.caller_path),
                edge.caller_line,
                sanitize_md(&edge.snippet),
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
        if artifact.files.is_empty() && artifact.callers.is_empty() {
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

fn rank_caller_symbols<'a>(
    files: &'a [FileSymbolSummary],
    churn: &BTreeMap<String, u64>,
) -> Vec<(&'a str, BTreeSet<&'a str>)> {
    let mut origins: BTreeMap<&'a str, BTreeSet<&'a str>> = BTreeMap::new();
    for file in files {
        for def in &file.definitions {
            if def.name.chars().count() >= MIN_CALLER_SYMBOL_LEN
                && !GENERIC_CALLER_SYMBOLS
                    .split(' ')
                    .any(|g| g.eq_ignore_ascii_case(&def.name))
            {
                origins.entry(&def.name).or_default().insert(&file.path);
            }
        }
    }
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

fn build_code_graph(
    repo_root: &Path,
    diff_base: &str,
    head_sha: &str,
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
    let (mut parsers, mut loaded, mut files) = (BTreeMap::new(), BTreeSet::new(), Vec::new());
    for (path, kind) in targets {
        ensure_parser(kind, &mut parsers, &mut loaded)?;
        let Some(parser) = parsers.get_mut(&kind) else {
            continue;
        };
        // Expected: skip deleted, binary, non-UTF-8, or oversized generated files.
        let Ok(source) = git_show_bounded(repo_root, head_sha, path, MAX_SOURCE_BYTES) else {
            continue;
        };
        let (definitions, imports) = extract_file_symbols(parser, kind, &source);
        files.push(FileSymbolSummary {
            path: path.to_owned(),
            language: kind.label().to_owned(),
            definitions,
            imports,
        });
    }
    let ranked_symbols = rank_caller_symbols(&files, &churn);
    let callers = collect_callers(repo_root, head_sha, &ranked_symbols, limits)?;
    Ok(CodeGraphArtifact {
        languages_loaded: loaded.into_iter().collect(),
        files,
        callers,
    })
}

fn extract_file_symbols(
    parser: &mut Parser,
    kind: LanguageKind,
    source: &str,
) -> (Vec<SymbolDef>, Vec<String>) {
    let Some(tree) = parser.parse(source, None) else {
        return (Vec::new(), Vec::new());
    };
    let (mut defs, mut imports, mut cursor) = (Vec::new(), BTreeSet::new(), tree.walk());
    loop {
        let node = cursor.node();
        if let Some(sym_kind) = symbol_kind(kind, node)
            && let Some(name_node) = node.child_by_field_name("name")
            && let Some(name) = name_node.utf8_text(source.as_bytes()).ok().map(str::trim)
            && !name.is_empty()
        {
            defs.push(SymbolDef {
                name: name.to_owned(),
                kind: sym_kind.to_owned(),
                line: u32::try_from(name_node.start_position().row)
                    .unwrap_or(u32::MAX)
                    .saturating_add(1),
            });
        }
        collect_import(kind, node, source, &mut imports);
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
                return (defs, imports.into_iter().collect());
            }
        }
    }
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
}
