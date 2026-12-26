//! Tree-sitter AST extraction for changed source files, hunk ranges, and tiered callee references.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use tree_sitter::{Language, Node, Parser};
use triage_git::diff::{DiffHunk, DiffLineKind, parse_unified_diff};
use triage_git::git::git_diff_bounded_paths;
use triage_proto::hooks::StageError;

use crate::callees::is_eligible_callee_symbol;
use crate::{RepoRef, SymbolDef, gather_err};

const HUNK_LINE_PADDING: u32 = 5;
const MAX_DEF_SIGNATURE_CHARS: usize = 96;
const MAX_DIFF_BYTES: usize = 4 * 1024 * 1024;
const MAX_USE_WALK_NODES: usize = 1024;
const SIGNATURE_KEYWORDS: &str = "abstract async const data declare def default export extern \
    final fn func function function* get inline internal native open override private protected \
    pub public readonly record sealed set static strictfp suspend synchronized unsafe virtual *";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LanguageKind {
    TypeScript,
    Tsx,
    Python,
    Rust,
    Go,
    Java,
}

impl LanguageKind {
    pub(crate) fn from_path(path: &str) -> Option<Self> {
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

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::TypeScript | Self::Tsx => "typescript",
            Self::Python => "python",
            Self::Rust => "rust",
            Self::Go => "go",
            Self::Java => "java",
        }
    }
}

/// Priority tier for 1-hop callee grep budget ordering (smaller value = higher priority).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CalleeTier {
    /// Explicitly named in the changed file's imports (guaranteed cross-file).
    Imported = 0,
    /// `PascalCase` type/class/struct reference or non-generic free function call.
    TypeOrFreeCall = 1,
    /// Remaining non-generic method/member calls.
    MethodCall = 2,
}

pub(crate) struct ParsedFile {
    pub(crate) definitions: Vec<SymbolDef>,
    pub(crate) imports: Vec<String>,
    pub(crate) referenced_symbols: BTreeMap<String, CalleeTier>,
    /// Names of the functions and methods whose own lines the diff changes.
    pub(crate) changed_functions: BTreeSet<String>,
}

/// Where the diff touches one file, in lines of the new version.
#[derive(Default)]
pub(crate) struct ChangedLines {
    /// Each hunk, with its context lines.
    pub(crate) hunks: Vec<(u32, u32)>,
    /// Each added line, and each place where lines were deleted.
    pub(crate) edits: Vec<(u32, u32)>,
}

#[derive(Clone, Copy)]
struct RefQuery<'a> {
    kind: LanguageKind,
    source: &'a str,
    hunk_ranges: &'a [(u32, u32)],
}

pub(crate) const fn compiled_language_mask() -> u8 {
    (cfg!(feature = "lang-ts") as u8)
        | ((cfg!(feature = "lang-py") as u8) << 1)
        | ((cfg!(feature = "lang-rust") as u8) << 2)
        | ((cfg!(feature = "lang-go") as u8) << 3)
        | ((cfg!(feature = "lang-java") as u8) << 4)
}

pub(crate) fn ensure_parser(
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

pub(crate) fn collect_changed_lines(
    repo: RepoRef<'_>,
    diff_base: &str,
    target_paths: &[&str],
) -> Option<BTreeMap<String, ChangedLines>> {
    if target_paths.is_empty() {
        return Some(BTreeMap::new());
    }
    // Prefix every path with `:(literal)` so bracketed route segments like `[id]` are never globbed.
    let literal_specs: Vec<String> = target_paths
        .iter()
        .map(|p| format!(":(literal){p}"))
        .collect();
    let spec_refs: Vec<&str> = literal_specs.iter().map(String::as_str).collect();
    // Expected: fall back to full-file scanning if diff exceeds MAX_DIFF_BYTES or fails.
    let raw = git_diff_bounded_paths(
        repo.root,
        diff_base,
        repo.head_sha,
        &spec_refs,
        MAX_DIFF_BYTES,
    )
    .ok()?;
    let parsed = parse_unified_diff(&raw);
    let mut map = BTreeMap::new();
    for file in parsed.files {
        let Some(path) = file.new_path else {
            continue;
        };
        let mut ranges = Vec::new();
        let mut edits = Vec::new();
        for hunk in &file.hunks {
            if let Some(range) = hunk.new_line_range() {
                ranges.push(range);
            } else if hunk.new_start > 0 {
                ranges.push((hunk.new_start, hunk.new_start));
            }
            collect_hunk_edits(hunk, &mut edits);
        }
        if !ranges.is_empty() {
            let hunks = merge_line_ranges(ranges);
            map.insert(path, ChangedLines { hunks, edits });
        }
    }
    Some(map)
}

/// Adds each added line of `hunk`, and each place where it deletes lines.
///
/// A deletion is the empty range between the two lines around it, so that it overlaps only a
/// node that holds both of them.
fn collect_hunk_edits(hunk: &DiffHunk, edits: &mut Vec<(u32, u32)>) {
    // A hunk that adds no line starts at the line before the deletion.
    let mut next = hunk
        .new_start
        .saturating_add(u32::from(hunk.new_count == 0));
    for line in &hunk.lines {
        match line.new_line {
            Some(number) => {
                if line.kind == DiffLineKind::Added {
                    edits.push((number, number));
                }
                next = number.saturating_add(1);
            }
            None => edits.push((next, next.saturating_sub(1))),
        }
    }
}

pub(crate) fn analyze_file_source(
    parser: &mut Parser,
    kind: LanguageKind,
    source: &str,
    changed: &ChangedLines,
) -> ParsedFile {
    let hunk_ranges = changed.hunks.as_slice();
    let Some(tree) = parser.parse(source, None) else {
        return ParsedFile {
            definitions: Vec::new(),
            imports: Vec::new(),
            referenced_symbols: BTreeMap::new(),
            changed_functions: BTreeSet::new(),
        };
    };
    let mut definitions = Vec::new();
    let mut changed_functions = BTreeSet::new();
    let mut imports = BTreeSet::new();
    let mut imported_symbols = BTreeSet::new();
    let mut cursor = tree.walk();
    loop {
        let node = cursor.node();
        if let Some(sym_kind) = symbol_kind(kind, node)
            && let Some(name_node) = node.child_by_field_name("name")
            && let Some(name) = node_text(name_node, source)
        {
            let signature = extract_def_signature(node, name_node, sym_kind, source);
            if matches!(sym_kind, "function" | "method")
                && ranges_overlap(
                    &changed.edits,
                    line_number(node.start_position().row),
                    line_number(node.end_position().row),
                )
            {
                changed_functions.insert(name.to_owned());
            }
            definitions.push(SymbolDef {
                name: name.to_owned(),
                kind: sym_kind.to_owned(),
                line: line_number(name_node.start_position().row),
                signature,
            });
        }
        collect_import(kind, node, source, &mut imports);
        collect_imported_symbols(kind, node, source, &mut imported_symbols);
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
                let mut referenced_symbols = BTreeMap::new();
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
                    for (sym, tier) in &mut referenced_symbols {
                        if imported_symbols.contains(sym.as_str()) {
                            *tier = CalleeTier::Imported;
                        }
                    }
                    referenced_symbols.retain(|sym, _| {
                        is_eligible_callee_symbol(sym) && !local_defs.contains(sym.as_str())
                    });
                }
                return ParsedFile {
                    definitions,
                    imports: imports.into_iter().collect(),
                    referenced_symbols,
                    changed_functions,
                };
            }
        }
    }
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

fn ranges_overlap(ranges: &[(u32, u32)], start: u32, end: u32) -> bool {
    ranges.iter().any(|&(lo, hi)| start <= hi && end >= lo)
}

pub(crate) fn line_number(row: usize) -> u32 {
    u32::try_from(row).unwrap_or(u32::MAX).saturating_add(1)
}

pub(crate) fn node_text<'a>(node: Node<'_>, source: &'a str) -> Option<&'a str> {
    node.utf8_text(source.as_bytes())
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn extract_def_signature(
    node: Node<'_>,
    name_node: Node<'_>,
    sym_kind: &str,
    source: &str,
) -> Option<String> {
    if !matches!(sym_kind, "function" | "method" | "record") {
        return None;
    }
    let name = node_text(name_node, source)?;
    let (line_start, line_end) = line_bounds_for_byte(source, name_node.start_byte());
    let start_byte = node.start_byte().max(line_start);
    let mut end_byte = line_end;
    if let Some(body_start) = definition_body_start(node)
        && body_start >= name_node.end_byte()
        && body_start < end_byte
    {
        end_byte = body_start;
    }
    let raw_before = source.get(start_byte..name_node.start_byte())?;
    let raw_after = source.get(name_node.end_byte()..end_byte)?;
    let before = normalize_ws(raw_before);
    let after_norm = normalize_ws(raw_after);
    let after = trim_signature_tail(&after_norm);
    if !has_param_or_return_info(&before, after) {
        return None;
    }
    let mut sig = String::new();
    if !before.is_empty() {
        sig.push_str(&before);
        sig.push(' ');
    }
    sig.push_str(name);
    if !after.is_empty() {
        if !after.starts_with(['(', '<', '[']) {
            sig.push(' ');
        }
        sig.push_str(after);
    }
    Some(truncate_def_signature(&sig, MAX_DEF_SIGNATURE_CHARS))
}

pub(crate) fn line_bounds_for_byte(source: &str, byte_offset: usize) -> (usize, usize) {
    let start = source
        .get(..byte_offset)
        .and_then(|s| s.rfind('\n'))
        .map_or(0, |idx| idx.saturating_add(1));
    let end = source
        .get(byte_offset..)
        .and_then(|s| s.find('\n'))
        .map_or(source.len(), |rel| byte_offset.saturating_add(rel));
    (start, end)
}

fn definition_body_start(node: Node<'_>) -> Option<usize> {
    node.child_by_field_name("body")
        .or_else(|| {
            let v = node.child_by_field_name("value")?;
            v.child_by_field_name("body")
        })
        .map(|b| b.start_byte())
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn trim_signature_tail(s: &str) -> &str {
    let mut cur = s.trim_end();
    loop {
        let next = cur.trim_end_matches(['{', ';', ':']).trim_end();
        let next = next.strip_suffix("=>").map_or(next, str::trim_end);
        if next.len() == cur.len() {
            return cur;
        }
        cur = next;
    }
}

fn has_param_or_return_info(before_name: &str, after_name: &str) -> bool {
    if let Some((_, after_open)) = after_name.split_once('(') {
        let (inside, after_close) = split_balanced_parens(after_open);
        if !inside.trim().is_empty() || !after_close.trim().is_empty() {
            return true;
        }
    } else if let Some(rhs) = after_name.strip_prefix('=').map(str::trim)
        && !rhs.is_empty()
        && rhs != "async"
    {
        return true;
    }
    has_prefix_type_or_receiver(before_name)
}

fn split_balanced_parens(after_open: &str) -> (&str, &str) {
    let mut depth = 1_usize;
    for (idx, ch) in after_open.char_indices() {
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let inside = after_open.get(..idx).unwrap_or("");
                    let rest = after_open.get(idx.saturating_add(1)..).unwrap_or("");
                    return (inside, rest);
                }
            }
            _ => {}
        }
    }
    (after_open, "")
}

fn has_prefix_type_or_receiver(before_name: &str) -> bool {
    let mut rest = before_name.trim();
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
        if !SIGNATURE_KEYWORDS.split(' ').any(|kw| kw == tok) {
            return true;
        }
        rest = tail.trim_start();
    }
    false
}

fn truncate_def_signature(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_owned();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

fn is_pascal_case(name: &str) -> bool {
    name.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
        && name.bytes().any(|b| b.is_ascii_lowercase())
}

fn record_ref(out: &mut BTreeMap<String, CalleeTier>, name: &str, tier: CalleeTier) {
    if let Some(existing) = out.get_mut(name) {
        if tier < *existing {
            *existing = tier;
        }
    } else {
        out.insert(name.to_owned(), tier);
    }
}

fn member_call_tier(name: &str) -> CalleeTier {
    if is_pascal_case(name) {
        CalleeTier::TypeOrFreeCall
    } else {
        CalleeTier::MethodCall
    }
}

fn collect_referenced_symbols(
    root: Node<'_>,
    query: RefQuery<'_>,
    out: &mut BTreeMap<String, CalleeTier>,
) {
    let mut cursor = root.walk();
    loop {
        let node = cursor.node();
        let start = line_number(node.start_position().row).saturating_sub(HUNK_LINE_PADDING);
        let end = line_number(node.end_position().row).saturating_add(HUNK_LINE_PADDING);
        if ranges_overlap(query.hunk_ranges, start, end) {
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
    out: &mut BTreeMap<String, CalleeTier>,
) {
    use LanguageKind as L;
    match (kind, node.kind()) {
        (L::TypeScript | L::Tsx | L::Rust | L::Go, "call_expression") | (L::Python, "call") => {
            if let Some(func) = node.child_by_field_name("function") {
                extract_named_ref(func, source, out, true);
            }
        }
        (L::TypeScript | L::Tsx, "new_expression") => {
            if let Some(ctor) = node.child_by_field_name("constructor") {
                extract_named_ref(ctor, source, out, false);
            }
        }
        (L::TypeScript | L::Tsx, "extends_clause") => {
            let mut walk = node.walk();
            for child in node.named_children(&mut walk) {
                extract_named_ref(child, source, out, false);
            }
        }
        (L::TypeScript | L::Tsx | L::Rust | L::Go | L::Java, "type_identifier") => {
            if let Some(name) = node_text(node, source) {
                record_ref(out, name, CalleeTier::TypeOrFreeCall);
            }
        }
        (L::Python, "type") => collect_python_type_names(node, source, out),
        (L::Python, "class_definition") => {
            if let Some(supers) = node.child_by_field_name("superclasses") {
                let mut walk = supers.walk();
                for child in supers.named_children(&mut walk) {
                    extract_named_ref(child, source, out, false);
                }
            }
        }
        (L::Python, "decorator") => {
            let mut walk = node.walk();
            for child in node.named_children(&mut walk) {
                if child.kind() != "call" {
                    extract_named_ref(child, source, out, false);
                }
            }
        }
        (L::Java, "method_invocation") => {
            if let Some(name) = node
                .child_by_field_name("name")
                .and_then(|n| node_text(n, source))
            {
                let tier = if node.child_by_field_name("object").is_none() {
                    CalleeTier::TypeOrFreeCall
                } else {
                    member_call_tier(name)
                };
                record_ref(out, name, tier);
            }
        }
        _ => {}
    }
}

fn extract_named_ref(
    node: Node<'_>,
    source: &str,
    out: &mut BTreeMap<String, CalleeTier>,
    member_uses_case: bool,
) {
    if let Some((target, is_member)) = named_ref_target(node)
        && let Some(name) = node_text(target, source)
    {
        let tier = if is_member && member_uses_case {
            member_call_tier(name)
        } else {
            CalleeTier::TypeOrFreeCall
        };
        record_ref(out, name, tier);
    }
}

/// The identifier that a callee or type expression ends with, and whether it is a member access.
pub(crate) fn named_ref_target(mut node: Node<'_>) -> Option<(Node<'_>, bool)> {
    while node.kind() == "generic_function" {
        node = node.child_by_field_name("function")?;
    }
    let (field, is_member) = match node.kind() {
        "identifier" => return Some((node, false)),
        "scoped_identifier" => ("name", false),
        "member_expression" => ("property", true),
        "attribute" => ("attribute", true),
        "selector_expression" | "field_expression" => ("field", true),
        _ => return None,
    };
    Some((node.child_by_field_name(field)?, is_member))
}

fn collect_python_type_names(root: Node<'_>, source: &str, out: &mut BTreeMap<String, CalleeTier>) {
    let mut cursor = root.walk();
    loop {
        let node = cursor.node();
        let descend = match node.kind() {
            "identifier" | "attribute" => {
                extract_named_ref(node, source, out, false);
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

fn py_import_target_name<'a>(node: Node<'_>, source: &'a str) -> Option<&'a str> {
    let target = match node.kind() {
        "aliased_import" => node.child_by_field_name("name"),
        "dotted_name" | "identifier" => Some(node),
        _ => None,
    };
    let n = target?;
    node_text(n, source)
}

pub(crate) fn collect_imported_symbols(
    kind: LanguageKind,
    node: Node<'_>,
    source: &str,
    out: &mut BTreeSet<String>,
) {
    use LanguageKind as L;
    match (kind, node.kind()) {
        (L::TypeScript | L::Tsx, "import_statement") => {
            collect_ts_imported_symbols(node, source, out);
        }
        (L::Python, "import_from_statement") => {
            let mut walk = node.walk();
            for child in node.children_by_field_name("name", &mut walk) {
                if let Some(sym) = py_import_target_name(child, source)
                    && !sym.contains('.')
                    && sym != "*"
                {
                    out.insert(sym.to_owned());
                }
            }
        }
        (L::Rust, "use_declaration") => {
            if let Some(arg) = node.child_by_field_name("argument") {
                collect_rust_imported_symbols(arg, source, out);
            }
        }
        (L::Java, "import_declaration") => {
            if let Some(sym) = node_text(node, source)
                .and_then(|raw| raw.trim_end_matches(';').trim().rsplit('.').next())
                && !sym.is_empty()
                && sym != "*"
            {
                out.insert(sym.to_owned());
            }
        }
        _ => {}
    }
}

fn collect_ts_imported_symbols(import_node: Node<'_>, source: &str, out: &mut BTreeSet<String>) {
    let mut walk = import_node.walk();
    for clause in import_node
        .named_children(&mut walk)
        .filter(|n| n.kind() == "import_clause")
    {
        let mut clause_walk = clause.walk();
        for child in clause.named_children(&mut clause_walk) {
            if child.kind() == "identifier"
                && let Some(sym) = node_text(child, source)
            {
                out.insert(sym.to_owned());
            } else if child.kind() == "named_imports" {
                let mut spec_walk = child.walk();
                for spec in child.named_children(&mut spec_walk) {
                    if spec.kind() == "import_specifier"
                        && let Some(sym) = spec
                            .child_by_field_name("name")
                            .and_then(|n| node_text(n, source))
                        && sym != "default"
                    {
                        out.insert(sym.to_owned());
                    }
                }
            }
        }
    }
}

fn collect_rust_imported_symbols(root: Node<'_>, source: &str, out: &mut BTreeSet<String>) {
    let mut stack = vec![root];
    let mut visited = 0_usize;
    while let Some(node) = stack.pop() {
        if visited >= MAX_USE_WALK_NODES {
            break;
        }
        visited = visited.saturating_add(1);
        match node.kind() {
            "use_as_clause" => stack.extend(node.child_by_field_name("path")),
            "scoped_use_list" => stack.extend(node.child_by_field_name("list")),
            "use_list" => {
                let mut walk = node.walk();
                stack.extend(node.named_children(&mut walk));
            }
            "scoped_identifier" | "identifier" => {
                let target = if node.kind() == "scoped_identifier" {
                    node.child_by_field_name("name")
                } else {
                    Some(node)
                };
                if let Some(sym) = target.and_then(|n| node_text(n, source))
                    && !matches!(sym, "self" | "super" | "crate")
                {
                    out.insert(sym.to_owned());
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn symbol_kind(lang: LanguageKind, node: Node<'_>) -> Option<&'static str> {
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

pub(crate) fn collect_import(
    lang: LanguageKind,
    node: Node<'_>,
    source: &str,
    imports: &mut BTreeSet<String>,
) {
    use LanguageKind as L;
    let field = |name| {
        let n = node.child_by_field_name(name)?;
        node_text(n, source)
    };
    let mut push = |val: &str| {
        if !val.is_empty() {
            imports.insert(val.to_owned());
        }
    };
    match (lang, node.kind()) {
        (L::TypeScript | L::Tsx, "import_statement" | "export_statement") => {
            if let Some(raw) = field("source") {
                push(raw.trim_matches(['"', '\'', '`']));
            }
        }
        (L::Python, "import_from_statement") => {
            if let Some(m) = field("module_name") {
                push(m);
            }
        }
        (L::Python, "import_statement") => {
            let mut walk = node.walk();
            for child in node.named_children(&mut walk) {
                if child.kind() != "identifier"
                    && let Some(name) = py_import_target_name(child, source)
                {
                    push(name);
                }
            }
        }
        (L::Rust, "use_declaration") => {
            if let Some(arg) = field("argument") {
                push(arg);
            }
        }
        (L::Go, "import_spec") => {
            if let Some(path) = field("path") {
                push(path.trim_matches(['"', '`']));
            }
        }
        (L::Java, "import_declaration") => {
            if let Some(raw) = node_text(node, source) {
                let rest = raw.strip_prefix("import").unwrap_or(raw).trim();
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
