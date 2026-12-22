//! 1-hop caller/callee ranking, bounded `git grep` resolution, and strict declaration matching.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use triage_git::git::{git_grep_bounded, git_show_bounded};
use triage_proto::hooks::StageError;

use crate::extract::CalleeTier;
use crate::{
    CalleeDef, CallerEdge, CallerLimits, FileSymbolSummary, MAX_SOURCE_BYTES, RepoRef, gather_err,
};

const BUILTIN_TYPES: &str = "any arc array arraylist bigint bool boolean box btreemap byte \
    bytearray bytes char class comparable console date dict document double error exception false \
    float float32 float64 frozenset hashmap hashset illegalargumentexception int16 int32 int64 \
    int8 integer ioexception isize json linkedlist list long map math never none null \
    nullpointerexception number object option optional partial promise rc readonly record regexp \
    required result rune runtimeexception self set str stream string stringbuilder super symbol \
    this throwable true tuple uint uint16 uint32 uint64 uint8 uint8array uintptr undefined union \
    unknown usize vec void weakmap weakset window";
const DECL_MODIFIERS: &str = "abstract async const data declare default export extern final get \
    inline internal native open override private protected pub public readonly sealed set static \
    strictfp suspend synchronized unsafe virtual";
const METHOD_MODIFIERS: &str =
    "abstract async declare get override private protected public readonly set static";
const GENERIC_CALLER_SYMBOLS: &str = "__eq__ __hash__ __init__ __repr__ __str__ apply as_str \
    build call check clear clone close collect constructor count create debug default delete \
    destroy dispose empty eprintln equals err error exec execute expect filter first fmt format \
    from get handle hashcode info index init into into_iter is_empty isempty items iter kind last \
    len length load main map new none ok open parse pop println process push read render reset \
    run save send set setup size some start stop teardown test to_owned to_string tostring unwrap \
    update usecallback useeffect usememo useref usestate valid value valueof values warn write";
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
const MAX_CALLEE_BLOB_CACHE_ENTRIES: usize = 32;
const MAX_CALLEE_DEFS: usize = 32;
const MAX_CALLEE_GREP_INVOCATIONS: usize = 48;
const MAX_CALLEE_MATCHES_PER_FILE: usize = 16;
const MAX_CALLEE_SNIPPET_CHARS: usize = 240;
const MAX_CALLEE_SNIPPET_LINES: usize = 4;
const MAX_GREP_BYTES_PER_SYMBOL: usize = 256 * 1024;
const MAX_GREP_INVOCATIONS: usize = 48;
const MAX_SNIPPET_CHARS: usize = 120;
const MIN_CALLER_SYMBOL_LEN: usize = 4;

struct DefinitionCandidate {
    rank: (bool, bool, usize),
    path: String,
    line: u32,
    fallback_line: String,
}

pub(crate) fn is_test_path(path: &str) -> bool {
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

pub(crate) fn is_eligible_callee_symbol(name: &str) -> bool {
    name.chars().count() >= MIN_CALLER_SYMBOL_LEN
        && !is_generic_caller_symbol(name)
        && !is_builtin_type(name)
}

pub(crate) fn rank_caller_symbols<'a>(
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

pub(crate) fn rank_callee_symbols<'a>(
    file_refs: &'a [(String, BTreeMap<String, CalleeTier>)],
    churn: &BTreeMap<String, u64>,
) -> Vec<(&'a str, BTreeSet<&'a str>)> {
    let mut by_symbol: BTreeMap<&'a str, Vec<(&'a str, CalleeTier)>> = BTreeMap::new();
    for (path, symbols) in file_refs {
        for (symbol, &tier) in symbols {
            by_symbol
                .entry(symbol.as_str())
                .or_default()
                .push((path.as_str(), tier));
        }
    }
    let mut ranked: Vec<(&'a str, BTreeSet<&'a str>, bool, CalleeTier, u64)> = by_symbol
        .into_iter()
        .map(|(symbol, entries)| {
            let has_non_test = entries.iter().any(|(p, _)| !is_test_path(p));
            let best_tier = entries
                .iter()
                .filter(|(p, _)| !has_non_test || !is_test_path(p))
                .map(|(_, tier)| *tier)
                .min()
                .unwrap_or(CalleeTier::MethodCall);
            let max_churn = entries
                .iter()
                .filter(|(p, _)| !has_non_test || !is_test_path(p))
                .map(|(p, _)| churn.get(*p).copied().unwrap_or(0))
                .max()
                .unwrap_or(0);
            let sym_origins: BTreeSet<&'a str> = entries.into_iter().map(|(p, _)| p).collect();
            (symbol, sym_origins, has_non_test, best_tier, max_churn)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| b.4.cmp(&a.4))
            .then_with(|| a.0.cmp(b.0))
    });
    ranked
        .into_iter()
        .map(|(symbol, sym_origins, _, _, _)| (symbol, sym_origins))
        .collect()
}

pub(crate) fn collect_callers(
    repo: RepoRef<'_>,
    ranked_symbols: &[(&str, BTreeSet<&str>)],
    limits: CallerLimits,
) -> Result<Vec<CallerEdge>, StageError> {
    if limits.callers == Some(0)
        || limits.callers_per_symbol == Some(0)
        || limits.matches_per_file == Some(0)
    {
        return Ok(Vec::new());
    }
    let prefix = format!("{}:", repo.head_sha);
    let (mut callers, mut seen, mut grep_calls) = (Vec::new(), BTreeSet::new(), 0_usize);
    for (symbol, sym_origins) in ranked_symbols {
        if grep_calls >= MAX_GREP_INVOCATIONS
            || limits.callers.is_some_and(|lim| callers.len() >= lim)
        {
            break;
        }
        grep_calls = grep_calls.saturating_add(1);
        let raw = git_grep_bounded(
            repo.root,
            repo.head_sha,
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
            let snippet = truncate_chars(snippet_raw.trim(), MAX_SNIPPET_CHARS);
            callers.push(CallerEdge {
                symbol: (*symbol).to_owned(),
                defined_in: defined_in.to_owned(),
                caller_path: caller_path.to_owned(),
                caller_line,
                snippet,
            });
            sym_count = sym_count.saturating_add(1);
            if limits.callers.is_some_and(|lim| callers.len() >= lim) {
                return Ok(callers);
            }
        }
    }
    Ok(callers)
}

pub(crate) fn collect_callees(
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
            if !is_definition_line(def_path, content_raw, symbol) {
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
            let signature = read_callee_source(repo, &winner.path, &mut blob_cache).map_or_else(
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

fn truncate_chars(s: &str, max: usize) -> String {
    let mut out: String = s.chars().take(max).collect();
    if s.chars().count() > max {
        out.push_str("...");
    }
    out
}

fn word_list_contains(list: &str, name: &str) -> bool {
    list.split(' ').any(|w| w.eq_ignore_ascii_case(name))
}

fn is_generic_caller_symbol(name: &str) -> bool {
    word_list_contains(GENERIC_CALLER_SYMBOLS, name)
}

fn is_builtin_type(name: &str) -> bool {
    word_list_contains(BUILTIN_TYPES, name)
}

fn read_callee_source<'a>(
    repo: RepoRef<'_>,
    path: &str,
    cache: &'a mut BTreeMap<String, Option<String>>,
) -> Option<&'a str> {
    if !cache.contains_key(path) {
        if cache.len() >= MAX_CALLEE_BLOB_CACHE_ENTRIES {
            cache.clear();
        }
        // Expected: missing, binary, non-UTF-8, or oversized blobs fall back to the single grep line.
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

const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn starts_with_symbol_token<'a>(s: &'a str, symbol: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(symbol)?;
    if rest.as_bytes().first().copied().is_some_and(is_ident_byte) {
        return None;
    }
    Some(rest)
}

fn is_modifier_prefix(prefix: &str, allowed: &str) -> bool {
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
        if !allowed.split(' ').any(|m| m == tok) {
            return false;
        }
        rest = tail.trim_start();
    }
    true
}

fn is_decl_modifier_prefix(prefix: &str) -> bool {
    is_modifier_prefix(prefix, DECL_MODIFIERS)
}

fn is_method_modifier_prefix(prefix: &str) -> bool {
    is_modifier_prefix(prefix, METHOD_MODIFIERS)
}

fn path_ext(path: &str) -> Option<&str> {
    Path::new(path).extension().and_then(|e| e.to_str())
}

fn after_balanced(s: &str, open: char, close: char) -> Option<&str> {
    if !s.starts_with(open) {
        return None;
    }
    let mut depth = 0_usize;
    for (idx, ch) in s.char_indices() {
        if ch == open {
            depth = depth.saturating_add(1);
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return s.get(idx.saturating_add(1)..);
            }
        }
    }
    None
}

pub(crate) fn is_definition_line(path: &str, line: &str, symbol: &str) -> bool {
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
        || match_method_declaration_line(path, trimmed, symbol)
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
        let has_export_or_declare = prefix
            .split_whitespace()
            .any(|w| matches!(w, "export" | "declare" | "pub"));
        if kw != "const " && !has_export_or_declare {
            continue;
        }
        let Some(after_sym) = starts_with_symbol_token(after_kw.trim_start(), symbol) else {
            continue;
        };
        let tail = after_sym.trim_start();
        if tail.starts_with('=') && !tail.starts_with("==") {
            if kw == "const " && !has_export_or_declare {
                let rhs = tail.trim_start_matches('=').trim_start();
                if !(rhs.contains("=>") || rhs.starts_with("function") || rhs.starts_with("async "))
                {
                    continue;
                }
            }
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

fn match_method_declaration_line(path: &str, trimmed: &str, symbol: &str) -> bool {
    if matches!(
        symbol,
        "if" | "for" | "while" | "switch" | "catch" | "return" | "throw" | "void" | "await" | "new"
    ) {
        return false;
    }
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
        let after_generics = after_balanced(after_sym.trim_start(), '<', '>')
            .map_or_else(|| after_sym.trim_start(), str::trim_start);
        if !after_generics.starts_with('(') {
            continue;
        }
        let Some(prefix) = trimmed.get(..pos).map(str::trim) else {
            continue;
        };
        if prefix.contains([
            '.', '=', '(', ',', ';', '!', '?', ':', '+', '-', '*', '/', '&', '|', '{', '}', '"',
            '\'', '`',
        ]) {
            continue;
        }
        let after_paren = after_balanced(after_generics, '(', ')').map(str::trim);
        let open_multiline_params =
            !after_generics.contains(')') && (trimmed.ends_with(',') || trimmed.ends_with('('));
        let closed_decl_tail = after_paren.is_some_and(|tail| {
            tail == "{"
                || (tail.starts_with(':') && (tail.ends_with('{') || tail.ends_with(';')))
                || (tail.starts_with("throws ") && (tail.ends_with('{') || tail.ends_with(';')))
        });

        if prefix.is_empty() {
            let bare_ts_multiline = !after_generics.contains(['{', ')'])
                && after_generics.contains(": ")
                && trimmed.ends_with(',');
            if matches!(path_ext(path), Some("ts" | "tsx" | "mts" | "cts"))
                && (closed_decl_tail || bare_ts_multiline)
            {
                return true;
            }
            continue;
        }

        if is_method_modifier_prefix(prefix) {
            if closed_decl_tail || open_multiline_params {
                return true;
            }
            continue;
        }

        // Restrict `<type> <name>(` method declarations strictly to Java/C# files.
        if matches!(path_ext(path), Some("java" | "cs"))
            && !prefix.split_whitespace().any(|w| {
                matches!(
                    w,
                    "return" | "throw" | "new" | "await" | "yield" | "assert" | "else" | "case"
                )
            })
            && (closed_decl_tail || open_multiline_params || after_paren == Some(";"))
        {
            return true;
        }
    }
    false
}

fn indent_width(line: &str) -> usize {
    line.chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .map(|c| if c == '\t' { 4 } else { 1 })
        .sum()
}

fn normalize_callee_snippet(raw: &str) -> String {
    let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&compact, MAX_CALLEE_SNIPPET_CHARS)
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
    truncate_chars(&joined, MAX_CALLEE_SNIPPET_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SymbolDef;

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
                    signature: None,
                }],
                imports: Vec::new(),
                siblings: Vec::new(),
            },
            FileSymbolSummary {
                path: "src/low_churn.rs".to_owned(),
                language: "rust".to_owned(),
                definitions: vec![SymbolDef {
                    name: "alpha_prod".to_owned(),
                    kind: "function".to_owned(),
                    line: 1,
                    signature: None,
                }],
                imports: Vec::new(),
                siblings: Vec::new(),
            },
            FileSymbolSummary {
                path: "src/hot_path.rs".to_owned(),
                language: "rust".to_owned(),
                definitions: vec![SymbolDef {
                    name: "zeta_prod".to_owned(),
                    kind: "function".to_owned(),
                    line: 1,
                    signature: None,
                }],
                imports: Vec::new(),
                siblings: Vec::new(),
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
    fn rank_callee_symbols_prioritizes_imports_and_types_over_method_calls() {
        let mut refs = BTreeMap::new();
        for idx in 0..50_usize {
            refs.insert(format!("aaaMethod{idx:02}"), CalleeTier::MethodCall);
        }
        refs.insert("MiddleType".to_owned(), CalleeTier::TypeOrFreeCall);
        refs.insert("zebraCharge".to_owned(), CalleeTier::Imported);

        let file_refs = vec![("src/checkout.ts".to_owned(), refs)];
        let churn = BTreeMap::from([("src/checkout.ts".to_owned(), 25)]);
        let ranked = rank_callee_symbols(&file_refs, &churn);
        let names: Vec<&str> = ranked.iter().map(|(sym, _)| *sym).collect();
        assert_eq!(names.first().copied(), Some("zebraCharge"));
        assert_eq!(names.get(1).copied(), Some("MiddleType"));
        assert_eq!(names.get(2).copied(), Some("aaaMethod00"));
    }

    #[test]
    fn is_definition_line_matches_polyglot_decls() {
        for (path, line, sym) in [
            (
                "src/auth.rs",
                "pub async fn verify_sig(a: &[u8]) {",
                "verify_sig",
            ),
            (
                "src/invoice.rs",
                "pub(crate) struct InvoiceRecord {",
                "InvoiceRecord",
            ),
            (
                "src/format.ts",
                "export const formatCurrency = (n: number) => n;",
                "formatCurrency",
            ),
            (
                "app/repo.py",
                "async def fetch_records(self, limit: int):",
                "fetch_records",
            ),
            (
                "server/handler.go",
                "func (h *Handler) ServeHTTP(w ResponseWriter) {",
                "ServeHTTP",
            ),
            (
                "src/BillingService.java",
                "public int computeInvoice(List<Integer> items) {",
                "computeInvoice",
            ),
            (
                "lib/client.rb",
                "def self.build_client(url)",
                "build_client",
            ),
            (
                "src/ledger.ts",
                "  public recordEntry(total: number): void {",
                "recordEntry",
            ),
            (
                "src/users.ts",
                "  async fetchUser(userId: string,",
                "fetchUser",
            ),
            (
                "src/mailer.ts",
                "  deliverMail(to: string): void {",
                "deliverMail",
            ),
            (
                "src/mailer.tsx",
                "  async deliverMail(to: string) {",
                "deliverMail",
            ),
        ] {
            assert!(
                is_definition_line(path, line, sym),
                "expected declaration match for ({path}, {line:?}, {sym})"
            );
        }
    }

    #[test]
    fn is_definition_line_rejects_call_sites() {
        for (path, line, sym) in [
            ("src/App.tsx", "useEffect(() => {", "useEffect"),
            ("src/orders.ts", "  dispatchOrder(", "dispatchOrder"),
            (
                "app/routes.py",
                "raise HTTPException(status_code=400)",
                "HTTPException",
            ),
            ("app/routes.py", "elif isinstance(x, dict):", "isinstance"),
            (
                "vite.config.ts",
                "export default defineConfig({",
                "defineConfig",
            ),
            ("src/analytics.ts", "void trackEvent('a');", "trackEvent"),
            ("src/decoder.rs", "match decode_frame(x) {", "decode_frame"),
            (
                "src/BillingService.java",
                "return computeInvoice(items);",
                "computeInvoice",
            ),
            ("src/ledger.ts", "ledger.recordEntry(tax);", "recordEntry"),
            (
                "app/routes.py",
                "from app.models import InvoiceRecord",
                "InvoiceRecord",
            ),
            ("src/auth.rs", "// fn verify_sig(a: &[u8])", "verify_sig"),
            ("src/auth.ts", "if (verify_sig(payload)) {", "verify_sig"),
            ("src/auth.ts", "functionName(payload);", "Name"),
            ("src/orders.ts", "  computeTax(order),", "computeTax"),
            ("src/orders.ts", "let zebraCharge = 123;", "zebraCharge"),
            ("src/orders.ts", "const total = computeTax();", "total"),
        ] {
            assert!(
                !is_definition_line(path, line, sym),
                "expected call site rejection for ({path}, {line:?}, {sym})"
            );
        }
    }

    #[test]
    fn generic_filter_skips_builtin_and_react_hook_noise() {
        for noise in [
            "Some",
            "None",
            "Ok",
            "Err",
            "first",
            "last",
            "kind",
            "push",
            "pop",
            "iter",
            "into_iter",
            "map",
            "filter",
            "collect",
            "unwrap",
            "expect",
            "clone",
            "len",
            "is_empty",
            "to_owned",
            "to_string",
            "as_str",
            "from",
            "into",
            "default",
            "fmt",
            "format",
            "println",
            "eprintln",
            "debug",
            "info",
            "warn",
            "error",
            "useState",
            "useEffect",
            "useMemo",
            "useCallback",
            "useRef",
        ] {
            assert!(
                !is_eligible_callee_symbol(noise),
                "expected noise symbol '{noise}' to be filtered out"
            );
        }
        assert!(is_eligible_callee_symbol("zebraCharge"));
        assert!(is_eligible_callee_symbol("InvoiceRecord"));
    }
}
