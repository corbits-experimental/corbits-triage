//! Full production calls of changed functions, and the definitions that their arguments name.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::path::Path;
use std::rc::Rc;

use tree_sitter::{Node, Parser, Tree};
use triage_git::diff::is_test_path;
use triage_git::git::{git_grep_bounded, git_show_bounded};
use triage_proto::hooks::StageError;

use crate::callees::{
    GREP_EXCLUDED_PATHSPECS, MAX_GREP_BYTES_PER_SYMBOL, is_eligible_callee_symbol,
    path_matches_import,
};
use crate::extract::{
    LanguageKind, collect_import, collect_imported_symbols, ensure_parser, line_bounds_for_byte,
    line_number, named_ref_target, node_text, symbol_kind,
};
use crate::{ArgumentDef, MAX_SOURCE_BYTES, ProductionCall, RepoRef, gather_err};

/// Node kinds whose direct children are the statements of one scope.
const CONTAINER_KINDS: &[&str] = &[
    "block",
    "class_body",
    "declaration_list",
    "module",
    "program",
    "source_file",
    "statement_block",
];
/// Node kinds that only wrap a declaration: the wrapper is the statement to print.
const DECLARATION_WRAPPER_KINDS: &[&str] = &[
    "const_declaration",
    "decorated_definition",
    "export_statement",
    "expression_statement",
    "field_declaration",
    "lexical_declaration",
    "local_variable_declaration",
    "var_declaration",
    "var_spec_list",
    "variable_declaration",
];
/// Anonymous functions: a `return` inside one does not return from the named function around it.
const INLINE_FUNCTION_KINDS: &[&str] = &[
    "arrow_function",
    "closure_expression",
    "func_literal",
    "function_expression",
    "generator_function",
    "lambda",
    "lambda_expression",
];
const MAX_PRINTED_KB: usize = 64;
/// Node kinds that hold the parameters of one function.
const PARAMETER_LIST_KINDS: &[&str] = &[
    "closure_parameters",
    "formal_parameters",
    "inferred_parameters",
    "lambda_parameters",
    "parameter_list",
    "parameters",
];
/// Largest call or definition that is printed. A larger one is named and left out.
const MAX_PRINTED_BYTES: usize = MAX_PRINTED_KB * 1024;
/// Expression kinds whose value can be one of their operands (`a ?? b`, `await a`, `(a)`).
const TRANSPARENT_VALUE_KINDS: &[&str] = &[
    "as_expression",
    "await",
    "await_expression",
    "binary_expression",
    "boolean_operator",
    "conditional_expression",
    "expression_list",
    "non_null_expression",
    "parenthesized_expression",
    "reference_expression",
    "satisfies_expression",
    "ternary_expression",
    "try_expression",
];

#[derive(Clone, Copy)]
struct Span {
    start_byte: usize,
    end_byte: usize,
    start_line: u32,
    end_line: u32,
}

impl Span {
    fn of(node: Node<'_>) -> Self {
        Self {
            start_byte: node.start_byte(),
            end_byte: node.end_byte(),
            start_line: line_number(node.start_position().row),
            end_line: line_number(node.end_position().row),
        }
    }

    const fn contains(self, byte: usize) -> bool {
        self.start_byte <= byte && byte < self.end_byte
    }

    const fn len(self) -> usize {
        self.end_byte.saturating_sub(self.start_byte)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeclarationKind {
    Function,
    /// A name set to a value that is not a function.
    Value,
    /// A parameter hides an outer declaration of the same name. It has no definition to print.
    Parameter,
}

/// A name that a file declares, with the scope that can see it.
struct Declaration {
    name: String,
    kind: DeclarationKind,
    statement: Span,
    scope: Span,
    top_level: bool,
}

struct SourceFile {
    kind: LanguageKind,
    text: String,
    tree: Tree,
    /// Every module that the file imports.
    imports: BTreeSet<String>,
    /// The modules that each imported name comes from.
    imported_from: BTreeMap<String, BTreeSet<String>>,
    declarations: Vec<Declaration>,
}

impl SourceFile {
    fn parse(kind: LanguageKind, text: String, parser: &mut Parser) -> Option<Self> {
        let tree = parser.parse(&text, None)?;
        let mut imports = BTreeSet::new();
        let mut imported_from: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut declarations = Vec::new();
        walk(tree.root_node(), |node, field| {
            let (mut modules, mut names) = (BTreeSet::new(), BTreeSet::new());
            collect_import(kind, node, &text, &mut modules);
            collect_imported_symbols(kind, node, &text, &mut names);
            for name in names {
                imported_from
                    .entry(name)
                    .or_default()
                    .extend(modules.iter().cloned());
            }
            imports.append(&mut modules);
            if let Some((name_node, declaration_kind)) = declared_name(kind, node)
                && let Some(name) = node_text(name_node, &text)
                && let Some((statement, scope)) = statement_of(node)
            {
                declarations.push(Declaration {
                    name: name.to_owned(),
                    kind: declaration_kind,
                    statement: Span::of(statement),
                    scope: Span::of(scope),
                    top_level: scope.parent().is_none(),
                });
            }
            if let Some(function) = node.parent() {
                let mut declare_parameter = |parameter: Node<'_>| {
                    if let Some(name) = node_text(parameter, &text) {
                        declarations.push(Declaration {
                            name: name.to_owned(),
                            kind: DeclarationKind::Parameter,
                            statement: Span::of(parameter),
                            scope: Span::of(function),
                            top_level: false,
                        });
                    }
                };
                if PARAMETER_LIST_KINDS.contains(&node.kind()) {
                    walk(node, |inner, inner_field| {
                        if is_parameter_name(inner, inner_field) {
                            declare_parameter(inner);
                        }
                    });
                } else if matches!(field, Some("parameter" | "parameters"))
                    && node.kind() == "identifier"
                {
                    // One parameter without brackets: `item => use(item)`.
                    declare_parameter(node);
                }
            }
        });
        Some(Self {
            kind,
            text,
            tree,
            imports,
            imported_from,
            declarations,
        })
    }

    /// The declaration of `name` that code at byte `at` sees: innermost scope first, then nearest.
    ///
    /// A value is not visible inside its own statement: in `let total = add(total, 1);` the
    /// argument is the `total` from before.
    fn visible_declaration(&self, name: &str, at: usize) -> Option<&Declaration> {
        self.declarations
            .iter()
            .filter(|d| d.name == name && d.scope.contains(at))
            .filter(|d| d.kind != DeclarationKind::Value || !d.statement.contains(at))
            .min_by_key(|d| {
                (
                    d.scope.len(),
                    d.statement.start_byte > at,
                    d.statement.start_byte.abs_diff(at),
                )
            })
    }

    /// Whole source lines of `span`.
    fn lines(&self, span: Span) -> String {
        let (start, _) = line_bounds_for_byte(&self.text, span.start_byte);
        let last_byte = span.end_byte.saturating_sub(1).max(span.start_byte);
        let (_, end) = line_bounds_for_byte(&self.text, last_byte);
        match self.text.get(start..end) {
            Some(lines) if lines.len() <= MAX_PRINTED_BYTES => lines.to_owned(),
            _ => format!(
                "(left out: {} bytes is over the {MAX_PRINTED_KB} KB limit for one call or definition)",
                end.saturating_sub(start)
            ),
        }
    }

    /// True when a use of `name` at byte `at` of this file can mean the function that `origins`
    /// define: the file is an origin, or imports one, or is a Go or Java file in the folder of one.
    ///
    /// A bare call does not count when the file declares the name itself. When the file imports
    /// the name, that import must be of an origin.
    fn names_function_of(
        &self,
        path: &str,
        origins: &BTreeSet<String>,
        name: &str,
        at: usize,
        is_bare: bool,
    ) -> bool {
        if origins.contains(path) {
            return true;
        }
        let names_origin = |module: &String| origins.iter().any(|o| can_name(module, path, o));
        if is_bare {
            if self.visible_declaration(name, at).is_some() {
                return false;
            }
            if let Some(modules) = self.imported_from.get(name) {
                return modules.iter().any(names_origin);
            }
        }
        // Go and Java files in one folder are one package: they need no import.
        let same_package = matches!(self.kind, LanguageKind::Go | LanguageKind::Java)
            && origins
                .iter()
                .any(|o| Path::new(o).parent() == Path::new(path).parent());
        // A bare Go call always names a function of its own package.
        let reaches_import = !(is_bare && self.kind == LanguageKind::Go);
        same_package || (reaches_import && self.imports.iter().any(names_origin))
    }

    fn first_line(&self, span: Span) -> &str {
        let (start, end) = line_bounds_for_byte(&self.text, span.start_byte);
        self.text.get(start..end).map_or("", str::trim)
    }
}

/// A local name that holds a function: `const run = changed;` or `const run = factory();`.
struct Holder<'a> {
    name: &'a str,
    statement: Span,
    scope: Node<'a>,
}

/// A changed function, and one file that names it.
#[derive(Clone, Copy)]
struct Site<'a> {
    symbol: &'a str,
    defined_in: &'a str,
    path: &'a str,
    file: &'a SourceFile,
}

#[derive(Default)]
struct Uses<'a> {
    /// Calls whose callee ends with the name.
    calls: Vec<Node<'a>>,
    /// Local names set to the named function itself.
    aliases: Vec<Holder<'a>>,
    /// Local names set to the result of a call of the name.
    results: Vec<Holder<'a>>,
    /// Named functions that return the named function as a value, with the byte and the line of
    /// the `return`.
    returned_by: Vec<(&'a str, usize, u32)>,
}

struct Collector<'a> {
    repo: RepoRef<'a>,
    parsers: &'a mut BTreeMap<LanguageKind, Parser>,
    files: BTreeMap<String, Option<Rc<SourceFile>>>,
    /// The files outside the tests that name each symbol, in path order.
    paths: BTreeMap<String, Rc<[String]>>,
    seen: BTreeSet<(String, String, usize)>,
    calls: Vec<ProductionCall>,
    argument_defs: BTreeMap<(String, u32), ArgumentDef>,
}

/// Finds the calls of each changed function outside the tests, and what their arguments name.
///
/// `changed` maps a function name to the files that define it. A call counts when its callee ends
/// with the name, or is a local name that the same scope sets to the function or to the result of
/// a function that returns it. [`SourceFile::names_function_of`] says which files can call it.
///
/// A name that [`is_eligible_callee_symbol`] refuses (short, or as common as `run`) gets no calls:
/// a search by such a name finds mostly other functions.
pub(crate) fn collect_production_calls(
    repo: RepoRef<'_>,
    changed: &BTreeMap<String, BTreeSet<String>>,
    parsers: &mut BTreeMap<LanguageKind, Parser>,
) -> Result<(Vec<ProductionCall>, Vec<ArgumentDef>), StageError> {
    let mut collector = Collector {
        repo,
        parsers,
        files: BTreeMap::new(),
        paths: BTreeMap::new(),
        seen: BTreeSet::new(),
        calls: Vec::new(),
        argument_defs: BTreeMap::new(),
    };
    for (symbol, origins) in changed {
        if is_eligible_callee_symbol(symbol) {
            collector.collect_symbol(symbol, origins)?;
        }
    }
    collector.calls.sort_by(|a, b| {
        (&a.path, a.start_line, &a.symbol).cmp(&(&b.path, b.start_line, &b.symbol))
    });
    Ok((
        collector.calls,
        collector.argument_defs.into_values().collect(),
    ))
}

impl Collector<'_> {
    fn collect_symbol(
        &mut self,
        symbol: &str,
        origins: &BTreeSet<String>,
    ) -> Result<(), StageError> {
        let defined_in = &origins
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        let mut providers = BTreeSet::new();
        for path in self.production_paths(symbol)?.iter() {
            let Some(file) = self.file(path) else {
                continue;
            };
            let site = Site {
                symbol,
                defined_in,
                path,
                file: &file,
            };
            let uses = uses_of(&file, symbol);
            let is_ours =
                |at: usize, is_bare| file.names_function_of(path, origins, symbol, at, is_bare);
            for call in uses.calls {
                if is_ours(call.start_byte(), is_bare_call(call)) {
                    self.record(site, call, None)?;
                }
            }
            for holder in uses.aliases {
                if !is_ours(holder.statement.start_byte, true) {
                    continue;
                }
                let route = holder_route(&file, &holder);
                for call in calls_through(&file, &holder) {
                    self.record(site, call, Some(route.clone()))?;
                }
            }
            for (provider, at, line) in uses.returned_by {
                if is_eligible_callee_symbol(provider) && is_ours(at, true) {
                    providers.insert((provider.to_owned(), path.clone(), line));
                }
            }
        }
        for (provider, provider_path, line) in providers {
            let provider_origin = BTreeSet::from([provider_path.clone()]);
            for path in self.production_paths(&provider)?.iter() {
                let Some(file) = self.file(path) else {
                    continue;
                };
                let site = Site {
                    symbol,
                    defined_in,
                    path,
                    file: &file,
                };
                for holder in uses_of(&file, &provider).results {
                    let set_at = holder.statement.start_byte;
                    if !file.names_function_of(path, &provider_origin, &provider, set_at, true) {
                        continue;
                    }
                    let route = format!(
                        "{}; `{provider}` returns `{symbol}` at {provider_path}:{line}",
                        holder_route(&file, &holder)
                    );
                    for call in calls_through(&file, &holder) {
                        self.record(site, call, Some(route.clone()))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Keeps one call of the site's function, and the definitions that its arguments name.
    fn record(
        &mut self,
        site: Site<'_>,
        call: Node<'_>,
        route: Option<String>,
    ) -> Result<(), StageError> {
        let Site { path, file, .. } = site;
        let span = Span::of(call);
        if in_test_module(call, &file.text) {
            return Ok(());
        }
        if !self
            .seen
            .insert((site.symbol.to_owned(), path.to_owned(), span.start_byte))
        {
            return Ok(());
        }
        self.calls.push(ProductionCall {
            symbol: site.symbol.to_owned(),
            defined_in: site.defined_in.to_owned(),
            path: path.to_owned(),
            start_line: span.start_line,
            end_line: span.end_line,
            text: file.lines(span),
            route,
        });
        let Some(arguments) = call.child_by_field_name("arguments") else {
            return Ok(());
        };
        let mut names = BTreeSet::new();
        walk(arguments, |node, field| {
            if is_value_identifier(node, field)
                && let Some(name) = node_text(node, &file.text)
            {
                names.insert(name);
            }
        });
        for name in names {
            if let Some(def) = self.argument_def(path, file, name, span.start_byte)? {
                self.argument_defs
                    .entry((def.path.clone(), def.start_line))
                    .or_insert(def);
            }
        }
        Ok(())
    }

    /// The definition of `name` as the call at byte `at` of `file` sees it: in the same file, or in
    /// the repository file that an import of `file` names.
    fn argument_def(
        &mut self,
        path: &str,
        file: &SourceFile,
        name: &str,
        at: usize,
    ) -> Result<Option<ArgumentDef>, StageError> {
        if let Some(declaration) = file.visible_declaration(name, at) {
            let has_definition = declaration.kind != DeclarationKind::Parameter;
            return Ok(has_definition.then(|| argument_def(name, path, file, declaration)));
        }
        let Some(modules) = file.imported_from.get(name) else {
            return Ok(None);
        };
        for source_path in self.production_paths(name)?.iter() {
            if modules
                .iter()
                .any(|module| can_name(module, path, source_path))
                && let Some(source) = self.file(source_path)
                && let Some(declaration) = source
                    .declarations
                    .iter()
                    .find(|d| d.top_level && d.name == name)
            {
                return Ok(Some(argument_def(name, source_path, &source, declaration)));
            }
        }
        Ok(None)
    }

    /// The files outside the tests that name `symbol`, in path order.
    fn production_paths(&mut self, symbol: &str) -> Result<Rc<[String]>, StageError> {
        if let Some(found) = self.paths.get(symbol) {
            return Ok(Rc::clone(found));
        }
        let raw = git_grep_bounded(
            self.repo.root,
            self.repo.head_sha,
            symbol,
            None,
            GREP_EXCLUDED_PATHSPECS,
            MAX_GREP_BYTES_PER_SYMBOL,
        )
        .map_err(|e| gather_err(e.to_string()))?;
        let prefix = format!("{}:", self.repo.head_sha);
        let paths: BTreeSet<&str> = raw
            .lines()
            .filter_map(|line| Some(line.strip_prefix(&prefix)?.split_once(':')?.0))
            .filter(|path| !is_test_path(path))
            .collect();
        let found: Rc<[String]> = paths.into_iter().map(str::to_owned).collect();
        self.paths.insert(symbol.to_owned(), Rc::clone(&found));
        Ok(found)
    }

    fn file(&mut self, path: &str) -> Option<Rc<SourceFile>> {
        if let Some(cached) = self.files.get(path) {
            return cached.as_ref().map(Rc::clone);
        }
        let loaded = self.load(path).map(Rc::new);
        self.files
            .insert(path.to_owned(), loaded.as_ref().map(Rc::clone));
        loaded
    }

    fn load(&mut self, path: &str) -> Option<SourceFile> {
        let kind = LanguageKind::from_path(path)?;
        if !self.parsers.contains_key(&kind) {
            // A `.tsx` caller of a changed `.ts` file needs its own grammar. A language that no
            // changed file uses stays unloaded.
            if !self.parsers.keys().any(|k| k.label() == kind.label()) {
                return None;
            }
            ensure_parser(kind, self.parsers, &mut BTreeSet::new()).ok()?;
        }
        let parser = self.parsers.get_mut(&kind)?;
        // Expected: skip deleted, binary, non-UTF-8, or oversized generated files.
        let text =
            git_show_bounded(self.repo.root, self.repo.head_sha, path, MAX_SOURCE_BYTES).ok()?;
        SourceFile::parse(kind, text, parser)
    }
}

fn argument_def(
    name: &str,
    path: &str,
    file: &SourceFile,
    declaration: &Declaration,
) -> ArgumentDef {
    ArgumentDef {
        symbol: name.to_owned(),
        path: path.to_owned(),
        start_line: declaration.statement.start_line,
        end_line: declaration.statement.end_line,
        text: file.lines(declaration.statement),
    }
}

fn holder_route(file: &SourceFile, holder: &Holder<'_>) -> String {
    format!(
        "called as `{}`, set at line {}: `{}`",
        holder.name,
        holder.statement.start_line,
        file.first_line(holder.statement)
    )
}

/// Visits `root` and every node under it, with the field name each node has in its parent.
fn walk<'t>(root: Node<'t>, mut visit: impl FnMut(Node<'t>, Option<&'static str>)) {
    let mut cursor = root.walk();
    loop {
        visit(cursor.node(), cursor.field_name());
        if cursor.goto_first_child() {
            continue;
        }
        while !cursor.goto_next_sibling() {
            if !cursor.goto_parent() {
                return;
            }
        }
    }
}

fn uses_of<'a>(file: &'a SourceFile, name: &str) -> Uses<'a> {
    let mut uses = Uses::default();
    let is_name =
        |leaf: &Node<'_>| leaf.kind() == "identifier" && node_text(*leaf, &file.text) == Some(name);
    walk(file.tree.root_node(), |node, _| {
        if callee_name(node, &file.text) == Some(name) {
            uses.calls.push(node);
        }
        if let Some((bound, Some(value))) = binding(node)
            && let Some(holder_name) = node_text(bound, &file.text)
            && let Some((statement, scope)) = statement_of(node)
        {
            let leaves = value_leaves(value);
            let holder = Holder {
                name: holder_name,
                statement: Span::of(statement),
                scope,
            };
            if leaves.iter().any(is_name) {
                uses.aliases.push(holder);
            } else if leaves
                .iter()
                .any(|leaf| callee_name(*leaf, &file.text) == Some(name))
            {
                uses.results.push(holder);
            }
        }
        if matches!(node.kind(), "return_statement" | "return_expression")
            && let Some(value) = node.named_child(0)
            && value_leaves(value).iter().any(is_name)
            && let Some(function) = enclosing_function_name(file, node)
        {
            uses.returned_by.push((
                function,
                node.start_byte(),
                line_number(node.start_position().row),
            ));
        }
    });
    uses
}

/// Calls of the holder's name by that bare name, inside the scope that declares the holder.
fn calls_through<'a>(file: &'a SourceFile, holder: &Holder<'a>) -> Vec<Node<'a>> {
    let mut calls = Vec::new();
    walk(holder.scope, |node, _| {
        if is_bare_call(node) && callee_name(node, &file.text) == Some(holder.name) {
            calls.push(node);
        }
    });
    calls
}

/// True when the import of `module` in `importer` can mean the file `target`.
fn can_name(module: &str, importer: &str, target: &str) -> bool {
    path_matches_import(target, importer, module) || package_import_names(module, target)
}

/// True when a package import ends with the name of the file `target`:
/// `@acme/isolation/target` for `packages/isolation/src/target.ts`.
fn package_import_names(module: &str, target: &str) -> bool {
    if module.starts_with('.') {
        return false;
    }
    let target = Path::new(target);
    let file_name = match target.file_stem().and_then(OsStr::to_str) {
        Some("index" | "mod" | "__init__") => target.parent().and_then(Path::file_name),
        _ => target.file_stem(),
    };
    let Some(file_name) = file_name.and_then(OsStr::to_str) else {
        return false;
    };
    let module_path = module.split('{').next().unwrap_or(module);
    if module.contains("::") {
        // A Rust path can end with the imported item: `git::git_show_bounded`.
        return module_path
            .rsplit("::")
            .filter(|segment| !segment.is_empty())
            .take(2)
            .any(|segment| segment == file_name);
    }
    module_path
        .rsplit('/')
        .next()
        .and_then(|last| Path::new(last).file_stem())
        .and_then(OsStr::to_str)
        == Some(file_name)
}

/// The name that the callee of a call node ends with: `run(..)`, `obj.run(..)`, `pkg::run(..)`.
fn callee_name<'a>(node: Node<'_>, source: &'a str) -> Option<&'a str> {
    let name = match node.kind() {
        "call_expression" | "call" => named_ref_target(node.child_by_field_name("function")?)?.0,
        "method_invocation" => node.child_by_field_name("name")?,
        _ => return None,
    };
    node_text(name, source)
}

fn is_bare_call(node: Node<'_>) -> bool {
    match node.kind() {
        "call_expression" | "call" => node
            .child_by_field_name("function")
            .is_some_and(|callee| callee.kind() == "identifier"),
        "method_invocation" => node.child_by_field_name("object").is_none(),
        _ => false,
    }
}

/// The name and value of a declaration that binds one plain name.
fn binding(node: Node<'_>) -> Option<(Node<'_>, Option<Node<'_>>)> {
    let (name_field, value_field) = match node.kind() {
        "variable_declarator" | "const_item" | "static_item" | "const_spec" | "var_spec" => {
            ("name", "value")
        }
        "assignment" | "short_var_declaration" => ("left", "right"),
        "let_declaration" => ("pattern", "value"),
        _ => return None,
    };
    let mut name = node.child_by_field_name(name_field)?;
    if name.kind() == "expression_list" && name.named_child_count() == 1 {
        name = name.named_child(0)?;
    }
    (name.kind() == "identifier").then(|| (name, node.child_by_field_name(value_field)))
}

/// The name node of a function or constant declaration, and which of the two it is.
fn declared_name(kind: LanguageKind, node: Node<'_>) -> Option<(Node<'_>, DeclarationKind)> {
    let function = |name| (name, DeclarationKind::Function);
    match symbol_kind(kind, node) {
        Some("function") => node.child_by_field_name("name").map(function),
        // Only Java calls a method of the same class by its bare name.
        Some("method") if kind == LanguageKind::Java => {
            node.child_by_field_name("name").map(function)
        }
        Some(_) => None,
        None => binding(node).map(|(name, value)| {
            let is_function = value.is_some_and(|v| INLINE_FUNCTION_KINDS.contains(&v.kind()));
            if is_function {
                function(name)
            } else {
                (name, DeclarationKind::Value)
            }
        }),
    }
}

/// True for a name that a parameter list binds: not a type, and not a default value.
fn is_parameter_name(node: Node<'_>, field: Option<&str>) -> bool {
    matches!(
        node.kind(),
        "identifier" | "shorthand_property_identifier_pattern"
    ) && field != Some("value")
        && node.parent().is_none_or(|parent| parent.kind() != "type")
}

/// True for a node inside a Rust `#[cfg(test)]` module.
fn in_test_module(node: Node<'_>, source: &str) -> bool {
    let mut current = node;
    while let Some(parent) = current.parent() {
        if parent.kind() == "mod_item" {
            let mut before = parent.prev_sibling();
            while let Some(attribute) = before.filter(|item| item.kind() == "attribute_item") {
                if node_text(attribute, source).is_some_and(|text| text.contains("cfg(test)")) {
                    return true;
                }
                before = attribute.prev_sibling();
            }
        }
        current = parent;
    }
    false
}

/// The whole statement of a declaration, and the scope node whose children can see it.
fn statement_of(declaration: Node<'_>) -> Option<(Node<'_>, Node<'_>)> {
    let mut statement = declaration;
    loop {
        let parent = statement.parent()?;
        if CONTAINER_KINDS.contains(&parent.kind()) {
            return Some((statement, parent));
        }
        if !DECLARATION_WRAPPER_KINDS.contains(&parent.kind()) {
            return None;
        }
        statement = parent;
    }
}

/// The operands that `value` can evaluate to, through operators that pass an operand on.
fn value_leaves(value: Node<'_>) -> Vec<Node<'_>> {
    let mut leaves = Vec::new();
    let mut pending = vec![value];
    while let Some(node) = pending.pop() {
        if TRANSPARENT_VALUE_KINDS.contains(&node.kind()) {
            let mut cursor = node.walk();
            pending.extend(node.named_children(&mut cursor));
        } else {
            leaves.push(node);
        }
    }
    leaves
}

fn enclosing_function_name<'a>(file: &'a SourceFile, node: Node<'_>) -> Option<&'a str> {
    let mut current = node.parent()?;
    loop {
        if matches!(symbol_kind(file.kind, current), Some("function" | "method")) {
            return node_text(current.child_by_field_name("name")?, &file.text);
        }
        let parent = current.parent()?;
        if INLINE_FUNCTION_KINDS.contains(&current.kind())
            && symbol_kind(file.kind, parent).is_none()
        {
            return None;
        }
        current = parent;
    }
}

/// True for an identifier that is read as a value, not a member, field or keyword name.
fn is_value_identifier(node: Node<'_>, field: Option<&str>) -> bool {
    if !matches!(node.kind(), "identifier" | "shorthand_property_identifier") {
        return false;
    }
    match field {
        Some("attribute" | "field") => false,
        Some("name") => node.parent().is_none_or(|parent| match parent.kind() {
            "keyword_argument" => false,
            "method_invocation" => parent.child_by_field_name("object").is_none(),
            _ => true,
        }),
        _ => true,
    }
}
