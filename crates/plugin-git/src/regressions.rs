//! Deterministic regression signal scanner and pure-compute Stage 3 analyzer.

use std::collections::{BTreeMap, BTreeSet};

use triage_git::CodePrDomain;
use triage_git::artifacts::{RegressionSignal, RegressionsArtifact};
use triage_git::diff::{DiffFile, DiffLineKind, FileStatus, ParsedDiff};
use triage_git::domain::{CodeAnchor, PrFindingExt, PrSeverity};
use triage_proto::artifact::{ArtifactReader, ArtifactSpec, ContextScope};
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, Finding};
use triage_proto::hooks::StageError;
use triage_proto::keys::{ArtifactKey, Fingerprint, KeyError, PluginId, PluginVersion, RuleId};
use triage_proto::stages::{Analyzer, RunMeta};

use crate::{
    PLUGIN_ID, PLUGIN_VERSION, RULE_LARGE_TEST_DELETION, RULE_REMOVED_EXPORT,
    RULE_REMOVED_GUARDRAIL, RULE_REMOVED_ROUTE,
};

pub const SIGNAL_REMOVED_EXPORT: &str = "removed-export";
pub const SIGNAL_REMOVED_GUARDRAIL: &str = "removed-guardrail";
pub const SIGNAL_LARGE_TEST_DELETION: &str = "large-test-deletion";
pub const SIGNAL_REMOVED_ROUTE: &str = "removed-route";
pub const SIGNAL_DELETED_FILE: &str = "deleted-file";
pub const SIGNAL_REMOVED_TEST_ASSERTION: &str = "removed-test-assertion";

const LARGE_TEST_DELETION_LINES: usize = 30;
const GUARDRAIL_TOKENS: &str = "PreAuthorize Secured authorize requireAuth isTrusted verifySignature \
    HTTPException rateLimit idempotency AbortSignal timeout validate SecurityFilterChain";
const ROUTE_METHODS: &[&str] = &["get", "post", "put", "delete", "patch"];
const ROUTE_ANNOTATIONS: &[&str] = &[
    "@GetMapping",
    "@PostMapping",
    "@PutMapping",
    "@DeleteMapping",
    "@PatchMapping",
    "@RequestMapping",
];
const TEST_ASSERT_CALLS: &[&str] = &[
    "test(",
    "it(",
    "expect(",
    "assert(",
    "assert!(",
    "assert_eq!(",
    "assert_ne!(",
    "assertEquals(",
    "assertThat(",
    "assertThrows(",
    "verify(",
];

#[derive(Default)]
struct PrAddedContext {
    exports: BTreeSet<String>,
    routes: BTreeSet<String>,
    guards: BTreeSet<String>,
    deleted_basenames: BTreeSet<String>,
}

#[derive(Default)]
struct FileScan {
    dropped_exports: BTreeMap<String, Option<CodeAnchor>>,
    dropped_routes: BTreeMap<String, Option<CodeAnchor>>,
    dropped_guards: BTreeMap<String, Option<CodeAnchor>>,
    removed_try: usize,
    added_try: usize,
    try_anchor: Option<CodeAnchor>,
    removed_assertions: usize,
    added_assertions: usize,
    removed_lines: usize,
    added_lines: usize,
}

#[must_use]
pub(crate) fn is_test_file_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let in_test_dir = [
        "__tests__/",
        "__fixtures__/",
        "test/",
        "tests/",
        "spec/",
        "specs/",
        "e2e/",
    ]
    .iter()
    .any(|d| lower.starts_with(d) || lower.contains(&format!("/{d}")));
    in_test_dir
        || lower.contains(".test.")
        || lower.contains(".spec.")
        || lower.ends_with("_test.go")
        || lower.ends_with("_test.py")
        || lower.ends_with("_test.rs")
}

#[must_use]
pub(crate) fn count_try_catch_markers(line: &str) -> usize {
    usize::from(contains_keyword_before(line, "try", '{'))
        + usize::from(
            contains_keyword_before(line, "catch", '(')
                || contains_keyword_before(line, "catch", '{'),
        )
}

const fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn is_word_boundary(bytes: &[u8], start: usize, end: usize) -> bool {
    (start == 0 || bytes.get(start - 1).is_none_or(|b| !is_ident_char(*b)))
        && bytes.get(end).is_none_or(|b| !is_ident_char(*b))
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    haystack
        .match_indices(needle)
        .any(|(i, _)| is_word_boundary(bytes, i, i + needle.len()))
}

fn contains_keyword_before(line: &str, kw: &str, expected: char) -> bool {
    let bytes = line.as_bytes();
    line.match_indices(kw).any(|(i, _)| {
        let end = i + kw.len();
        is_word_boundary(bytes, i, end)
            && line
                .get(end..)
                .is_some_and(|r| r.trim_start().starts_with(expected))
    })
}

fn take_ident(s: &str) -> Option<&str> {
    let first = *s.as_bytes().first()?;
    if !(first.is_ascii_alphabetic() || first == b'_' || first == b'$') {
        return None;
    }
    let end = s.bytes().take_while(|&b| is_ident_char(b)).count();
    s.get(..end)
}

fn extract_quoted_literal(s: &str) -> Option<&str> {
    let t = s.trim_start();
    let quote = t.chars().next().filter(|c| matches!(c, '"' | '\'' | '`'))?;
    let val = t.get(1..)?.split_once(quote)?.0;
    (!val.is_empty()).then_some(val)
}

fn extract_export_names(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("export ").map(str::trim_start) {
        if let Some(after_default) = rest.strip_prefix("default ").map(str::trim_start) {
            let inner = after_default
                .strip_prefix("async ")
                .map_or(after_default, str::trim_start);
            for kw in ["function ", "class "] {
                if let Some(ident) = inner
                    .strip_prefix(kw)
                    .and_then(|s| take_ident(s.trim_start()))
                {
                    return vec![ident.to_owned()];
                }
            }
            return vec!["default".to_owned()];
        }
        let after_type = rest.strip_prefix("type ").map_or(rest, str::trim_start);
        if let Some((body, _)) = after_type.strip_prefix('{').and_then(|s| s.split_once('}')) {
            return body
                .split(',')
                .filter_map(|raw| {
                    let s = raw.trim();
                    let s = s.strip_prefix("type ").map_or(s, str::trim_start);
                    take_ident(s.rsplit_once(" as ").map_or(s, |(_, a)| a.trim()))
                        .map(str::to_owned)
                })
                .collect();
        }
        let after_async = rest.strip_prefix("async ").map_or(rest, str::trim_start);
        for kw in [
            "function ",
            "const ",
            "let ",
            "var ",
            "class ",
            "type ",
            "interface ",
            "enum ",
        ] {
            if let Some(ident) = after_async
                .strip_prefix(kw)
                .and_then(|s| take_ident(s.trim_start()))
            {
                return vec![ident.to_owned()];
            }
        }
    }
    if let Some(mut rest) = trimmed.strip_prefix("pub ").map(str::trim_start) {
        loop {
            if let Some(next) = rest
                .strip_prefix("async ")
                .or_else(|| rest.strip_prefix("unsafe "))
            {
                rest = next.trim_start();
            } else if let Some(next) = rest.strip_prefix("const ").map(str::trim_start) {
                if next.starts_with("fn ")
                    || next.starts_with("unsafe ")
                    || next.starts_with("async ")
                {
                    rest = next;
                } else {
                    return take_ident(next).map_or_else(Vec::new, |id| vec![id.to_owned()]);
                }
            } else {
                break;
            }
        }
        for kw in [
            "fn ", "struct ", "enum ", "trait ", "type ", "static ", "mod ",
        ] {
            if let Some(ident) = rest
                .strip_prefix(kw)
                .and_then(|s| take_ident(s.trim_start()))
            {
                return vec![ident.to_owned()];
            }
        }
    }
    Vec::new()
}

fn file_basename_without_ext(path: &str) -> &str {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.rsplit_once('.').map_or(file, |(stem, _)| stem)
}

fn extract_routes(line: &str) -> Vec<String> {
    let mut routes = Vec::new();
    for method in ROUTE_METHODS {
        let needle = format!(".{method}(");
        for (i, _) in line.match_indices(&needle) {
            if let Some(path) = line
                .get(i + needle.len()..)
                .and_then(extract_quoted_literal)
                && path.starts_with('/')
            {
                routes.push(format!("{method} {path}"));
            }
        }
    }
    for ann in ROUTE_ANNOTATIONS {
        for (i, _) in line.match_indices(ann) {
            let Some(inside) = line
                .get(i + ann.len()..)
                .and_then(|s| s.trim_start().strip_prefix('('))
            else {
                continue;
            };
            let trimmed = inside.trim_start();
            let cand = trimmed
                .strip_prefix("value")
                .or_else(|| trimmed.strip_prefix("path"))
                .and_then(|s| s.trim_start().strip_prefix('='))
                .unwrap_or(trimmed);
            if let Some(path) = extract_quoted_literal(cand) {
                routes.push(format!("{ann} {path}"));
            }
        }
    }
    routes
}

fn count_test_assertions(line: &str) -> usize {
    let bytes = line.as_bytes();
    let calls: usize = TEST_ASSERT_CALLS
        .iter()
        .map(|call| {
            line.match_indices(call)
                .filter(|&(i, _)| i == 0 || bytes.get(i - 1).is_none_or(|b| !is_ident_char(*b)))
                .count()
        })
        .sum();
    usize::from(line.contains("@Test") || line.contains("#[test]")) + calls
}

fn collect_pr_added_context(diff: &ParsedDiff) -> PrAddedContext {
    let mut ctx = PrAddedContext::default();
    for file in &diff.files {
        if file.status == FileStatus::Deleted
            && let Some(base) = file
                .display_path()
                .map(file_basename_without_ext)
                .filter(|b| !b.is_empty())
        {
            ctx.deleted_basenames.insert(base.to_owned());
        }
        for line in file
            .hunks
            .iter()
            .flat_map(|h| &h.lines)
            .filter(|l| l.kind == DiffLineKind::Added)
        {
            ctx.exports.extend(extract_export_names(&line.content));
            ctx.routes.extend(extract_routes(&line.content));
            for tok in GUARDRAIL_TOKENS.split(' ') {
                if contains_word(&line.content, tok) {
                    ctx.guards.insert(tok.to_owned());
                }
            }
        }
    }
    ctx
}

fn first_file_anchor(file: &DiffFile) -> Option<CodeAnchor> {
    if file.status == FileStatus::Deleted {
        return None;
    }
    let new_path = file.new_path.as_deref()?;
    file.hunks
        .iter()
        .find_map(|h| h.new_line_range().map(|(s, _)| s))
        .map(|line| CodeAnchor::single_line(new_path, line))
}

impl FileScan {
    fn record_deleted(
        &mut self,
        content: &str,
        is_deleted_file: bool,
        pr_added: &PrAddedContext,
        anchor: Option<&CodeAnchor>,
    ) {
        self.removed_lines += 1;
        let try_hits = count_try_catch_markers(content);
        if try_hits > 0 {
            self.removed_try += try_hits;
            if self.try_anchor.is_none() {
                self.try_anchor = anchor.cloned();
            }
        }
        self.removed_assertions += count_test_assertions(content);
        for route in extract_routes(content) {
            if !pr_added.routes.contains(&route) {
                self.dropped_routes
                    .entry(route)
                    .or_insert_with(|| anchor.cloned());
            }
        }
        if is_deleted_file {
            return;
        }
        let reexport_from_deleted = !pr_added.deleted_basenames.is_empty()
            && content
                .split_once(" from ")
                .and_then(|(_, after)| extract_quoted_literal(after))
                .is_some_and(|spec| {
                    pr_added
                        .deleted_basenames
                        .contains(file_basename_without_ext(spec))
                });
        if !reexport_from_deleted {
            for name in extract_export_names(content) {
                if !pr_added.exports.contains(&name) {
                    self.dropped_exports
                        .entry(name)
                        .or_insert_with(|| anchor.cloned());
                }
            }
        }
        for tok in GUARDRAIL_TOKENS.split(' ') {
            if contains_word(content, tok) && !pr_added.guards.contains(tok) {
                self.dropped_guards
                    .entry(tok.to_owned())
                    .or_insert_with(|| anchor.cloned());
            }
        }
    }

    fn into_signals(self, file: &DiffFile, path: &str) -> Vec<RegressionSignal> {
        let mut signals = Vec::new();
        let push = |out: &mut Vec<RegressionSignal>, kind: &str, detail: String, anchor| {
            out.push(RegressionSignal {
                path: path.to_owned(),
                kind: kind.to_owned(),
                detail,
                anchor,
            });
        };
        if file.status == FileStatus::Deleted {
            push(
                &mut signals,
                SIGNAL_DELETED_FILE,
                format!("Deleted file {path}"),
                None,
            );
            if is_test_file_path(path) {
                push(
                    &mut signals,
                    SIGNAL_LARGE_TEST_DELETION,
                    format!("Deleted test file {path} (-{} lines)", self.removed_lines),
                    None,
                );
            }
            push_joined(
                &mut signals,
                path,
                SIGNAL_REMOVED_ROUTE,
                "Removed route(s)",
                &self.dropped_routes,
            );
            return signals;
        }
        push_joined(
            &mut signals,
            path,
            SIGNAL_REMOVED_EXPORT,
            "Removed public export(s)",
            &self.dropped_exports,
        );
        push_joined(
            &mut signals,
            path,
            SIGNAL_REMOVED_ROUTE,
            "Removed route(s)",
            &self.dropped_routes,
        );
        push_joined(
            &mut signals,
            path,
            SIGNAL_REMOVED_GUARDRAIL,
            "Removed or weakened guardrail(s)",
            &self.dropped_guards,
        );
        if self.removed_try > self.added_try {
            push(
                &mut signals,
                SIGNAL_REMOVED_GUARDRAIL,
                format!(
                    "Removed try/catch error handling ({} removed vs {} added)",
                    self.removed_try, self.added_try
                ),
                self.try_anchor.or_else(|| first_file_anchor(file)),
            );
        }
        if is_test_file_path(path) {
            if self.removed_assertions > self.added_assertions {
                push(
                    &mut signals,
                    SIGNAL_REMOVED_TEST_ASSERTION,
                    format!(
                        "Net removed test cases/assertions ({} removed vs {} added)",
                        self.removed_assertions, self.added_assertions
                    ),
                    first_file_anchor(file),
                );
            }
            let net = self.removed_lines.saturating_sub(self.added_lines);
            if net >= LARGE_TEST_DELETION_LINES {
                push(
                    &mut signals,
                    SIGNAL_LARGE_TEST_DELETION,
                    format!(
                        "Large net deletion in test file (-{}/+{}, net -{net} lines)",
                        self.removed_lines, self.added_lines
                    ),
                    first_file_anchor(file),
                );
            }
        }
        signals
    }
}

fn push_joined(
    signals: &mut Vec<RegressionSignal>,
    path: &str,
    kind: &str,
    prefix: &str,
    items: &BTreeMap<String, Option<CodeAnchor>>,
) {
    if items.is_empty() {
        return;
    }
    let names: Vec<&str> = items.keys().take(5).map(String::as_str).collect();
    signals.push(RegressionSignal {
        path: path.to_owned(),
        kind: kind.to_owned(),
        detail: format!("{prefix}: {}", names.join(", ")),
        anchor: items.values().find_map(Clone::clone),
    });
}

/// Scans `diff` and emits deterministic mechanical regression signals.
#[must_use]
pub fn detect_regressions(diff: &ParsedDiff, max_signals: Option<usize>) -> RegressionsArtifact {
    let pr_added = collect_pr_added_context(diff);
    let mut signals = Vec::new();
    for file in &diff.files {
        let Some(path) = file.display_path() else {
            continue;
        };
        let is_deleted = file.status == FileStatus::Deleted;
        let anchor_path = (!is_deleted).then_some(file.new_path.as_deref()).flatten();
        let mut scan = FileScan::default();
        for hunk in &file.hunks {
            let new_range = hunk.new_line_range();
            let mut last_new = new_range.map(|(s, _)| s);
            for line in &hunk.lines {
                if let (Some(n), Some((s, e))) = (line.new_line, new_range)
                    && (s..=e).contains(&n)
                {
                    last_new = Some(n);
                }
                let anchor = anchor_path.and_then(|new_path| {
                    let (s, e) = new_range?;
                    let line_no = last_new.filter(|n| (s..=e).contains(n)).unwrap_or(s);
                    Some(CodeAnchor::single_line(new_path, line_no))
                });
                match line.kind {
                    DiffLineKind::Added => {
                        scan.added_lines += 1;
                        scan.added_try += count_try_catch_markers(&line.content);
                        scan.added_assertions += count_test_assertions(&line.content);
                    }
                    DiffLineKind::Deleted => {
                        scan.record_deleted(&line.content, is_deleted, &pr_added, anchor.as_ref());
                    }
                    DiffLineKind::Context => {}
                }
            }
        }
        signals.extend(scan.into_signals(file, path));
    }
    if let Some(limit) = max_signals {
        let (mut prioritized, advisory): (Vec<_>, Vec<_>) = signals
            .into_iter()
            .partition(|s| map_signal_to_rule(&s.kind).is_some());
        prioritized.extend(advisory);
        prioritized.truncate(limit);
        signals = prioritized;
    }
    RegressionsArtifact { signals }
}

/// Pure-compute Stage 3 [`Analyzer`] turning [`RegressionsArtifact`] signals into findings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MechanicalRegressionsAnalyzer {
    plugin_id: PluginId,
    version: PluginVersion,
}

impl MechanicalRegressionsAnalyzer {
    /// Constructs a validated [`MechanicalRegressionsAnalyzer`] with id `triage.git`.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or version is invalid.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
        })
    }
}

fn map_signal_to_rule(kind: &str) -> Option<(&'static str, &'static str, PrSeverity, u16)> {
    match kind {
        SIGNAL_REMOVED_EXPORT => Some((
            RULE_REMOVED_EXPORT,
            "Removed public export",
            PrSeverity::High,
            8_500,
        )),
        SIGNAL_REMOVED_GUARDRAIL => Some((
            RULE_REMOVED_GUARDRAIL,
            "Removed guardrail or error handling",
            PrSeverity::High,
            8_500,
        )),
        SIGNAL_LARGE_TEST_DELETION => Some((
            RULE_LARGE_TEST_DELETION,
            "Large test deletion",
            PrSeverity::Medium,
            8_500,
        )),
        SIGNAL_REMOVED_ROUTE => Some((
            RULE_REMOVED_ROUTE,
            "Removed HTTP route",
            PrSeverity::High,
            9_000,
        )),
        _ => None,
    }
}

impl Analyzer<CodePrDomain> for MechanicalRegressionsAnalyzer {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::PureCompute
    }
    fn context_scope(&self) -> ContextScope {
        ContextScope::LeanOnly
    }
    fn requires(&self) -> Result<Vec<ArtifactKey>, KeyError> {
        Ok(vec![RegressionsArtifact::key()?])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let record = artifacts.get_required::<RegressionsArtifact>()?;
        let (mut findings, mut skipped) = (Vec::new(), 0usize);
        for signal in &record.payload.signals {
            let Some((raw_rule_id, label, severity, confidence_bps)) =
                map_signal_to_rule(&signal.kind)
            else {
                skipped += 1;
                continue;
            };
            let rule_id = RuleId::parse(raw_rule_id)?;
            findings.push(Finding {
                fingerprint: Fingerprint::derive(&rule_id, &signal.path, &signal.detail),
                rule_id,
                title: format!("{label} in {}", signal.path),
                summary: signal.detail.clone(),
                anchor: signal.anchor.clone(),
                confidence_bps,
                ext: PrFindingExt {
                    severity,
                    evidence: format!("{}: {}", signal.path, signal.detail),
                    fixes: Vec::new(),
                },
            });
        }
        Ok(AnalyzerOutput {
            plugin_id: self.id(),
            plugin_version: self.version(),
            execution_mode: ExecutionMode::PureCompute,
            notes: vec![format!(
                "scanned {} regression signal(s); emitted {} finding(s), {} advisory signal(s)",
                record.payload.signals.len(),
                findings.len(),
                skipped
            )],
            findings,
            ruled_out: Vec::new(),
        })
    }
}
