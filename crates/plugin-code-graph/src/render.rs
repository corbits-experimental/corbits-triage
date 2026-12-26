//! Budget-bounded markdown rendering for [`CodeGraphArtifact`].

use std::fmt::Write as _;

use crate::{
    ArgumentDef, CalleeDef, CallerEdge, CodeGraphArtifact, FileSymbolSummary, ProductionCall,
};

const ARGUMENT_DEFS_HEADING: &str = "\nDefinitions that the arguments of these calls name:\n";
const CALLEES_HEADING: &str = "\n### Referenced Callee & Type Definitions\n\n| Symbol | Defined In | Line | Signature |\n| --- | --- | --- | --- |\n";
const CALLERS_HEADING: &str = "\n### 1-Hop Callers\n\n| Symbol | Defined In | Caller | Line | Snippet |\n| --- | --- | --- | --- | --- |\n";
const CALLS_HEADING: &str = "\n### Production Calls of Changed Functions\n\nEach call is outside the test files and is shown in full.\n";
const SYMBOLS_HEADING: &str = "\n### Changed Symbols\n";
const TRUNCATION_NOTICE: &str = "\n... (code graph truncated to budget)\n";

struct SectionSpec<'a, T, F> {
    heading: &'a str,
    items: &'a [T],
    write_item: F,
    omitted: Option<(&'a str, &'a str, &'a str)>,
}

impl CodeGraphArtifact {
    pub(crate) const fn is_empty(&self) -> bool {
        self.files.is_empty() && self.callers.is_empty() && self.callees.is_empty()
    }

    /// Renders this code graph as unlimited markdown.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        self.render_markdown_bounded(None)
    }

    /// Renders this code graph as markdown.
    ///
    /// `max_bytes` bounds the symbol, caller and callee tables, which come from a search by name:
    /// they are cut to at most that many UTF-8 bytes at a newline boundary (`None` = unlimited).
    /// The production calls follow them in full.
    #[must_use]
    pub fn render_markdown_bounded(&self, max_bytes: Option<usize>) -> String {
        if self.is_empty() {
            let msg = "No supported source files changed.".to_owned();
            return match max_bytes {
                Some(lim) => truncate_markdown_to_budget(msg, lim),
                None => msg,
            };
        }
        self.render_after(String::from("## Code Graph\n\n"), max_bytes)
    }

    pub(crate) fn render_markdown_body(&self, max_bytes: Option<usize>) -> String {
        self.render_after(String::new(), max_bytes)
    }

    fn render_after(&self, mut out: String, max_bytes: Option<usize>) -> String {
        self.write_tables(&mut out, max_bytes);
        if let Some(lim) = max_bytes {
            out = truncate_markdown_to_budget(out, lim);
        }
        self.write_production_calls(&mut out);
        out
    }

    fn write_production_calls(&self, out: &mut String) {
        if self.production_calls.is_empty() {
            return;
        }
        out.push_str(CALLS_HEADING);
        for call in &self.production_calls {
            write_production_call(out, call);
        }
        if !self.argument_defs.is_empty() {
            out.push_str(ARGUMENT_DEFS_HEADING);
        }
        for def in &self.argument_defs {
            write_argument_def(out, def);
        }
    }

    fn write_tables(&self, out: &mut String, max_bytes: Option<usize>) {
        let _ = writeln!(
            out,
            "Languages loaded: {}",
            if self.languages_loaded.is_empty() {
                "none".to_owned()
            } else {
                self.languages_loaded.join(", ")
            }
        );
        let callers_full =
            render_section_to_string(CALLERS_HEADING, &self.callers, max_bytes, write_caller_row);
        let callee_defs_full =
            render_section_to_string(CALLEES_HEADING, &self.callees, max_bytes, write_callee_row);
        let has_symbols = !self.files.is_empty();
        let has_callers = !callers_full.is_empty();
        let has_callee_defs = !callee_defs_full.is_empty();

        let avail = max_bytes.map(|lim| lim.saturating_sub(out.len()));
        let denom = [(has_symbols, 30), (has_callers, 35), (has_callee_defs, 35)]
            .into_iter()
            .filter_map(|(present, weight)| present.then_some(weight))
            .fold(0_usize, usize::saturating_add)
            .max(1);
        let reserve_share = |present: bool, rendered_len: usize| {
            if present {
                rendered_len.min(
                    avail
                        .unwrap_or(0)
                        .saturating_mul(35)
                        .checked_div(denom)
                        .unwrap_or(0),
                )
            } else {
                0
            }
        };

        if has_symbols {
            let reserve_later = has_callers || has_callee_defs;
            let limit = if reserve_later {
                let reserved = reserve_share(has_callers, callers_full.len())
                    .saturating_add(reserve_share(has_callee_defs, callee_defs_full.len()));
                max_bytes.map(|lim| lim.saturating_sub(reserved))
            } else {
                max_bytes
            };
            write_section(
                out,
                limit,
                &SectionSpec {
                    heading: SYMBOLS_HEADING,
                    items: &self.files,
                    write_item: write_file_symbol_entry,
                    omitted: reserve_later.then_some(("\n", "changed file", "changed files")),
                },
            );
        }

        if has_callers && max_bytes.is_none_or(|lim| out.len() <= lim) {
            if has_callee_defs {
                let limit = max_bytes
                    .map(|lim| lim.saturating_sub(reserve_share(true, callee_defs_full.len())));
                write_section(
                    out,
                    limit,
                    &SectionSpec {
                        heading: CALLERS_HEADING,
                        items: &self.callers,
                        write_item: write_caller_row,
                        omitted: Some(("", "caller", "callers")),
                    },
                );
            } else {
                out.push_str(&callers_full);
            }
        }

        if has_callee_defs && max_bytes.is_none_or(|lim| out.len() <= lim) {
            out.push_str(&callee_defs_full);
        }
    }
}

fn render_section_to_string<T, F>(
    heading: &str,
    items: &[T],
    max_bytes: Option<usize>,
    write_item: F,
) -> String
where
    F: Fn(&mut String, &T),
{
    if items.is_empty() {
        return String::new();
    }
    let mut buf = String::new();
    write_section(
        &mut buf,
        max_bytes,
        &SectionSpec {
            heading,
            items,
            write_item,
            omitted: None,
        },
    );
    buf
}

fn write_section<T, F>(out: &mut String, limit: Option<usize>, spec: &SectionSpec<'_, T, F>)
where
    F: Fn(&mut String, &T),
{
    let Some((prefix, singular, plural)) = spec.omitted else {
        out.push_str(spec.heading);
        for item in spec.items {
            if limit.is_some_and(|lim| out.len() > lim) {
                break;
            }
            (spec.write_item)(out, item);
        }
        return;
    };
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
                let word = if remaining == 1 { singular } else { plural };
                let notice = format!("{prefix}... ({remaining} more {word} omitted)\n");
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

fn write_production_call(out: &mut String, call: &ProductionCall) {
    let _ = write!(
        out,
        "\n`{}` ({}) at {}:{}-{}",
        call.symbol, call.defined_in, call.path, call.start_line, call.end_line
    );
    if let Some(route) = &call.route {
        let _ = write!(out, ", {route}");
    }
    out.push('\n');
    write_code_block(out, &call.text);
}

fn write_argument_def(out: &mut String, def: &ArgumentDef) {
    let _ = writeln!(
        out,
        "\n`{}` at {}:{}-{}",
        def.symbol, def.path, def.start_line, def.end_line
    );
    write_code_block(out, &def.text);
}

/// Writes `code` in a fence that is longer than any run of backticks inside it.
fn write_code_block(out: &mut String, code: &str) {
    let longest_run = code
        .split(|c| c != '`')
        .map(str::len)
        .max()
        .unwrap_or_default();
    let fence = "`".repeat(longest_run.saturating_add(1).max(3));
    let _ = writeln!(out, "{fence}\n{code}\n{fence}");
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
            .map(|d| match &d.signature {
                Some(sig) => format!("`{}` (L{})", sanitize_md(sig), d.line),
                None => format!("`{} {}` (L{})", d.kind, sanitize_md(&d.name), d.line),
            })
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
    if !file.siblings.is_empty() {
        let sibs = file
            .siblings
            .iter()
            .map(|s| sanitize_md(s))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "  - Siblings: {sibs}");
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
