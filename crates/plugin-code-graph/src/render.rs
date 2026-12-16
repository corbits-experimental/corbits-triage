//! Budget-bounded markdown rendering for [`CodeGraphArtifact`].

use std::fmt::Write as _;

use crate::{CalleeDef, CallerEdge, CodeGraphArtifact, FileSymbolSummary};

const TRUNCATION_NOTICE: &str = "\n... (code graph truncated to budget)\n";

struct BoundedSection<'a, T, F, N> {
    heading: &'a str,
    items: &'a [T],
    write_item: F,
    format_omitted: N,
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

    pub(crate) fn render_markdown_body(&self, max_bytes: Option<usize>) -> String {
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
        let has_symbols = !self.files.is_empty();
        let has_callers = !callers_full.is_empty();
        let has_callee_defs = !callee_defs_full.is_empty();

        let avail = max_bytes.map(|lim| lim.saturating_sub(out.len()));
        let total_weight = usize::from(has_symbols) * 30
            + usize::from(has_callers) * 35
            + usize::from(has_callee_defs) * 35;

        if has_symbols {
            if has_callers || has_callee_defs {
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
                    let callee_defs_share = if has_callee_defs {
                        callee_defs_full
                            .len()
                            .min(body_avail.saturating_mul(35) / denom)
                    } else {
                        0
                    };
                    lim.saturating_sub(callers_share.saturating_add(callee_defs_share))
                });
                self.write_changed_symbols_reserved(out, symbols_limit);
            } else {
                self.write_changed_symbols_unreserved(out, max_bytes);
            }
        }

        if has_callers && max_bytes.is_none_or(|lim| out.len() <= lim) {
            if has_callee_defs {
                let callers_limit = max_bytes.map(|lim| {
                    let body_avail = avail.unwrap_or(0);
                    let denom = total_weight.max(1);
                    let callee_defs_share = callee_defs_full
                        .len()
                        .min(body_avail.saturating_mul(35) / denom);
                    lim.saturating_sub(callee_defs_share)
                });
                self.write_callers_reserved(out, callers_limit);
            } else {
                out.push_str(&callers_full);
            }
        }

        if has_callee_defs && max_bytes.is_none_or(|lim| out.len() <= lim) {
            out.push_str(&callee_defs_full);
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
