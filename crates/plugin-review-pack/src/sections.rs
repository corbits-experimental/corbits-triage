//! Git PR Gather-artifact-to-markdown section renderers feeding [`triage_llm::prefix`].

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use triage_git::artifacts::{
    ChangedFileEntry, ChangedFilesArtifact, DiffArtifact, DocsBundleArtifact, PR_DESCRIPTION_SOURCE,
};
use triage_git::diff::{DiffFile, DiffHunk, DiffLineKind, FileStatus, ParsedDiff, is_lockfile};
use triage_llm::prefix::{build_shared_prefix, extend_prefix};
use triage_proto::artifact::{ArtifactReader, Audience};
use triage_proto::hooks::StageError;

use crate::context;
use crate::prompts::fill;

/// Maximum byte size of the inlined unified diff before lower-priority files
/// are deferred to on-demand `git diff` inspection.
pub const MAX_INLINED_DIFF_BYTES: usize = 256 * 1024;
const MAX_OMITTED_SUMMARY_FILES: usize = 200;
const MAX_OVERFLOW_FILE_BYTES: usize = 40 * 1024;
/// The most changed files that the list shows flat, in the order of the diff.
const MAX_FLAT_CHANGED_FILES: usize = 120;
const MIN_OVERFLOW_FILE_BYTES: usize = 12 * 1024;

struct RankedDiffFile<'a> {
    tier: u8,
    idx: usize,
    est_bytes: usize,
    file: &'a DiffFile,
}

/// Builds the shared `Audience::Lean` system prompt prefix from `system_base`, `diff`,
/// and lean gathered artifacts.
///
/// # Errors
/// Returns [`StageError`] if required lean artifacts cannot be read.
pub fn build_lean_system_prompt(
    system_base: &str,
    diff: &DiffArtifact,
    artifacts: ArtifactReader<'_>,
) -> Result<String, StageError> {
    let changed_files = artifacts.get_required::<ChangedFilesArtifact>()?;
    let extra_lean: Vec<(String, String)> = artifacts
        .context_sections_for(Audience::Lean)
        .into_iter()
        .map(|s| (s.heading, s.body))
        .collect();
    let lean_sections = context::place(
        render_lean_sections(diff, &changed_files.payload, &extra_lean),
        "Context Files",
    );
    Ok(build_shared_prefix(system_base, &lean_sections))
}

/// Builds the `Audience::Full` system prompt by extending [`build_lean_system_prompt`]
/// with linked documents and full-audience context sections.
///
/// # Errors
/// Returns [`StageError`] if required artifacts or optional full-audience documents fail decoding.
pub fn build_full_system_prompt(
    system_base: &str,
    diff: &DiffArtifact,
    artifacts: ArtifactReader<'_>,
) -> Result<String, StageError> {
    let lean_prefix = build_lean_system_prompt(system_base, diff, artifacts)?;
    let mut full_sections = artifacts
        .get::<DocsBundleArtifact>()?
        .map_or_else(Vec::new, |r| render_full_sections(&r.payload));
    full_sections.extend(
        artifacts
            .context_sections_for(Audience::Full)
            .into_iter()
            .map(|s| (s.heading, s.body)),
    );
    if full_sections.is_empty() {
        return Ok(lean_prefix);
    }
    let full_sections = context::place(
        full_sections,
        "Context Files: Tickets, Decisions and History",
    );
    Ok(extend_prefix(&lean_prefix, &full_sections))
}

/// Renders all `Audience::Lean` PR sections plus non-empty extra plugin sections,
/// preceded by a dynamic `Workspace Resource Map`.
#[must_use]
pub fn render_lean_sections(
    diff: &DiffArtifact,
    changed_files: &ChangedFilesArtifact,
    extra_lean_sections: &[(String, String)],
) -> Vec<(String, String)> {
    let mut body_sections = Vec::with_capacity(extra_lean_sections.len().saturating_add(2));
    let mut map_headings: Vec<&str> =
        Vec::with_capacity(extra_lean_sections.len().saturating_add(2));

    map_headings.push("Changed Files");
    body_sections.push((
        "Changed Files".to_owned(),
        render_changed_files_body(changed_files, diff),
    ));

    map_headings.push("Unified Diff");
    body_sections.push((
        format!("Unified Diff ({} -> {})", diff.base_ref, diff.head_ref),
        render_diff_body(diff),
    ));

    for (heading, body) in extra_lean_sections {
        if !body.trim().is_empty() {
            map_headings.push(heading.as_str());
            body_sections.push((heading.clone(), body.clone()));
        }
    }

    let resource_map = format!(
        "- Repository checkout: git repository at `{}` compared against `{}` (inspect full files, callers, `git log`, `git show`, `rg`/`grep`, and read-only runtime checks via `shell`).\n\
         {}- Changed files: {}\n\
         - Deterministic sections below: {}\n",
        diff.head_ref,
        diff.base_ref,
        context::base_checkout_line(),
        changed_files.files.len(),
        map_headings.join(", ")
    );
    let mut sections = Vec::with_capacity(body_sections.len().saturating_add(1));
    sections.push(("Workspace Resource Map".to_owned(), resource_map));
    sections.extend(body_sections);
    sections
}

/// Renders `Audience::Full` documents into `(heading, body)` sections suitable for
/// [`triage_llm::prefix::extend_prefix`].
///
/// The pull request text has its own section. It says what the author did; a ticket or a
/// decision says what was asked. Under one heading a lens took the author's words as a decision,
/// and let them clear work that a ticket rules out.
#[must_use]
pub fn render_full_sections(docs_bundle: &DocsBundleArtifact) -> Vec<(String, String)> {
    let (authors, linked): (Vec<_>, Vec<_>) = docs_bundle
        .docs
        .iter()
        .partition(|doc| doc.source == PR_DESCRIPTION_SOURCE);
    [
        ("Pull Request Text (the author's claim)", authors),
        ("Linked Context Documents", linked),
    ]
    .into_iter()
    .filter(|(_, docs)| !docs.is_empty())
    .map(|(heading, docs)| {
        let mut body = String::new();
        for (idx, doc) in docs.iter().enumerate() {
            if idx > 0 {
                body.push('\n');
            }
            let content = doc.content.trim_end_matches('\n');
            let _ = writeln!(
                body,
                "### {}: {} (source: {})\n{content}",
                doc.id, doc.title, doc.source
            );
        }
        (heading.to_owned(), body)
    })
    .collect()
}

fn render_changed_files_body(changed_files: &ChangedFilesArtifact, diff: &DiffArtifact) -> String {
    if changed_files.files.is_empty() {
        return "- (none)\n".to_owned();
    }
    let mut by_path: HashMap<&str, &DiffFile> = HashMap::with_capacity(diff.diff.files.len());
    for file in &diff.diff.files {
        if let Some(d) = file.display_path() {
            by_path.entry(d).or_insert(file);
        }
        if let Some(o) = file.old_path.as_deref() {
            by_path.entry(o).or_insert(file);
        }
    }
    // A list that a reader takes in at once keeps the order of the diff.
    if changed_files.files.len() <= MAX_FLAT_CHANGED_FILES {
        let mut out = String::new();
        for entry in &changed_files.files {
            write_changed_file(&mut out, entry, by_path.get(entry.path.as_str()).copied());
        }
        return out;
    }
    // A longer list is a map: each area with its size, the area and the file with the most
    // changed lines first, so the weight of the change shows before its small edits.
    let weight = |e: &ChangedFileEntry| e.additions.saturating_add(e.deletions);
    let mut areas: Vec<(&str, Vec<&ChangedFileEntry>)> = Vec::new();
    for entry in &changed_files.files {
        let area = area_of(&entry.path);
        match areas.iter_mut().find(|(name, _)| *name == area) {
            Some((_, files)) => files.push(entry),
            None => areas.push((area, vec![entry])),
        }
    }
    let total = |files: &[&ChangedFileEntry]| -> u32 {
        files.iter().fold(0, |sum, e| sum.saturating_add(weight(e)))
    };
    areas.sort_by_key(|(_, files)| Reverse(total(files)));
    let mut out = format!(
        "{} files in {} areas. The area and the file with the most changed lines come first.\n",
        changed_files.files.len(),
        areas.len()
    );
    for (area, mut files) in areas {
        files.sort_by_key(|e| Reverse(weight(e)));
        let added = files
            .iter()
            .fold(0_u32, |sum, e| sum.saturating_add(e.additions));
        let deleted = files
            .iter()
            .fold(0_u32, |sum, e| sum.saturating_add(e.deletions));
        let _ = writeln!(
            out,
            "### {area} ({} files, +{added}/-{deleted})",
            files.len()
        );
        for entry in files {
            write_changed_file(&mut out, entry, by_path.get(entry.path.as_str()).copied());
        }
    }
    out
}

/// The first two folders of a path, or its first folder, or `.` for a file at the top.
fn area_of(path: &str) -> &str {
    let mut ends = path.match_indices('/').map(|(at, _)| at);
    match (ends.next(), ends.next()) {
        (_, Some(second)) => path.get(..second).unwrap_or(path),
        (Some(first), None) => path.get(..first).unwrap_or(path),
        (None, _) => ".",
    }
}

/// One line of the changed files list: status, path, size, and the changed line ranges.
fn write_changed_file(out: &mut String, entry: &ChangedFileEntry, diff_file: Option<&DiffFile>) {
    let display_path: Cow<'_, str> = if entry.status == FileStatus::Renamed
        && let Some(file) = diff_file
        && let (Some(old), Some(new)) = (file.old_path.as_deref(), file.new_path.as_deref())
        && old != new
    {
        Cow::Owned(format!("{old} -> {new}"))
    } else {
        Cow::Borrowed(entry.path.as_str())
    };
    let _ = write!(
        out,
        "- [{}] {} (+{}/-{})",
        file_status_label(entry.status),
        display_path,
        entry.additions,
        entry.deletions
    );
    if let Some(file) = diff_file {
        let ranges: Vec<String> = file
            .hunks
            .iter()
            .filter_map(|h| {
                let (s, e) = h.new_line_range()?;
                Some(if s == e {
                    format!("L{s}")
                } else {
                    format!("L{s}-{e}")
                })
            })
            .collect();
        if !ranges.is_empty() {
            let _ = write!(out, " [hunks: {}]", ranges.join(", "));
        }
    }
    out.push('\n');
}

/// The diff as a lens gets it: whole, or for a lens that reads in parts (see
/// [`crate::specs::AnalyzerSpec::in_parts`]) in parts that each fit whole in a prompt. A part
/// holds files that follow each other in the diff, so files of one folder stay together.
/// Generated files are in no part; the checkout holds them.
pub(crate) fn parts_of(diff: &DiffArtifact, in_parts: bool) -> Vec<DiffArtifact> {
    let size = |file: &DiffFile| estimated_diff_file_bytes(file).saturating_add(1);
    let whole: usize = diff.diff.files.iter().map(size).sum();
    if !in_parts || whole <= MAX_INLINED_DIFF_BYTES {
        return vec![diff.clone()];
    }
    let mut parts: Vec<Vec<DiffFile>> = Vec::new();
    let mut room = 0_usize;
    for file in diff.diff.files.iter().filter(|f| diff_file_tier(f) < 3) {
        let bytes = size(file);
        match parts.last_mut() {
            Some(part) if bytes <= room => {
                part.push(file.clone());
                room = room.saturating_sub(bytes);
            }
            _ => {
                parts.push(vec![file.clone()]);
                room = MAX_INLINED_DIFF_BYTES.saturating_sub(bytes);
            }
        }
    }
    parts
        .into_iter()
        .map(|files| DiffArtifact {
            base_ref: diff.base_ref.clone(),
            head_ref: diff.head_ref.clone(),
            diff: ParsedDiff { files },
        })
        .collect()
}

/// The folders that hold the files of a diff.
pub(crate) fn folders_of(diff: &DiffArtifact) -> String {
    let mut folders: Vec<String> = Vec::new();
    for path in diff.diff.files.iter().filter_map(DiffFile::display_path) {
        let folder = format!("`{}`", area_of(path));
        if !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    folders.join(", ")
}

/// The words that tell a lens which part of the change its conversation has.
pub(crate) fn part_words(part: usize, parts: usize, diff: &DiffArtifact) -> String {
    fill(
        prompt!("analyzer-part.md"),
        &[
            ("part", &part.to_string()),
            ("parts", &parts.to_string()),
            ("files", &diff.diff.files.len().to_string()),
            ("folders", &folders_of(diff)),
        ],
    )
}

fn render_diff_body(diff: &DiffArtifact) -> String {
    if diff.diff.files.is_empty() {
        return "(empty diff)\n".to_owned();
    }
    let mut out = String::new();
    let mut overflowed = false;
    for (idx, file) in diff.diff.files.iter().enumerate() {
        if min_diff_file_bytes(file) > MAX_INLINED_DIFF_BYTES.saturating_sub(out.len()) {
            overflowed = true;
            break;
        }
        if idx > 0 {
            out.push('\n');
        }
        write_diff_file(&mut out, file, &diff.base_ref, &diff.head_ref);
        if out.len() > MAX_INLINED_DIFF_BYTES {
            overflowed = true;
            break;
        }
    }
    if !overflowed {
        return out;
    }
    render_budgeted_diff_body(diff)
}

fn render_budgeted_diff_body(diff: &DiffArtifact) -> String {
    let mut ranked: Vec<RankedDiffFile<'_>> = diff
        .diff
        .files
        .iter()
        .enumerate()
        .map(|(idx, file)| RankedDiffFile {
            tier: diff_file_tier(file),
            idx,
            est_bytes: estimated_diff_file_bytes(file),
            file,
        })
        .collect();
    ranked.sort_unstable_by_key(|item| (item.tier, item.est_bytes, item.idx));

    let mut tier_counts = [0usize; 4];
    let mut tier_bytes = [0usize; 4];
    for item in &ranked {
        let t = usize::from(item.tier);
        if let Some(count) = tier_counts.get_mut(t) {
            *count = count.saturating_add(1);
        }
        if let Some(bytes) = tier_bytes.get_mut(t) {
            *bytes = bytes.saturating_add(item.est_bytes);
        }
    }

    let mut remaining = MAX_INLINED_DIFF_BYTES;
    let mut inlined: Vec<(usize, String)> = Vec::new();
    let mut omitted: Vec<&DiffFile> = Vec::new();

    for item in ranked {
        let t = usize::from(item.tier);
        let remaining_in_tier = tier_counts.get(t).copied().unwrap_or(1).max(1);
        let remaining_tier_bytes = tier_bytes.get(t).copied().unwrap_or(0);
        if let Some(count) = tier_counts.get_mut(t) {
            *count = count.saturating_sub(1);
        }
        if let Some(bytes) = tier_bytes.get_mut(t) {
            *bytes = bytes.saturating_sub(item.est_bytes);
        }

        let sep = usize::from(!inlined.is_empty());
        if remaining <= sep {
            omitted.push(item.file);
            continue;
        }
        let avail = remaining.saturating_sub(sep);

        if item.tier == 3 {
            if min_diff_file_bytes(item.file) > avail {
                omitted.push(item.file);
                continue;
            }
            let mut block = String::new();
            write_diff_file(&mut block, item.file, &diff.base_ref, &diff.head_ref);
            if block.len() <= avail {
                remaining = remaining.saturating_sub(block.len().saturating_add(sep));
                inlined.push((item.idx, block));
            } else {
                omitted.push(item.file);
            }
            continue;
        }

        let cap = if remaining_tier_bytes > remaining {
            remaining
                .checked_div(remaining_in_tier)
                .unwrap_or(remaining)
                .clamp(MIN_OVERFLOW_FILE_BYTES, MAX_OVERFLOW_FILE_BYTES)
                .min(avail)
        } else {
            avail
        };
        if let Some(block) = render_diff_file_capped(item.file, cap, &diff.base_ref, &diff.head_ref)
        {
            remaining = remaining.saturating_sub(block.len().saturating_add(sep));
            inlined.push((item.idx, block));
        } else {
            omitted.push(item.file);
        }
    }
    inlined.sort_unstable_by_key(|(idx, _)| *idx);

    let mut out = String::new();
    for (pos, (_, block)) in inlined.into_iter().enumerate() {
        if pos > 0 {
            out.push('\n');
        }
        out.push_str(&block);
    }
    write_omitted_diffs_footer(&mut out, &omitted, &diff.base_ref, &diff.head_ref);
    out
}

fn write_omitted_diffs_footer(
    out: &mut String,
    omitted: &[&DiffFile],
    base_ref: &str,
    head_ref: &str,
) {
    if omitted.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    let range = shell_quote(&format!("{base_ref}...{head_ref}"));
    let _ = writeln!(
        out,
        "### Omitted Diffs (inspect via git diff {range} -- <path>)"
    );
    for file in omitted.iter().take(MAX_OMITTED_SUMMARY_FILES) {
        let _ = writeln!(
            out,
            "- {} (+{}/-{})",
            format_diff_file_path(file),
            file.additions,
            file.deletions
        );
    }
    let extra = omitted.len().saturating_sub(MAX_OMITTED_SUMMARY_FILES);
    if extra > 0 {
        let _ = writeln!(
            out,
            "- ... and {extra} more files; run git diff --stat {range}"
        );
    }
}

const fn diff_line_marker(kind: DiffLineKind) -> char {
    match kind {
        DiffLineKind::Context => ' ',
        DiffLineKind::Added => '+',
        DiffLineKind::Deleted => '-',
    }
}

fn format_diff_file_path(file: &DiffFile) -> Cow<'_, str> {
    if file.status == FileStatus::Renamed
        && let (Some(old), Some(new)) = (file.old_path.as_deref(), file.new_path.as_deref())
        && old != new
    {
        return Cow::Owned(format!("{old} -> {new}"));
    }
    Cow::Borrowed(file.display_path().unwrap_or("<unknown>"))
}

fn write_diff_file_header(out: &mut String, file: &DiffFile) {
    let _ = writeln!(
        out,
        "### File: {} ({}, +{}/-{})",
        format_diff_file_path(file),
        file_status_label(file.status),
        file.additions,
        file.deletions
    );
}

fn shell_quote(arg: &str) -> String {
    let mut out = String::with_capacity(arg.len().saturating_add(2));
    out.push('\'');
    for ch in arg.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn format_hunk_header(hunk: &DiffHunk) -> String {
    format!(
        "@@ -{},{} +{},{} @@\n",
        hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count
    )
}

fn render_diff_file_capped(
    file: &DiffFile,
    max_bytes: usize,
    base_ref: &str,
    head_ref: &str,
) -> Option<String> {
    let path = file.display_path().unwrap_or("<unknown>");
    let mut block = String::new();
    write_diff_file_header(&mut block, file);
    let header_len = block.len();
    if header_len > max_bytes {
        return None;
    }

    let range = shell_quote(&format!("{base_ref}...{head_ref}"));
    if file.hunks.is_empty() && (file.additions > 0 || file.deletions > 0) {
        let note = format!(
            "... [hunks omitted; inspect via git diff {range} -- {}]\n",
            shell_quote(path)
        );
        if block.len().saturating_add(note.len()) > max_bytes {
            return None;
        }
        block.push_str(&note);
        return Some(block);
    }

    let mut truncated = false;
    'hunks: for h in &file.hunks {
        let hunk_header = format_hunk_header(h);
        if block.len().saturating_add(hunk_header.len()) > max_bytes {
            truncated = true;
            break;
        }
        block.push_str(&hunk_header);
        for line in &h.lines {
            let marker = diff_line_marker(line.kind);
            let line_bytes = 1usize.saturating_add(line.content.len()).saturating_add(1);
            if block.len().saturating_add(line_bytes) > max_bytes {
                truncated = true;
                break 'hunks;
            }
            block.push(marker);
            block.push_str(&line.content);
            block.push('\n');
        }
    }

    if !truncated {
        return Some(block);
    }

    let trailer = format!(
        "... [truncated; inspect full file diff via git diff {range} -- {}]\n",
        shell_quote(path)
    );
    let content_limit = max_bytes.checked_sub(trailer.len())?;
    let cut = block
        .as_bytes()
        .get(..content_limit.min(block.len()))
        .and_then(|slice| slice.iter().rposition(|&b| b == b'\n'))
        .map(|pos| pos.saturating_add(1))?;
    if cut <= header_len {
        return None;
    }
    block.truncate(cut);
    while let Some(trimmed) = block.get(header_len..).and_then(|body| {
        let without_nl = body.strip_suffix('\n')?;
        let last_line_start = without_nl
            .rfind('\n')
            .map_or(0, |idx| idx.saturating_add(1));
        let last_line = without_nl.get(last_line_start..)?;
        last_line
            .starts_with("@@ ")
            .then_some(header_len.saturating_add(last_line_start))
    }) {
        block.truncate(trimmed);
    }
    if block.len() <= header_len {
        return None;
    }
    block.push_str(&trailer);
    Some(block)
}

fn write_diff_file(out: &mut String, file: &DiffFile, base_ref: &str, head_ref: &str) {
    write_diff_file_header(out, file);
    if file.hunks.is_empty() && (file.additions > 0 || file.deletions > 0) {
        let path = file.display_path().unwrap_or("<unknown>");
        let range = shell_quote(&format!("{base_ref}...{head_ref}"));
        let _ = writeln!(
            out,
            "... [hunks omitted; inspect via git diff {range} -- {}]",
            shell_quote(path)
        );
        return;
    }
    for h in &file.hunks {
        out.push_str(&format_hunk_header(h));
        for line in &h.lines {
            let marker = diff_line_marker(line.kind);
            let _ = writeln!(out, "{marker}{}", line.content);
        }
    }
}

fn min_diff_file_bytes(file: &DiffFile) -> usize {
    file.hunks
        .iter()
        .flat_map(|h| h.lines.iter())
        .fold(0usize, |acc, line| {
            acc.saturating_add(line.content.len()).saturating_add(2)
        })
}

fn estimated_diff_file_bytes(file: &DiffFile) -> usize {
    let path_len = file.display_path().map_or(9, str::len);
    let header_est = path_len.saturating_add(36);
    let hunk_est = file.hunks.len().saturating_mul(24);
    min_diff_file_bytes(file)
        .saturating_add(header_est)
        .saturating_add(hunk_est)
}

fn diff_file_tier(file: &DiffFile) -> u8 {
    let path = file.display_path().unwrap_or("");
    let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
    let ext = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let ext_str = ext.as_deref().unwrap_or("");
    let lower_path = path.to_ascii_lowercase();
    let lower_name = name.to_ascii_lowercase();

    let is_tier3 = dir.split('/').any(|s| {
        s.eq_ignore_ascii_case("vendor")
            || s.eq_ignore_ascii_case("node_modules")
            || s.eq_ignore_ascii_case("generated")
            || s.eq_ignore_ascii_case("__generated__")
            || s.eq_ignore_ascii_case("dist")
            || s.eq_ignore_ascii_case("target")
            || s.eq_ignore_ascii_case(".next")
    }) || matches!(
        ext_str,
        "svg"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "ico"
            | "pdf"
            | "woff"
            | "woff2"
            | "ttf"
            | "otf"
            | "eot"
            | "mp4"
            | "mp3"
            | "wav"
            | "zip"
            | "tar"
            | "gz"
            | "wasm"
            | "csv"
    ) || is_lockfile(path)
        || lower_name.contains(".min.")
        || lower_name.ends_with(".pb.go")
        || lower_name.ends_with(".gen.go")
        || lower_name.ends_with(".generated.ts");
    if is_tier3 {
        return 3;
    }

    let is_tier2 = dir.split('/').any(|s| {
        s.eq_ignore_ascii_case("test")
            || s.eq_ignore_ascii_case("tests")
            || s.eq_ignore_ascii_case("__tests__")
            || s.eq_ignore_ascii_case("__snapshots__")
            || s.eq_ignore_ascii_case("fixtures")
            || s.eq_ignore_ascii_case("testdata")
            || s.eq_ignore_ascii_case("snapshots")
    }) || lower_name.starts_with("test_")
        || ext_str == "snap"
        || lower_name.contains(".test.")
        || lower_name.contains(".spec.")
        || lower_name.contains("_test.");
    if is_tier2 {
        return 2;
    }

    let is_tier0_config = lower_path.starts_with(".github/workflows/")
        || lower_path.contains("/.github/workflows/")
        || ext_str == "sql"
        || lower_name == "dockerfile"
        || lower_name.starts_with("dockerfile.")
        || lower_name.ends_with(".dockerfile");
    if is_tier0_config {
        return 0;
    }

    let is_tier1 = dir.split('/').any(|s| s.eq_ignore_ascii_case("docs"))
        || matches!(
            ext_str,
            "md" | "txt" | "rst" | "json" | "yaml" | "yml" | "toml" | "ini" | "cfg"
        );
    u8::from(is_tier1)
}

const fn file_status_label(status: FileStatus) -> &'static str {
    match status {
        FileStatus::Added => "added",
        FileStatus::Modified => "modified",
        FileStatus::Deleted => "deleted",
        FileStatus::Renamed => "renamed",
    }
}

#[cfg(test)]
mod tests {
    use triage_git::artifacts::ChangedFileEntry;
    use triage_git::diff::{DiffHunk, DiffLine, ParsedDiff, parse_unified_diff};
    use triage_git::domain::LinkedDoc;
    use triage_llm::prefix::{build_shared_prefix, extend_prefix};

    use super::*;

    fn sample_artifacts() -> (DiffArtifact, ChangedFilesArtifact, DocsBundleArtifact) {
        let raw_diff = "\
diff --git a/src/service.py b/src/service.py
--- a/src/service.py
+++ a/src/service.py
@@ -42,2 +42,3 @@
 def load():
-    return None
+    return {}
+    # note
@@ -210,1 +211,1 @@
-TIMEOUT = 5
+TIMEOUT = 10
diff --git a/src/removed.py b/src/removed.py
--- a/src/removed.py
+++ /dev/null
@@ -1,2 +0,0 @@
-old = 1
-legacy = 2
";
        let diff = DiffArtifact {
            base_ref: "main".to_owned(),
            head_ref: "feat/timeout".to_owned(),
            diff: parse_unified_diff(raw_diff),
        };
        let changed_files = ChangedFilesArtifact {
            files: vec![
                ChangedFileEntry {
                    path: "src/service.py".to_owned(),
                    status: FileStatus::Modified,
                    additions: 3,
                    deletions: 2,
                },
                ChangedFileEntry {
                    path: "src/removed.py".to_owned(),
                    status: FileStatus::Deleted,
                    additions: 0,
                    deletions: 2,
                },
            ],
        };
        let docs = DocsBundleArtifact {
            docs: vec![
                LinkedDoc {
                    id: "pr-description".to_owned(),
                    title: "Update timeout".to_owned(),
                    source: "pull-request".to_owned(),
                    content: "# Update timeout\n\nKeep service timeouts bounded.".to_owned(),
                },
                LinkedDoc {
                    id: "ADR-014".to_owned(),
                    title: "Service timeouts".to_owned(),
                    source: "linear".to_owned(),
                    content: "Timeouts must remain bounded.".to_owned(),
                },
            ],
        };
        (diff, changed_files, docs)
    }

    #[test]
    fn resource_map_lists_dynamic_l2_sections_and_preserves_nested_kv_prefix()
    -> Result<(), Box<dyn std::error::Error>> {
        let (diff, changed_files, docs) = sample_artifacts();

        let extra_sections = vec![
            (
                "Dependency Deltas".to_owned(),
                "| cargo | serde | 1.0 |\n".to_owned(),
            ),
            ("Blank Plugin".to_owned(), "   \n ".to_owned()),
            (
                "Code Graph".to_owned(),
                "Languages loaded: python\n".to_owned(),
            ),
        ];

        let lean_sections = render_lean_sections(&diff, &changed_files, &extra_sections);
        let lean_a = build_shared_prefix("Base system prompt.", &lean_sections);
        let lean_b = build_shared_prefix("Base system prompt.", &lean_sections);
        assert_eq!(lean_a, lean_b);

        let map_pos = lean_a
            .find("## Workspace Resource Map")
            .ok_or("missing resource map")?;
        let files_pos = lean_a
            .find("## Changed Files")
            .ok_or("missing changed files")?;
        assert!(map_pos < files_pos);
        assert!(lean_a.contains("at `feat/timeout` compared against `main`"));
        assert!(lean_a.contains("- Changed files: 2\n"));
        assert!(lean_a.contains(
            "- Deterministic sections below: Changed Files, Unified Diff, Dependency Deltas, Code Graph\n"
        ));
        assert!(!lean_a.contains("Blank Plugin"));
        assert!(lean_a.contains("- [modified] src/service.py (+3/-2) [hunks: L42-44, L211]\n"));
        assert!(lean_a.contains("- [deleted] src/removed.py (+0/-2)\n"));

        let full_sections = render_full_sections(&docs);
        let full = extend_prefix(&lean_a, &full_sections);
        assert!(full.starts_with(&lean_a));
        assert_eq!(full.as_bytes().get(..lean_a.len()), Some(lean_a.as_bytes()));
        assert!(full.contains(
            "## Pull Request Text (the author's claim)\n### pr-description: Update timeout (source: pull-request)\n# Update timeout\n"
        ));
        assert!(full.contains(
            "## Linked Context Documents\n### ADR-014: Service timeouts (source: linear)\nTimeouts must remain bounded."
        ));

        let empty_full = extend_prefix(
            &lean_a,
            &render_full_sections(&DocsBundleArtifact::default()),
        );
        assert_eq!(empty_full, lean_a);
        Ok(())
    }

    #[test]
    fn small_diff_renders_verbatim_without_omission_banner() {
        let (diff, _, _) = sample_artifacts();
        let rendered = render_diff_body(&diff);
        let expected = "\
### File: a/src/service.py (modified, +3/-2)
@@ -42,2 +42,3 @@
 def load():
-    return None
+    return {}
+    # note
@@ -210,1 +211,1 @@
-TIMEOUT = 5
+TIMEOUT = 10

### File: src/removed.py (deleted, +0/-2)
@@ -1,2 +0,0 @@
-old = 1
-legacy = 2
";
        assert_eq!(rendered, expected);
        assert!(!rendered.contains("### Omitted Diffs"));
    }

    fn deleted_diff_file(path: String, line_count: u32, payload: &str) -> DiffFile {
        let lines = (1..=line_count)
            .map(|n| DiffLine {
                kind: DiffLineKind::Deleted,
                old_line: Some(n),
                new_line: None,
                content: format!("{payload}_{n:04}"),
            })
            .collect();
        DiffFile {
            old_path: Some(path),
            new_path: None,
            status: FileStatus::Deleted,
            additions: 0,
            deletions: line_count,
            hunks: vec![DiffHunk {
                old_start: 1,
                old_count: line_count,
                new_start: 0,
                new_count: 0,
                lines,
            }],
        }
    }

    #[test]
    fn oversized_diff_prioritizes_source_hunks_and_bounds_omitted_summary() {
        let mut files = vec![deleted_diff_file(
            "vendor/big_bundle.go".to_owned(),
            4_000,
            &"x".repeat(64),
        )];
        let vendor_line = "v".repeat(64);
        for idx in 0..280_u32 {
            files.push(deleted_diff_file(
                format!("vendor/pkg/mod_{idx:03}.go"),
                60,
                &vendor_line,
            ));
        }
        files.extend(
            parse_unified_diff(
                "\
diff --git a/tests/app_test.rs b/tests/app_test.rs
--- a/tests/app_test.rs
+++ b/tests/app_test.rs
@@ -1,1 +1,2 @@
 fn check() {}
+assert!(bounded());
diff --git a/src/app.rs b/src/app.rs
--- a/src/app.rs
+++ b/src/app.rs
@@ -10,1 +10,1 @@
-let bounded = false;
+let bounded = true;
",
            )
            .files,
        );

        let diff = DiffArtifact {
            base_ref: "main".to_owned(),
            head_ref: "feat/drop-vendor".to_owned(),
            diff: ParsedDiff { files },
        };
        let rendered = render_diff_body(&diff);

        assert!(rendered.contains("### File: src/app.rs (modified, +1/-1)\n"));
        assert!(rendered.contains("+let bounded = true;\n"));
        assert!(rendered.contains("### File: tests/app_test.rs (modified, +1/-0)\n"));
        assert!(!rendered.contains("### File: vendor/big_bundle.go"));
        assert!(rendered.contains(
            "### Omitted Diffs (inspect via git diff 'main...feat/drop-vendor' -- <path>)\n"
        ));
        assert!(rendered.contains("- vendor/pkg/mod_"));
        assert!(rendered.contains("more files; run git diff --stat 'main...feat/drop-vendor'\n"));
        assert!(rendered.len() <= MAX_INLINED_DIFF_BYTES + 32 * 1024);
    }

    fn added_diff_file(path: String, line_count: u32, payload: &str) -> DiffFile {
        let lines = (1..=line_count)
            .map(|n| DiffLine {
                kind: DiffLineKind::Added,
                old_line: None,
                new_line: Some(n),
                content: format!("{payload}_{n:04}"),
            })
            .collect();
        DiffFile {
            old_path: None,
            new_path: Some(path),
            status: FileStatus::Added,
            additions: line_count,
            deletions: 0,
            hunks: vec![DiffHunk {
                old_start: 0,
                old_count: 0,
                new_start: 1,
                new_count: line_count,
                lines,
            }],
        }
    }

    #[test]
    fn oversized_tier0_inlines_small_files_first_and_caps_giant_files_fairly() {
        let wide_line = "c".repeat(120);
        let mut files = vec![
            added_diff_file("docs/guide.md".to_owned(), 20, "doc_line"),
            added_diff_file("src/small_helper.rs".to_owned(), 10, "small"),
            added_diff_file("src/core_engine.rs".to_owned(), 1_600, &wide_line),
            added_diff_file(".github/workflows/ci.yml".to_owned(), 30, "step"),
            added_diff_file("db/migrations/001_init.sql".to_owned(), 30, "SELECT 1"),
            added_diff_file("Dockerfile".to_owned(), 20, "RUN true"),
        ];
        // Add several giant Tier 0 files that together exceed MAX_INLINED_DIFF_BYTES so only
        // small-first ordering guarantees tiny production fixes stay inlined in full.
        for idx in 0..8_u32 {
            files.push(added_diff_file(
                format!("src/giant_{idx:02}.rs"),
                800,
                &wide_line,
            ));
        }

        let diff = DiffArtifact {
            base_ref: "origin/main".to_owned(),
            head_ref: "feat/big-pr".to_owned(),
            diff: ParsedDiff { files },
        };
        let rendered = render_diff_body(&diff);

        // Small Tier 0 files and priority configs are ALWAYS inlined in full before huge files consume budget.
        assert!(rendered.contains("### File: src/small_helper.rs (added, +10/-0)\n"));
        assert!(rendered.contains("+small_0010\n"));
        assert!(rendered.contains("### File: .github/workflows/ci.yml"));
        assert!(rendered.contains("### File: db/migrations/001_init.sql"));
        assert!(rendered.contains("### File: Dockerfile"));
        // Huge Tier 0 files are truncated or omitted rather than evicting small production fixes.
        assert!(
            rendered.contains("... [truncated; inspect full file diff via git diff")
                || rendered.contains("### Omitted Diffs")
        );
        assert!(rendered.len() <= MAX_INLINED_DIFF_BYTES + 16 * 1024);
    }

    #[test]
    fn diff_file_tier_assigns_four_tiers_and_keeps_priority_configs_in_tier0() {
        let tier = |path: &str, status: FileStatus| {
            diff_file_tier(&DiffFile {
                old_path: (status == FileStatus::Deleted).then(|| path.to_owned()),
                new_path: (status != FileStatus::Deleted).then(|| path.to_owned()),
                status,
                additions: 1,
                deletions: 0,
                hunks: Vec::new(),
            })
        };

        assert_eq!(tier("src/service.rs", FileStatus::Modified), 0);
        assert_eq!(tier("build/release.ts", FileStatus::Modified), 0);
        assert_eq!(
            tier(".github/workflows/release.yml", FileStatus::Modified),
            0
        );
        assert_eq!(tier("migrations/001.sql", FileStatus::Added), 0);
        assert_eq!(tier("Dockerfile.prod", FileStatus::Modified), 0);

        assert_eq!(tier("README.md", FileStatus::Modified), 1);
        assert_eq!(tier("docs/architecture.md", FileStatus::Modified), 1);
        assert_eq!(tier("package.json", FileStatus::Modified), 1);
        assert_eq!(tier("Cargo.toml", FileStatus::Modified), 1);

        assert_eq!(tier("src/service.test.ts", FileStatus::Modified), 2);
        assert_eq!(tier("tests/integration.rs", FileStatus::Modified), 2);
        assert_eq!(tier("fixtures/sample.json", FileStatus::Added), 2);
        // Deleted production code stays in Tier 0 and deleted docs stay in Tier 1.
        assert_eq!(tier("src/old_file.rs", FileStatus::Deleted), 0);
        assert_eq!(tier("docs/old.md", FileStatus::Deleted), 1);
        assert_eq!(tier("tests/old_test.rs", FileStatus::Deleted), 2);

        assert_eq!(tier("Cargo.lock", FileStatus::Modified), 3);
        assert_eq!(tier("package-lock.json", FileStatus::Modified), 3);
        assert_eq!(tier("bun.lock", FileStatus::Modified), 3);
        assert_eq!(tier("web/pnpm-lock.yaml", FileStatus::Modified), 3);
        assert_eq!(tier("go.sum", FileStatus::Modified), 3);
        assert_ne!(tier("wp/block.json", FileStatus::Modified), 3);
        assert_eq!(tier("dist/bundle.js", FileStatus::Added), 3);
        assert_eq!(tier("target/debug/app.rs", FileStatus::Added), 3);
        assert_eq!(tier(".next/server/app.js", FileStatus::Added), 3);
        assert_eq!(tier("__generated__/schema.ts", FileStatus::Added), 3);
        assert_eq!(tier("assets/logo.svg", FileStatus::Added), 3);
        assert_eq!(tier("data/export.csv", FileStatus::Added), 3);
        assert_eq!(shell_quote("src/a b's.rs"), "'src/a b'\\''s.rs'");
    }

    #[test]
    fn render_diff_file_capped_strips_trailing_bare_hunk_header_before_trailer()
    -> Result<(), Box<dyn std::error::Error>> {
        let parsed = parse_unified_diff(
            "\
diff --git a/src/service.rs b/src/service.rs
--- a/src/service.rs
+++ b/src/service.rs
@@ -1,1 +1,1 @@
-let a = 1;
+let a = 2;
@@ -50,1 +50,1 @@
-let very_long_removed_symbol_name_that_forces_truncation = 1000;
+let very_long_added_symbol_name_that_forces_truncation = 2000;
",
        );
        let file = parsed.files.first().ok_or("missing parsed diff file")?;
        let trailer = "... [truncated; inspect full file diff via git diff 'main...head' -- 'src/service.rs']\n";
        let prefix_with_bare_hunk = "\
### File: src/service.rs (modified, +2/-2)
@@ -1,1 +1,1 @@
-let a = 1;
+let a = 2;
@@ -50,1 +50,1 @@
";
        let max_bytes = prefix_with_bare_hunk.len() + trailer.len() + 5;
        let rendered = render_diff_file_capped(file, max_bytes, "main", "head")
            .ok_or("capped diff should render first hunk")?;

        assert!(rendered.contains("+let a = 2;\n"));
        assert!(!rendered.contains("@@ -50,1 +50,1 @@"));
        assert!(rendered.ends_with(trailer));
        Ok(())
    }

    #[test]
    fn changed_files_caps_at_120_renders_renames_and_empty_hunk_fallback_hint() {
        let mut entries = Vec::new();
        let mut diff_files = Vec::new();
        entries.push(ChangedFileEntry {
            path: "src/new_name.rs".to_owned(),
            status: FileStatus::Renamed,
            additions: 5,
            deletions: 2,
        });
        diff_files.push(DiffFile {
            old_path: Some("src/old_name.rs".to_owned()),
            new_path: Some("src/new_name.rs".to_owned()),
            status: FileStatus::Renamed,
            additions: 5,
            deletions: 2,
            hunks: Vec::new(),
        });
        for idx in 1..125_usize {
            let path = format!("src/f{idx:03}.rs");
            entries.push(ChangedFileEntry {
                path: path.clone(),
                status: FileStatus::Modified,
                additions: 1,
                deletions: 0,
            });
            diff_files.push(DiffFile {
                old_path: Some(path.clone()),
                new_path: Some(path),
                status: FileStatus::Modified,
                additions: 1,
                deletions: 0,
                hunks: Vec::new(),
            });
        }
        let changed = ChangedFilesArtifact { files: entries };
        let diff = DiffArtifact {
            base_ref: "origin/main".to_owned(),
            head_ref: "feat/huge".to_owned(),
            diff: ParsedDiff { files: diff_files },
        };

        let files_body = render_changed_files_body(&changed, &diff);
        // Every file is in the map, and the file with the most changed lines leads its area.
        assert_eq!(files_body.lines().count(), 125 + 2);
        assert!(files_body.contains(
            "### src (125 files, +129/-2)\n- [renamed] src/old_name.rs -> src/new_name.rs (+5/-2)"
        ));

        let diff_body = render_diff_body(&diff);
        assert!(
            diff_body.contains("### File: src/old_name.rs -> src/new_name.rs (renamed, +5/-2)")
        );
        assert!(diff_body.contains(
            "... [hunks omitted; inspect via git diff 'origin/main...feat/huge' -- 'src/new_name.rs']"
        ));
    }
}
