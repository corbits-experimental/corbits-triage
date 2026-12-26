//! Panic-free unified diff parser.

use serde::{Deserialize, Serialize};

/// File-level change status extracted from a unified diff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FileStatus {
    Added,
    Modified,
    Deleted,
    Renamed,
}

/// Kind of line inside a unified diff hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiffLineKind {
    Context,
    Added,
    Deleted,
}

/// Single line inside a [`DiffHunk`] with 1-based line coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub old_line: Option<u32>,
    pub new_line: Option<u32>,
    pub content: String,
}

/// Contiguous unified diff hunk (`@@ -old_start,old_count +new_start,new_count @@`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    pub old_start: u32,
    pub old_count: u32,
    pub new_start: u32,
    pub new_count: u32,
    pub lines: Vec<DiffLine>,
}

impl DiffHunk {
    /// Returns the inclusive 1-based new-file line range covered by this hunk,
    /// or `None` when `new_start == 0` or `new_count == 0`.
    #[must_use]
    pub const fn new_line_range(&self) -> Option<(u32, u32)> {
        if self.new_start == 0 || self.new_count == 0 {
            return None;
        }
        Some((
            self.new_start,
            self.new_start
                .saturating_add(self.new_count.saturating_sub(1)),
        ))
    }
}

/// Parsed diff entry for a single changed file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffFile {
    pub old_path: Option<String>,
    pub new_path: Option<String>,
    pub status: FileStatus,
    pub hunks: Vec<DiffHunk>,
    pub additions: u32,
    pub deletions: u32,
}

impl DiffFile {
    /// Returns the preferred display path (`new_path`, falling back to `old_path`).
    #[must_use]
    pub fn display_path(&self) -> Option<&str> {
        self.new_path.as_deref().or(self.old_path.as_deref())
    }
}

/// Strongly typed representation of a parsed unified diff.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDiff {
    pub files: Vec<DiffFile>,
}

struct ActiveHunk {
    hunk: DiffHunk,
    cur_old: u32,
    cur_new: u32,
    rem_old: u32,
    rem_new: u32,
}

impl ActiveHunk {
    fn new(old_start: u32, old_count: u32, new_start: u32, new_count: u32) -> Self {
        Self {
            hunk: DiffHunk {
                old_start,
                old_count,
                new_start,
                new_count,
                lines: Vec::new(),
            },
            cur_old: if old_count > 0 {
                old_start.max(1)
            } else {
                old_start
            },
            cur_new: if new_count > 0 {
                new_start.max(1)
            } else {
                new_start
            },
            rem_old: old_count,
            rem_new: new_count,
        }
    }

    const fn is_open(&self) -> bool {
        self.rem_old > 0 || self.rem_new > 0
    }

    fn push_context(&mut self, content: &str) {
        self.hunk.lines.push(DiffLine {
            kind: DiffLineKind::Context,
            old_line: Some(self.cur_old),
            new_line: Some(self.cur_new),
            content: content.to_owned(),
        });
        self.cur_old = self.cur_old.saturating_add(1);
        self.cur_new = self.cur_new.saturating_add(1);
        self.rem_old = self.rem_old.saturating_sub(1);
        self.rem_new = self.rem_new.saturating_sub(1);
    }

    fn push_line(&mut self, line: &str, file: &mut DiffFile) -> bool {
        if line.starts_with("\\ ") {
            return true;
        }
        if let Some(content) = line.strip_prefix('+')
            && self.rem_new > 0
        {
            self.hunk.lines.push(DiffLine {
                kind: DiffLineKind::Added,
                old_line: None,
                new_line: Some(self.cur_new),
                content: content.to_owned(),
            });
            self.cur_new = self.cur_new.saturating_add(1);
            self.rem_new = self.rem_new.saturating_sub(1);
            file.additions = file.additions.saturating_add(1);
            return true;
        }
        if let Some(content) = line.strip_prefix('-')
            && self.rem_old > 0
        {
            self.hunk.lines.push(DiffLine {
                kind: DiffLineKind::Deleted,
                old_line: Some(self.cur_old),
                new_line: None,
                content: content.to_owned(),
            });
            self.cur_old = self.cur_old.saturating_add(1);
            self.rem_old = self.rem_old.saturating_sub(1);
            file.deletions = file.deletions.saturating_add(1);
            return true;
        }
        if self.rem_old > 0 && self.rem_new > 0 {
            if let Some(content) = line.strip_prefix(' ') {
                self.push_context(content);
                return true;
            }
            if line.is_empty() {
                self.push_context("");
                return true;
            }
        }
        false
    }
}

const fn empty_diff_file() -> DiffFile {
    DiffFile {
        old_path: None,
        new_path: None,
        status: FileStatus::Modified,
        hunks: Vec::new(),
        additions: 0,
        deletions: 0,
    }
}

fn unquote_diff_path(raw: &str) -> Option<String> {
    let inner = raw.strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') | None => out.push('\\'),
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

fn strip_diff_path(raw: &str, prefix: &str) -> Option<String> {
    let trimmed = raw.split('\t').next().unwrap_or(raw).trim();
    if trimmed == "/dev/null" {
        return None;
    }
    let unquoted = unquote_diff_path(trimmed);
    let candidate = unquoted.as_deref().unwrap_or(trimmed);
    let cleaned = candidate.strip_prefix(prefix).unwrap_or(candidate);
    (!cleaned.is_empty()).then(|| cleaned.to_owned())
}

fn split_quoted_token(s: &str) -> Option<(&str, &str)> {
    let inner = s.strip_prefix('"')?;
    let mut escaped = false;
    for (idx, ch) in inner.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some((
                s.get(..idx.checked_add(2)?)?,
                inner.get(idx.checked_add(1)?..)?,
            ));
        }
    }
    None
}

fn split_git_header_tokens(rest: &str) -> Option<(&str, &str)> {
    if rest.starts_with('"') {
        let (left, after) = split_quoted_token(rest)?;
        return Some((left, after.strip_prefix(' ')?));
    }
    if let Some(pos) = rest.find(" \"b/") {
        return Some((rest.get(..pos)?, rest.get(pos.checked_add(1)?..)?));
    }
    let mut first_split = None;
    for (pos, _) in rest.match_indices(" b/") {
        let (Some(left), Some(right)) = (rest.get(..pos), rest.get(pos.checked_add(1)?..)) else {
            continue;
        };
        if first_split.is_none() {
            first_split = Some((left, right));
        }
        if left.strip_prefix("a/") == right.strip_prefix("b/") {
            return Some((left, right));
        }
    }
    first_split
}

fn parse_range(spec: &str) -> Option<(u32, u32)> {
    match spec.split_once(',') {
        Some((start, count)) => Some((start.parse().ok()?, count.parse().ok()?)),
        None => Some((spec.parse().ok()?, 1)),
    }
}

fn parse_hunk_header(line: &str) -> Option<(u32, u32, u32, u32)> {
    let (ranges, _) = line.strip_prefix("@@ -")?.split_once(" @@")?;
    let (old_spec, new_spec) = ranges.split_once(" +")?;
    let (old_start, old_count) = parse_range(old_spec)?;
    let (new_start, new_count) = parse_range(new_spec)?;
    Some((old_start, old_count, new_start, new_count))
}

fn flush_hunk(active_hunk: &mut Option<ActiveHunk>, current_file: &mut Option<DiffFile>) {
    if let (Some(hunk), Some(file)) = (active_hunk.take(), current_file.as_mut()) {
        file.hunks.push(hunk.hunk);
    }
}

fn flush_file(
    active_hunk: &mut Option<ActiveHunk>,
    current_file: &mut Option<DiffFile>,
    files: &mut Vec<DiffFile>,
) {
    flush_hunk(active_hunk, current_file);
    if let Some(file) = current_file.take() {
        files.push(file);
    }
}

/// Parses a `git diff` or standard unified diff string into a [`ParsedDiff`].
#[must_use]
pub fn parse_unified_diff(raw: &str) -> ParsedDiff {
    let mut files = Vec::new();
    let mut current_file: Option<DiffFile> = None;
    let mut active_hunk: Option<ActiveHunk> = None;

    for line in raw.lines() {
        if let Some(hunk) = active_hunk.as_mut()
            && hunk.is_open()
            && let Some(file) = current_file.as_mut()
            && hunk.push_line(line, file)
        {
            continue;
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_file(&mut active_hunk, &mut current_file, &mut files);
            let mut file = empty_diff_file();
            if let Some((left, right)) = split_git_header_tokens(rest) {
                file.old_path = strip_diff_path(left, "a/");
                file.new_path = strip_diff_path(right, "b/");
            }
            current_file = Some(file);
        } else if let Some((os, oc, ns, nc)) = parse_hunk_header(line) {
            flush_hunk(&mut active_hunk, &mut current_file);
            if current_file.is_none() {
                current_file = Some(empty_diff_file());
            }
            active_hunk = Some(ActiveHunk::new(os, oc, ns, nc));
        } else if let Some(rest) = line.strip_prefix("--- ") {
            if active_hunk.is_some() || current_file.as_ref().is_none_or(|f| !f.hunks.is_empty()) {
                flush_file(&mut active_hunk, &mut current_file, &mut files);
                current_file = Some(empty_diff_file());
            }
            if let Some(file) = current_file.as_mut() {
                file.old_path = strip_diff_path(rest, "a/");
                if file.old_path.is_none() {
                    file.status = FileStatus::Added;
                }
            }
        } else if let Some(rest) = line.strip_prefix("+++ ") {
            if let Some(file) = current_file.as_mut() {
                file.new_path = strip_diff_path(rest, "b/");
                if file.new_path.is_none() {
                    file.status = FileStatus::Deleted;
                }
            }
        } else if let Some(file) = current_file.as_mut() {
            if line.starts_with("new file mode ") {
                file.status = FileStatus::Added;
                file.old_path = None;
            } else if line.starts_with("deleted file mode ") {
                file.status = FileStatus::Deleted;
                file.new_path = None;
            } else if let Some(from) = line.strip_prefix("rename from ") {
                file.status = FileStatus::Renamed;
                file.old_path = strip_diff_path(from, "");
            } else if let Some(to) = line.strip_prefix("rename to ") {
                file.status = FileStatus::Renamed;
                file.new_path = strip_diff_path(to, "");
            }
        }
    }

    flush_file(&mut active_hunk, &mut current_file, &mut files);
    ParsedDiff { files }
}

/// True for a lock file, which a package manager writes at each dependency change.
#[must_use]
pub fn is_lockfile(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    name == "go.sum"
        || [
            ".lock",
            ".lockb",
            "-lock.json",
            ".lock.json",
            "-lock.yaml",
            ".lock.hcl",
        ]
        .iter()
        .any(|end| name.ends_with(end))
}

/// True for a path that holds tests, fixtures or snapshots, by its folders or its file name.
#[must_use]
pub fn is_test_path(path: &str) -> bool {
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
