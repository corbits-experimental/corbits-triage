//! L2 Gather plugin extracting deterministic dependency changes from PR diffs.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use semver::VersionReq;
use serde::{Deserialize, Serialize};
use triage_git::CodePrDomain;
#[cfg(feature = "native")]
use triage_git::diff::parse_unified_diff;
use triage_git::diff::{DiffFile, DiffLineKind, ParsedDiff};
#[cfg(feature = "native")]
use triage_git::git::{GitError, git_diff_bounded_paths, git_resolve_diff_base, git_rev_parse};
use triage_proto::PluginPack;
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience, ContextSection,
};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

/// Default upper bound on captured manifest `git diff` bytes (32 MiB).
pub const DEFAULT_MAX_DIFF_BYTES: usize = 32 * 1024 * 1024;
pub const PLUGIN_ID: &str = "triage.dep_delta";
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(feature = "native")]
const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-dep-delta:gather:v2";
#[cfg(feature = "native")]
const MANIFEST_PATHSPECS: &[&str] = &[
    "*package.json",
    "*Cargo.toml",
    "*pyproject.toml",
    "*requirements*.txt",
    "*go.mod",
    "*Gemfile",
    "*pom.xml",
];
const NPM_IGNORED: &str = "author description engines license main module name node npm packageManager pnpm private type types version yarn";
const TOML_IGNORED: &str = "build-backend debug description edition homepage level license license-file lto name opt-level panic path priority publish readme repository requires-python resolver rust-version strip unsafe_code version";
const VERSION_PREFIXES: &str = "catalog: file: git+ github: link: npm: workspace:";

/// Classification of a single dependency manifest change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DepChangeKind {
    Added,
    Removed,
    Updated,
}

impl DepChangeKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Added => "added",
            Self::Removed => "removed",
            Self::Updated => "updated",
        }
    }
}

/// Single deterministic dependency change extracted from a manifest diff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepChange {
    pub ecosystem: String,
    pub manifest_path: String,
    pub name: String,
    pub old_version: Option<String>,
    pub new_version: Option<String>,
    pub kind: DepChangeKind,
    pub major_bump: bool,
}

/// Lean dependency-delta artifact (`triage.dep_delta/git.dep_delta`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepDeltaArtifact {
    pub changes: Vec<DepChange>,
}

impl DepDeltaArtifact {
    /// Renders this dependency delta as a clean markdown table.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        if self.changes.is_empty() {
            return "No dependency changes detected.".to_owned();
        }
        format!("## Dependency Changes\n\n{}", self.render_markdown_body())
    }

    fn render_markdown_body(&self) -> String {
        let mut out = String::from(
            "| Ecosystem | Manifest | Package | Change | Old | New | Major |\n\
             | --- | --- | --- | --- | --- | --- | --- |",
        );
        for c in &self.changes {
            let _ = write!(
                out,
                "\n| {} | {} | {} | {} | {} | {} | {} |",
                sanitize_md(&c.ecosystem),
                sanitize_md(&c.manifest_path),
                sanitize_md(&c.name),
                c.kind.as_str(),
                sanitize_md(c.old_version.as_deref().unwrap_or("-")),
                sanitize_md(c.new_version.as_deref().unwrap_or("-")),
                if c.major_bump { "yes" } else { "no" },
            );
        }
        out
    }
}

impl ArtifactSpec for DepDeltaArtifact {
    const PLUGIN: &'static str = PLUGIN_ID;
    const NAME: &'static str = "git.dep_delta";
    const SCHEMA: &'static str = "triage.dep_delta.v1";
    const AUDIENCE: Audience = Audience::Lean;
}
const _: [(); 1] = [(); DepDeltaArtifact::IS_VALID as usize];

/// Stage 2 [`GatherPlugin`] computing [`DepDeltaArtifact`] directly from `git diff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepDeltaGatherer {
    plugin_id: PluginId,
    version: PluginVersion,
    max_changes: Option<usize>,
}

impl DepDeltaGatherer {
    /// Creates a validated [`DepDeltaGatherer`] with unlimited defaults.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or package version is invalid.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            max_changes: None,
        })
    }

    #[must_use]
    pub const fn with_max_changes(mut self, max_changes: Option<usize>) -> Self {
        self.max_changes = max_changes;
        self
    }

    #[must_use]
    pub const fn max_changes(&self) -> Option<usize> {
        self.max_changes
    }

    /// Builds the [`ArtifactBatch`] for `diff` without invoking a local `git` subprocess.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if serializing [`DepDeltaArtifact`] fails.
    pub fn gather_from_diff(&self, diff: &ParsedDiff) -> Result<ArtifactBatch, StageError> {
        let mut changes = extract_dep_deltas(diff);
        if let Some(limit) = self.max_changes {
            changes.truncate(limit);
        }
        let artifact = DepDeltaArtifact { changes };
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        if artifact.changes.is_empty() {
            builder.put(&artifact)?;
        } else {
            builder.put_with_section(
                &artifact,
                ContextSection::new("Dependency Deltas", artifact.render_markdown_body()),
            )?;
        }
        Ok(builder.finish())
    }
}

impl GatherPlugin<CodePrDomain> for DepDeltaGatherer {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![DepDeltaArtifact::descriptor()?])
    }

    fn cache_input_hash(&self, meta: &RunMeta<CodePrDomain>) -> Option<ContentHash> {
        #[cfg(feature = "native")]
        {
            let base = git_rev_parse(&meta.review.repo_root, &meta.review.base_ref).ok()?;
            let head = git_rev_parse(&meta.review.repo_root, &meta.review.head_ref).ok()?;
            let diff_base = git_resolve_diff_base(&meta.review.repo_root, &base, &head);
            let lim = self
                .max_changes
                .map(|n| u64::try_from(n).unwrap_or(u64::MAX).to_le_bytes());
            Some(ContentHash::from_parts(&[
                CACHE_INPUT_DOMAIN,
                diff_base.as_bytes(),
                head.as_bytes(),
                lim.as_ref().map_or(b"none".as_slice(), <[u8; 8]>::as_slice),
            ]))
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = meta;
            None
        }
    }

    fn gather(&self, meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        #[cfg(feature = "native")]
        {
            let diff_base = git_resolve_diff_base(
                &meta.review.repo_root,
                &meta.review.base_ref,
                &meta.review.head_ref,
            );
            let parsed = match git_diff_bounded_paths(
                &meta.review.repo_root,
                &diff_base,
                &meta.review.head_ref,
                MANIFEST_PATHSPECS,
                DEFAULT_MAX_DIFF_BYTES,
            ) {
                Ok(raw) => parse_unified_diff(&raw),
                // Expected: oversized manifest diffs degrade to an empty delta instead of aborting Stage 2.
                Err(GitError::OutputLimitExceeded { .. }) => ParsedDiff::default(),
                Err(e) => return Err(StageError::execution("gather", e.to_string())),
            };
            self.gather_from_diff(&parsed)
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = meta;
            Err(StageError::execution(
                "gather",
                "DepDeltaGatherer::gather requires the 'native' feature; use gather_from_diff on wasm32",
            ))
        }
    }
}

/// [`PluginPack`] registering [`DepDeltaGatherer`] onto a [`TriageEngine`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DepDeltaPluginPack {
    max_changes: Option<usize>,
}

impl DepDeltaPluginPack {
    #[must_use]
    pub const fn new() -> Self {
        Self { max_changes: None }
    }

    #[must_use]
    pub const fn with_max_changes(mut self, max_changes: Option<usize>) -> Self {
        self.max_changes = max_changes;
        self
    }
}

impl PluginPack<CodePrDomain> for DepDeltaPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        engine.add_gather_plugin(DepDeltaGatherer::new()?.with_max_changes(self.max_changes));
        Ok(())
    }
}

/// Deterministically scans `diff` hunks across supported dependency manifests.
#[must_use]
pub fn extract_dep_deltas(diff: &ParsedDiff) -> Vec<DepChange> {
    let mut changes = Vec::new();
    for file in &diff.files {
        let Some(path) = file.display_path() else {
            continue;
        };
        let Some((ecosystem, parser)) = detect_manifest(path) else {
            continue;
        };
        let (mut removed, mut added) = (BTreeMap::new(), BTreeMap::new());
        match parser {
            None => scan_pom_file(file, &mut removed, &mut added),
            Some(parse_fn) => {
                for line in file.hunks.iter().flat_map(|h| &h.lines) {
                    let target = match line.kind {
                        DiffLineKind::Deleted => &mut removed,
                        DiffLineKind::Added => &mut added,
                        DiffLineKind::Context => continue,
                    };
                    if let Some((name, ver)) = parse_fn(&line.content) {
                        target.insert(name, ver);
                    }
                }
            }
        }
        let names: BTreeSet<&str> = removed
            .keys()
            .chain(added.keys())
            .map(String::as_str)
            .collect();
        for name in names {
            let (kind, old_version, new_version, major_bump) = match (
                removed.get(name).cloned(),
                added.get(name).cloned(),
            ) {
                (Some(old_v), Some(new_v)) if old_v != new_v => {
                    let major = matches!(
                        (old_v.as_deref().and_then(parse_major), new_v.as_deref().and_then(parse_major)),
                        (Some(o), Some(n)) if n > o
                    );
                    (DepChangeKind::Updated, old_v, new_v, major)
                }
                (None, Some(new_v)) => (DepChangeKind::Added, None, new_v, false),
                (Some(old_v), None) => (DepChangeKind::Removed, old_v, None, false),
                _ => continue,
            };
            changes.push(DepChange {
                ecosystem: ecosystem.to_owned(),
                manifest_path: path.to_owned(),
                name: name.to_owned(),
                old_version,
                new_version,
                kind,
                major_bump,
            });
        }
    }
    changes
}

type LineParser = fn(&str) -> Option<(String, Option<String>)>;

fn detect_manifest(path: &str) -> Option<(&'static str, Option<LineParser>)> {
    match path.rsplit('/').next().unwrap_or(path) {
        "package.json" => Some(("npm", Some(parse_npm_line))),
        "Cargo.toml" => Some(("cargo", Some(parse_toml_dep))),
        "pyproject.toml" => Some(("pip", Some(parse_pyproject_line))),
        "go.mod" => Some(("go", Some(parse_go_mod_line))),
        "Gemfile" => Some(("bundler", Some(parse_gemfile_line))),
        "pom.xml" => Some(("maven", None)),
        other
            if other.starts_with("requirements")
                && Path::new(other)
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("txt")) =>
        {
            Some(("pip", Some(parse_pip_spec)))
        }
        _ => None,
    }
}

fn parse_npm_line(line: &str) -> Option<(String, Option<String>)> {
    let map: BTreeMap<String, String> =
        serde_json::from_str(&format!("{{{}}}", line.trim().trim_end_matches(','))).ok()?;
    let (key, val) = (map.len() == 1).then(|| map.into_iter().next())??;
    (!key.is_empty() && !NPM_IGNORED.split(' ').any(|k| k == key) && looks_like_version(&val))
        .then_some((key, Some(val)))
}

fn parse_toml_dep(line: &str) -> Option<(String, Option<String>)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(['#', '[']) {
        return None;
    }
    let table: toml::Table = toml::from_str(trimmed).ok()?;
    let (key, val) = (table.len() == 1).then(|| table.into_iter().next())??;
    if key.is_empty()
        || key.chars().any(char::is_whitespace)
        || TOML_IGNORED.split(' ').any(|k| k == key)
    {
        return None;
    }
    match val {
        toml::Value::String(s) => looks_like_version(&s).then_some((key, Some(s))),
        toml::Value::Table(t) => t
            .get("version")
            .and_then(toml::Value::as_str)
            .map(|v| (key, Some(v.to_owned()))),
        _ => None,
    }
}

fn parse_pip_spec(line: &str) -> Option<(String, Option<String>)> {
    let clean = line.split(['#', ';']).next().unwrap_or(line).trim();
    if clean.is_empty() || clean.starts_with('-') {
        return None;
    }
    let (raw_name, ver) = match clean.find(['=', '>', '<', '~', '!']) {
        Some(i) => {
            let v = clean.get(i..)?.trim();
            (
                clean.get(..i)?.trim(),
                (!v.is_empty()).then(|| v.to_owned()),
            )
        }
        None => (clean, None),
    };
    let name = raw_name.split('[').next().unwrap_or(raw_name).trim();
    let ok = name
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    ok.then(|| (name.to_owned(), ver))
}

fn parse_pyproject_line(line: &str) -> Option<(String, Option<String>)> {
    let t = line.trim().trim_end_matches(',').trim();
    if let Some((inner, rest)) = take_any_quoted(t)
        && rest.trim().is_empty()
        && inner.contains(['=', '>', '<', '~', '!'])
    {
        return parse_pip_spec(inner);
    }
    parse_toml_dep(line)
}

fn parse_go_mod_line(line: &str) -> Option<(String, Option<String>)> {
    let clean = line.split("//").next().unwrap_or(line).trim();
    let mut parts = clean
        .strip_prefix("require ")
        .unwrap_or(clean)
        .split_whitespace();
    let name = parts.next()?;
    if name.starts_with(['(', ')'])
        || matches!(
            name,
            "module" | "go" | "toolchain" | "replace" | "exclude" | "retract"
        )
    {
        return None;
    }
    let ver = parts.next()?;
    (ver.starts_with('v') && ver.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        .then(|| (name.to_owned(), Some(ver.to_owned())))
}

fn parse_gemfile_line(line: &str) -> Option<(String, Option<String>)> {
    let clean = line.split('#').next().unwrap_or(line).trim();
    let rest = clean
        .strip_prefix("gem ")
        .or_else(|| clean.strip_prefix("gem\t"))?
        .trim_start();
    let (name, after) = take_any_quoted(rest)?;
    if name.is_empty() {
        return None;
    }
    let ver = after
        .trim_start()
        .strip_prefix(',')
        .and_then(|s| take_any_quoted(s.trim_start()))
        .map(|(v, _)| v)
        .filter(|v| looks_like_version(v))
        .map(str::to_owned);
    Some((name.to_owned(), ver))
}

fn scan_pom_file(
    file: &DiffFile,
    removed: &mut BTreeMap<String, Option<String>>,
    added: &mut BTreeMap<String, Option<String>>,
) {
    fn xml_tag<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
        let val = line
            .split_once(&format!("<{tag}>"))?
            .1
            .split_once(&format!("</{tag}>"))?
            .0
            .trim();
        (!val.is_empty()).then_some(val)
    }
    for hunk in &file.hunks {
        let mut current: Option<String> = None;
        for line in &hunk.lines {
            if line.content.contains("</dependency>") {
                current = None;
            }
            if let Some(a) = xml_tag(&line.content, "artifactId") {
                current = Some(a.to_owned());
            }
            let target = match line.kind {
                DiffLineKind::Deleted => &mut *removed,
                DiffLineKind::Added => &mut *added,
                DiffLineKind::Context => continue,
            };
            if let Some(ver) = xml_tag(&line.content, "version")
                && let Some(name) = current.as_ref()
            {
                target.insert(name.clone(), Some(ver.to_owned()));
            } else if let Some((tag, rest)) = line
                .content
                .trim()
                .strip_prefix('<')
                .and_then(|s| s.split_once('>'))
                && let Some(name) = tag.strip_suffix(".version")
                && let Some((ver, _)) = rest.split_once(&format!("</{tag}>"))
                && !name.is_empty()
                && !ver.trim().is_empty()
            {
                target.insert(name.to_owned(), Some(ver.trim().to_owned()));
            }
        }
    }
}

fn take_any_quoted(s: &str) -> Option<(&str, &str)> {
    s.strip_prefix('"')
        .and_then(|r| r.split_once('"'))
        .or_else(|| s.strip_prefix('\'').and_then(|r| r.split_once('\'')))
}

fn looks_like_version(val: &str) -> bool {
    let t = val.trim();
    !t.is_empty()
        && (matches!(t, "*" | "latest" | "next")
            || VERSION_PREFIXES.split(' ').any(|p| t.starts_with(p))
            || t.trim_start_matches(['^', '~', '=', '>', '<', '!', 'v', 'V', ' '])
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_digit))
}

fn parse_major(spec: &str) -> Option<u64> {
    let trimmed = spec.trim();
    let raw = if trimmed
        .get(..4)
        .is_some_and(|p| p.eq_ignore_ascii_case("npm:"))
    {
        let rest = trimmed.get(4..)?;
        let at = rest.rfind('@').filter(|&i| i > 0)?;
        rest.get(at.checked_add(1)?..)?
    } else {
        trimmed.strip_prefix("workspace:").unwrap_or(trimmed)
    };
    let first = raw.split(',').next().unwrap_or(raw).trim();
    let s = first.trim_start_matches(['^', '~', '=', '>', '<', '!', ' ']);
    let s = s.strip_prefix(['v', 'V']).unwrap_or(s);
    VersionReq::parse(s.split_whitespace().next().unwrap_or(s))
        .ok()?
        .comparators
        .first()
        .map(|c| c.major)
}

fn sanitize_md(s: &str) -> String {
    s.replace('|', "\\|").replace(['\r', '\n'], " ")
}
