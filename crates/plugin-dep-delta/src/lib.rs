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
use triage_git::git::{
    GitError, git_diff_bounded_paths, git_resolve_diff_base, git_rev_parse, git_show_bounded,
};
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
const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-dep-delta:gather:v4";
#[cfg(feature = "native")]
const HOST_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);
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
#[cfg(feature = "native")]
const MAX_PROBE_OUTPUT_BYTES: u64 = 4096;
#[cfg(feature = "native")]
const MAX_RUNTIME_FILE_BYTES: usize = 1024 * 1024;
const NPM_IGNORED: &str = "author description engines license main module name node npm packageManager pnpm private type types version yarn";
const ROOT_RUNTIME_FILES: &[&str] = &[
    ".python-version",
    "pyproject.toml",
    ".node-version",
    ".nvmrc",
    "package.json",
    ".ruby-version",
    "Gemfile.lock",
    "go.mod",
    "rust-toolchain.toml",
    "Cargo.toml",
];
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

/// Pinned repository runtime or toolchain version extracted from a root manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimePin {
    pub ecosystem: String,
    pub version: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_version: Option<String>,
}

/// Lean dependency-delta artifact (`triage.dep_delta/git.dep_delta`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepDeltaArtifact {
    pub changes: Vec<DepChange>,
    #[serde(default)]
    pub runtimes: Vec<RuntimePin>,
}

impl DepDeltaArtifact {
    /// Renders this dependency delta and runtime summary as markdown.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        if self.changes.is_empty() && self.runtimes.is_empty() {
            return "No dependency changes detected.".to_owned();
        }
        format!("## Dependency Changes\n\n{}", self.render_markdown_body())
    }

    /// Renders the markdown body without a top-level `##` heading for [`ContextSection`] embedding.
    #[must_use]
    pub fn render_markdown_body(&self) -> String {
        let mut out = String::new();
        if !self.changes.is_empty() {
            out.push_str(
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
        }
        if !self.runtimes.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("### Runtime & Toolchain Versions\n");
            for rt in &self.runtimes {
                let eco = sanitize_md(&rt.ecosystem);
                let ver = sanitize_md(&rt.version);
                let src = sanitize_md(&rt.source);
                match rt.host_version.as_deref() {
                    Some(host) if !host.is_empty() && host != rt.version => {
                        let host_clean = sanitize_md(host);
                        let _ = write!(
                            out,
                            "\n- {eco}: {ver} (from {src}; host sandbox has {host_clean} — do not claim APIs from {ver} are missing based on sandbox runtime errors)",
                        );
                    }
                    _ => {
                        let _ = write!(out, "\n- {eco}: {ver} (from {src})");
                    }
                }
            }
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
    probe_host_runtimes: bool,
}

impl DepDeltaGatherer {
    /// Creates a validated [`DepDeltaGatherer`] with unlimited defaults and host runtime probing enabled.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or package version is invalid.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            max_changes: None,
            probe_host_runtimes: true,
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

    /// Enables or disables probing host runtime binaries for sandbox version mismatch warnings.
    #[must_use]
    pub const fn with_probe_host_runtimes(mut self, probe: bool) -> Self {
        self.probe_host_runtimes = probe;
        self
    }

    /// Builds the [`ArtifactBatch`] for `diff` and pre-extracted `runtimes` without subprocess I/O.
    ///
    /// # Errors
    ///
    /// Returns [`StageError`] if serializing [`DepDeltaArtifact`] fails.
    pub fn gather_from_diff_with_runtimes(
        &self,
        diff: &ParsedDiff,
        runtimes: Vec<RuntimePin>,
    ) -> Result<ArtifactBatch, StageError> {
        let mut changes = extract_dep_deltas(diff);
        if let Some(limit) = self.max_changes {
            changes.truncate(limit);
        }
        let artifact = DepDeltaArtifact { changes, runtimes };
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        if artifact.changes.is_empty() && artifact.runtimes.is_empty() {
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
            let probe_flag = [u8::from(self.probe_host_runtimes)];
            let loaded = load_root_runtime_files(&meta.review.repo_root, &head);
            let file_hashes: Vec<(&'static str, ContentHash)> = loaded
                .iter()
                .map(|(name, content)| (*name, ContentHash::from_bytes(content.as_bytes())))
                .collect();
            let refs: Vec<(&str, &str)> = loaded
                .iter()
                .map(|(name, body)| (*name, body.as_str()))
                .collect();
            let probed_hosts: Vec<(String, Option<String>)> = if self.probe_host_runtimes {
                extract_runtime_pins(&refs)
                    .into_iter()
                    .map(|pin| {
                        let host = probe_host_version(&pin.ecosystem);
                        (pin.ecosystem, host)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut parts: Vec<&[u8]> = vec![
                CACHE_INPUT_DOMAIN,
                diff_base.as_bytes(),
                head.as_bytes(),
                lim.as_ref().map_or(b"none".as_slice(), <[u8; 8]>::as_slice),
                &probe_flag,
            ];
            for (name, hash) in &file_hashes {
                parts.push(name.as_bytes());
                parts.push(hash.as_str().as_bytes());
            }
            for (eco, host) in &probed_hosts {
                parts.push(eco.as_bytes());
                parts.push(host.as_deref().unwrap_or("none").as_bytes());
            }
            Some(ContentHash::from_parts(&parts))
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
            let runtimes = detect_repo_runtimes(
                &meta.review.repo_root,
                &meta.review.head_ref,
                self.probe_host_runtimes,
            );
            self.gather_from_diff_with_runtimes(&parsed, runtimes)
        }
        #[cfg(not(feature = "native"))]
        {
            let _ = meta;
            Err(StageError::execution(
                "gather",
                "DepDeltaGatherer::gather requires the 'native' feature; use gather_from_diff_with_runtimes on wasm32",
            ))
        }
    }
}

/// [`PluginPack`] registering [`DepDeltaGatherer`] onto a [`TriageEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepDeltaPluginPack {
    max_changes: Option<usize>,
    probe_host_runtimes: bool,
}

impl Default for DepDeltaPluginPack {
    fn default() -> Self {
        Self::new()
    }
}

impl DepDeltaPluginPack {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_changes: None,
            probe_host_runtimes: true,
        }
    }

    #[must_use]
    pub const fn with_max_changes(mut self, max_changes: Option<usize>) -> Self {
        self.max_changes = max_changes;
        self
    }

    /// Enables or disables probing host runtime binaries for sandbox version mismatch warnings.
    #[must_use]
    pub const fn with_probe_host_runtimes(mut self, probe: bool) -> Self {
        self.probe_host_runtimes = probe;
        self
    }

    #[must_use]
    pub const fn probe_host_runtimes(&self) -> bool {
        self.probe_host_runtimes
    }
}

impl PluginPack<CodePrDomain> for DepDeltaPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        engine.add_gather_plugin(
            DepDeltaGatherer::new()?
                .with_max_changes(self.max_changes)
                .with_probe_host_runtimes(self.probe_host_runtimes),
        );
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

/// Deterministically extracts runtime and toolchain version pins from root manifest contents.
#[must_use]
pub fn extract_runtime_pins(files: &[(&str, &str)]) -> Vec<RuntimePin> {
    let by_name: BTreeMap<&str, &str> = files.iter().copied().collect();
    let mut pins = Vec::new();
    let mut seen = BTreeSet::new();
    for &filename in ROOT_RUNTIME_FILES {
        let Some(&content) = by_name.get(filename) else {
            continue;
        };
        for (ecosystem, version) in parse_runtime_file(filename, content) {
            if seen.insert(ecosystem.clone()) {
                pins.push(RuntimePin {
                    ecosystem,
                    version,
                    source: filename.to_owned(),
                    host_version: None,
                });
            }
        }
    }
    pins
}

fn parse_runtime_file(filename: &str, content: &str) -> Vec<(String, String)> {
    match filename {
        ".python-version" => parse_first_version_line(content)
            .map(|v| vec![("python".to_owned(), v)])
            .unwrap_or_default(),
        "pyproject.toml" => parse_pyproject_python(content)
            .map(|v| vec![("python".to_owned(), v)])
            .unwrap_or_default(),
        ".node-version" | ".nvmrc" => parse_first_version_line(content)
            .map(|v| vec![("node".to_owned(), v)])
            .unwrap_or_default(),
        "package.json" => parse_package_json_runtimes(content),
        ".ruby-version" => parse_first_version_line(content)
            .map(|v| vec![("ruby".to_owned(), v)])
            .unwrap_or_default(),
        "Gemfile.lock" => parse_gemfile_lock_runtimes(content),
        "go.mod" => parse_go_mod_runtime(content)
            .map(|v| vec![("go".to_owned(), v)])
            .unwrap_or_default(),
        "rust-toolchain.toml" => parse_rust_toolchain_toml(content)
            .map(|v| vec![("rust".to_owned(), v)])
            .unwrap_or_default(),
        "Cargo.toml" => parse_cargo_toml_runtime(content)
            .map(|v| vec![("rust".to_owned(), v)])
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn parse_first_version_line(content: &str) -> Option<String> {
    content.lines().find_map(|line| {
        let trimmed = line.split('#').next().unwrap_or(line).trim();
        (!trimmed.is_empty() && trimmed.chars().all(|c| !c.is_control() && c != '\u{FFFD}'))
            .then(|| trimmed.to_owned())
    })
}

fn parse_pyproject_python(content: &str) -> Option<String> {
    if let Ok(table) = toml::from_str::<toml::Table>(content) {
        if let Some(v) = table
            .get("project")
            .and_then(|p| p.get("requires-python"))
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(v.to_owned());
        }
        for key in ["requires-python", "python_version"] {
            if let Some(v) = table
                .get(key)
                .and_then(toml::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(v.to_owned());
            }
        }
        if let Some(tools) = table.get("tool").and_then(toml::Value::as_table) {
            for tool_val in tools.values() {
                for key in ["requires-python", "python_version"] {
                    if let Some(v) = tool_val
                        .get(key)
                        .and_then(toml::Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        return Some(v.to_owned());
                    }
                }
            }
        }
        return None;
    }
    scan_toml_string_key(content, "requires-python")
        .or_else(|| scan_toml_string_key(content, "python_version"))
}

fn parse_package_json_runtimes(content: &str) -> Vec<(String, String)> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(content) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(node) = val
        .get("engines")
        .and_then(|e| e.get("node"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push(("node".to_owned(), node.to_owned()));
    }
    if let Some(pm) = val
        .get("packageManager")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        && let Some((tool, raw_ver)) = pm.split_once('@')
    {
        let tool = tool.trim();
        let ver = raw_ver.split('+').next().unwrap_or(raw_ver).trim();
        if !tool.is_empty() && !ver.is_empty() {
            out.push((tool.to_owned(), ver.to_owned()));
        }
    }
    if let Some(bun) = val
        .get("engines")
        .and_then(|e| e.get("bun"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !out.iter().any(|(eco, _)| eco == "bun")
    {
        out.push(("bun".to_owned(), bun.to_owned()));
    }
    out
}

fn parse_gemfile_lock_runtimes(content: &str) -> Vec<(String, String)> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Other,
        Gem,
        GemSpecs,
        RubyVersion,
    }

    let mut section = Section::Other;
    let mut ruby_ver: Option<String> = None;
    let mut rails_ver: Option<String> = None;
    let mut rspec_ver: Option<String> = None;
    let mut rspec_core_ver: Option<String> = None;

    for line in content.lines() {
        if !line.starts_with([' ', '\t']) {
            section = match line.trim() {
                "GEM" => Section::Gem,
                "RUBY VERSION" => Section::RubyVersion,
                _ => Section::Other,
            };
            continue;
        }
        match section {
            Section::Gem if line.trim() == "specs:" => section = Section::GemSpecs,
            Section::GemSpecs => {
                if let Some(rest) = line.strip_prefix("    ")
                    && !rest.starts_with(' ')
                    && let Some((name, after)) = rest.split_once(" (")
                    && let Some((ver, _)) = after.split_once(')')
                    && !ver.trim().is_empty()
                {
                    match name {
                        "rails" if rails_ver.is_none() => rails_ver = Some(ver.trim().to_owned()),
                        "rspec" if rspec_ver.is_none() => rspec_ver = Some(ver.trim().to_owned()),
                        "rspec-core" if rspec_core_ver.is_none() => {
                            rspec_core_ver = Some(ver.trim().to_owned());
                        }
                        _ => {}
                    }
                }
            }
            Section::RubyVersion => {
                let trimmed = line.trim();
                if !trimmed.is_empty() && ruby_ver.is_none() {
                    let ver = trimmed.strip_prefix("ruby ").unwrap_or(trimmed).trim();
                    if !ver.is_empty() {
                        ruby_ver = Some(ver.to_owned());
                    }
                }
            }
            Section::Other | Section::Gem => {}
        }
    }

    let mut out = Vec::new();
    if let Some(v) = ruby_ver {
        out.push(("ruby".to_owned(), v));
    }
    if let Some(v) = rails_ver {
        out.push(("rails".to_owned(), v));
    }
    if let Some(v) = rspec_ver.or(rspec_core_ver) {
        out.push(("rspec".to_owned(), v));
    }
    out
}

fn parse_go_mod_runtime(content: &str) -> Option<String> {
    for line in content.lines() {
        let clean = line.split("//").next().unwrap_or(line).trim();
        let mut parts = clean.split_whitespace();
        if parts.next() == Some("go")
            && let Some(ver) = parts.next()
            && ver.as_bytes().first().is_some_and(u8::is_ascii_digit)
        {
            return Some(ver.to_owned());
        }
    }
    None
}

fn parse_rust_toolchain_toml(content: &str) -> Option<String> {
    if let Ok(table) = toml::from_str::<toml::Table>(content) {
        return table
            .get("toolchain")
            .and_then(|t| t.get("channel"))
            .or_else(|| table.get("channel"))
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
    scan_toml_string_key(content, "channel")
}

fn parse_cargo_toml_runtime(content: &str) -> Option<String> {
    let (rust_ver, edition) = if let Ok(table) = toml::from_str::<toml::Table>(content) {
        let pkg = table.get("package");
        let ws_pkg = table.get("workspace").and_then(|w| w.get("package"));
        let lookup = |key: &str| -> Option<String> {
            pkg.and_then(|p| p.get(key))
                .and_then(toml::Value::as_str)
                .or_else(|| {
                    ws_pkg
                        .and_then(|p| p.get(key))
                        .and_then(toml::Value::as_str)
                })
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        (lookup("rust-version"), lookup("edition"))
    } else {
        (
            scan_toml_string_key(content, "rust-version"),
            scan_toml_string_key(content, "edition"),
        )
    };
    match (rust_ver, edition) {
        (Some(rv), Some(ed)) => Some(format!("{rv} (edition {ed})")),
        (Some(rv), None) => Some(rv),
        (None, Some(ed)) => Some(format!("edition {ed}")),
        (None, None) => None,
    }
}

fn scan_toml_string_key(content: &str, key: &str) -> Option<String> {
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(key)
            && let Some(rhs) = rest.trim_start().strip_prefix('=')
            && let Some((val, _)) = take_any_quoted(rhs.trim_start())
            && !val.trim().is_empty()
        {
            return Some(val.trim().to_owned());
        }
    }
    None
}

#[cfg(any(feature = "native", test))]
fn parse_major_minor(spec: &str) -> Option<(u64, u64)> {
    let clause = spec.split([',', '|']).next().unwrap_or(spec).trim();
    if clause.is_empty() || clause.starts_with(['<', '!']) {
        return None;
    }
    let stripped = clause.trim_start_matches(['^', '~', '=', '>', ' ']);
    let stripped = strip_runtime_prefix(stripped);
    let token = stripped.split_whitespace().next().unwrap_or(stripped);
    let mut parts = token.split('.');
    let major = parse_leading_u64(parts.next()?)?;
    if let Some(minor_raw) = parts.next() {
        let minor = parse_leading_u64(minor_raw)?;
        return Some((major, minor));
    }
    if token.bytes().all(|b| b.is_ascii_digit()) {
        return Some((major, 0));
    }
    None
}

#[cfg(any(feature = "native", test))]
fn strip_runtime_prefix(s: &str) -> &str {
    for prefix in ["python-", "ruby-", "go", "v", "V"] {
        if let Some(rest) = s.strip_prefix(prefix)
            && rest.as_bytes().first().is_some_and(u8::is_ascii_digit)
        {
            return rest;
        }
    }
    s
}

#[cfg(any(feature = "native", test))]
fn parse_leading_u64(s: &str) -> Option<u64> {
    let end = s.bytes().take_while(u8::is_ascii_digit).count();
    if end == 0 {
        return None;
    }
    s.get(..end)?.parse::<u64>().ok()
}

#[cfg(any(feature = "native", test))]
fn extract_host_version_str(output: &str) -> Option<String> {
    let first_line = output.lines().find(|l| !l.trim().is_empty())?;
    for raw in first_line.split_whitespace() {
        let token = strip_runtime_prefix(raw.trim_matches(|c: char| c == ',' || c == ';'));
        if let Some((maj, rest)) = token.split_once('.')
            && !maj.is_empty()
            && maj.bytes().all(|b| b.is_ascii_digit())
            && rest.as_bytes().first().is_some_and(u8::is_ascii_digit)
        {
            return Some(token.to_owned());
        }
    }
    None
}

#[cfg(any(feature = "native", test))]
fn is_host_older(host_ver: &str, repo_ver: &str) -> bool {
    matches!(
        (parse_major_minor(host_ver), parse_major_minor(repo_ver)),
        (Some(host), Some(repo)) if host < repo
    )
}

#[cfg(feature = "native")]
fn load_root_runtime_files(repo_root: &Path, head_ref: &str) -> Vec<(&'static str, String)> {
    let mut loaded = Vec::new();
    for &filename in ROOT_RUNTIME_FILES {
        if let Some(content) = read_root_file_bounded(repo_root, head_ref, filename) {
            loaded.push((filename, content));
        }
    }
    loaded
}

#[cfg(feature = "native")]
fn detect_repo_runtimes(
    repo_root: &Path,
    head_ref: &str,
    probe_host_runtimes: bool,
) -> Vec<RuntimePin> {
    let loaded = load_root_runtime_files(repo_root, head_ref);
    let refs: Vec<(&str, &str)> = loaded
        .iter()
        .map(|(name, body)| (*name, body.as_str()))
        .collect();
    let mut pins = extract_runtime_pins(&refs);
    if probe_host_runtimes {
        for pin in &mut pins {
            if let Some(host_ver) = probe_host_version(&pin.ecosystem)
                && is_host_older(&host_ver, &pin.version)
            {
                pin.host_version = Some(host_ver);
            }
        }
    }
    pins
}

#[cfg(feature = "native")]
fn read_root_file_bounded(repo_root: &Path, head_ref: &str, filename: &str) -> Option<String> {
    // Expected: missing, non-UTF-8, or oversized root runtime files degrade cleanly to None.
    git_show_bounded(repo_root, head_ref, filename, MAX_RUNTIME_FILE_BYTES).ok()
}

#[cfg(all(feature = "native", unix))]
fn kill_process_group(pid: u32) {
    use std::process::{Command, Stdio};

    if pid == 0 {
        return;
    }
    let target = format!("-{pid}");
    let run = |bin: &str| {
        Command::new(bin)
            .args(["-9", &target])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
    };
    let _ = run("/bin/kill").or_else(|_| run("kill"));
}

#[cfg(feature = "native")]
struct ProbeChildGuard(Option<std::process::Child>);

#[cfg(feature = "native")]
impl ProbeChildGuard {
    fn kill_and_reap(&mut self) {
        if let Some(mut child) = self.0.take() {
            #[cfg(unix)]
            kill_process_group(child.id());
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn wait_until(&mut self, deadline: std::time::Instant) -> Option<std::process::ExitStatus> {
        loop {
            let child = self.0.as_mut()?;
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.0 = None;
                    return Some(status);
                }
                Ok(None) => {
                    let Some(remaining) =
                        deadline.checked_duration_since(std::time::Instant::now())
                    else {
                        self.kill_and_reap();
                        return None;
                    };
                    if remaining.is_zero() {
                        self.kill_and_reap();
                        return None;
                    }
                    std::thread::sleep(remaining.min(std::time::Duration::from_millis(5)));
                }
                Err(_) => {
                    self.kill_and_reap();
                    return None;
                }
            }
        }
    }
}

#[cfg(feature = "native")]
impl Drop for ProbeChildGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

#[cfg(feature = "native")]
fn read_capped_and_drain<R: std::io::Read>(mut reader: R, limit: u64) -> Vec<u8> {
    use std::io::Read as _;

    let mut buf = Vec::new();
    let _ = reader.by_ref().take(limit).read_to_end(&mut buf);
    let _ = std::io::copy(&mut reader, &mut std::io::sink());
    buf
}

#[cfg(feature = "native")]
fn probe_command_version(
    cmd: &mut std::process::Command,
    timeout: std::time::Duration,
) -> Option<String> {
    use std::process::Stdio;
    use std::sync::mpsc;
    use std::time::Instant;

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }

    let deadline = Instant::now() + timeout;
    let child = cmd.spawn().ok()?;
    #[cfg(unix)]
    let pid = child.id();
    let mut guard = ProbeChildGuard(Some(child));
    let stdout_pipe = guard.0.as_mut().and_then(|c| c.stdout.take())?;
    let stderr_pipe = guard.0.as_mut().and_then(|c| c.stderr.take())?;

    let (stdout_tx, stdout_rx) = mpsc::channel();
    let (stderr_tx, stderr_rx) = mpsc::channel();
    // Detach reader threads so a lingering grandchild holding stdout/stderr open cannot block past deadline.
    std::thread::spawn(move || {
        let _ = stdout_tx.send(read_capped_and_drain(stdout_pipe, MAX_PROBE_OUTPUT_BYTES));
    });
    std::thread::spawn(move || {
        let _ = stderr_tx.send(read_capped_and_drain(stderr_pipe, MAX_PROBE_OUTPUT_BYTES));
    });

    let status = guard.wait_until(deadline)?;
    if !status.success() {
        #[cfg(unix)]
        kill_process_group(pid);
        return None;
    }

    let remaining = || deadline.saturating_duration_since(Instant::now());
    let Ok(stdout_buf) = stdout_rx.recv_timeout(remaining()) else {
        #[cfg(unix)]
        kill_process_group(pid);
        return None;
    };
    let stdout_str = String::from_utf8_lossy(&stdout_buf);
    if let Some(ver) = extract_host_version_str(&stdout_str) {
        return Some(ver);
    }
    let Ok(stderr_buf) = stderr_rx.recv_timeout(remaining()) else {
        #[cfg(unix)]
        kill_process_group(pid);
        return None;
    };
    let stderr_str = String::from_utf8_lossy(&stderr_buf);
    extract_host_version_str(&stderr_str)
}

#[cfg(feature = "native")]
fn probe_host_version(ecosystem: &str) -> Option<String> {
    use std::process::Command;

    let (bin, args): (&str, &[&str]) = match ecosystem {
        "python" => ("python3", &["--version"]),
        "node" => ("node", &["--version"]),
        "bun" => ("bun", &["--version"]),
        "ruby" => ("ruby", &["--version"]),
        "go" => ("go", &["version"]),
        "rust" => ("rustc", &["--version"]),
        _ => return None,
    };
    let mut cmd = Command::new(bin);
    // Run in temp_dir so repo-local rust-toolchain.toml or go.mod overrides never execute or download.
    cmd.args(args).current_dir(std::env::temp_dir());
    if ecosystem == "go" {
        cmd.env("GOTOOLCHAIN", "local");
    }
    probe_command_version(&mut cmd, HOST_PROBE_TIMEOUT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_version_extraction_and_major_minor_comparison() {
        assert_eq!(
            extract_host_version_str("Python 3.9.6\n").as_deref(),
            Some("3.9.6")
        );
        assert_eq!(
            extract_host_version_str("v22.11.0\n").as_deref(),
            Some("22.11.0")
        );
        assert_eq!(
            extract_host_version_str("go version go1.23.4 darwin/arm64\n").as_deref(),
            Some("1.23.4")
        );
        assert_eq!(
            extract_host_version_str("ruby 2.6.10p210 (2022-04-12)\n").as_deref(),
            Some("2.6.10p210")
        );
        assert_eq!(
            extract_host_version_str("rustc 1.91.0 (abc 2025-10-28)\n").as_deref(),
            Some("1.91.0")
        );

        assert!(is_host_older("3.9.6", "3.13.1"));
        assert!(is_host_older("3.9.6", ">=3.13"));
        assert!(!is_host_older("3.13.0", "3.13.1"));
        assert!(!is_host_older("3.14.0", "3.13.1"));
        assert!(!is_host_older("1.91.0", "edition 2024"));
        assert!(!is_host_older("3.9.6", "<3.12"));
    }

    #[cfg(all(feature = "native", unix))]
    #[test]
    fn probe_command_version_bounds_lingering_grandchild_holding_pipes_open() {
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "sleep 10 & exit 0"]);
        let start = std::time::Instant::now();
        let result = probe_command_version(&mut cmd, HOST_PROBE_TIMEOUT);
        let elapsed = start.elapsed();
        assert_eq!(result, None);
        assert!(
            elapsed < std::time::Duration::from_millis(2600),
            "lingering grandchild blocked probe for {elapsed:?}"
        );
    }
}
