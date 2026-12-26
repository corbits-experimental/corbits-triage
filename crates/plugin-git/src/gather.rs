//! Stage 2 Gather plugin deriving typed git diff, changed-files, flowchart,
//! and stack lineage artifacts in one repository pass.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use triage_git::CodePrDomain;
use triage_git::artifacts::{
    ChangeClustersArtifact, ChangedFileEntry, ChangedFilesArtifact, DiffArtifact,
    FileHistoryArtifact, FlowchartArtifact, LineageArtifact, LineageCommit,
    RegressionSurfaceArtifact,
};
use triage_git::diff::{ParsedDiff, parse_unified_diff};
use triage_git::domain::PrReviewContext;
use triage_git::git::{
    DEFAULT_MAX_OUTPUT_BYTES, GitError, git_detect_default_branch, git_diff_bounded_with_context,
    git_diff_range_name_only, git_diff_summary_parsed, git_log_oneline, git_merge_base,
    git_resolve_branch_ref, git_resolve_diff_base, git_rev_list_count, git_rev_parse,
};
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, ContextSection,
};
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

use crate::blast::{BlastRadiusArtifact, render_blast_section};
use crate::decision::gather_decision_facts;
use crate::flowchart::{build_mermaid_flowchart, path_area};
use crate::git_read::title_kind;
use crate::history::{gather_file_history, render_file_history_section};
use crate::regression::{gather_regression_surface, render_regression_section};
use crate::risk::{ChangeRiskArtifact, render_risk_section};
use crate::routing::{ReviewRoutingArtifact, render_routing_section};
use crate::size::{SizeFitArtifact, render_size_section};
use crate::{PLUGIN_ID, PLUGIN_VERSION};

const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-git:gather:v12";
const CLUSTERS_SECTION_TITLE: &str = "Change Clusters";
const DEFAULT_DIFF_CONTEXT_LINES: u32 = 3;
/// Default upper bound on inline-parsed unified `git diff` bytes (64 MiB) when `max_diff_bytes` is `None`.
pub const DEFAULT_MAX_DIFF_BYTES: usize = 64 * 1024 * 1024;
const LINEAGE_SECTION_TITLE: &str = "Git & Stack Lineage";
const MAX_CLUSTER_FILES: usize = 12;
const MAX_CLUSTERS: usize = 24;
const MAX_LINEAGE_COMMITS: usize = 30;
const MAX_STACK_FILES: usize = 40;
const MIN_FILES_FOR_CLUSTERS: usize = 16;
const WIDE_DIFF_CONTEXT_LINES: u32 = 10;
const WIDE_DIFF_MAX_BYTES: usize = 128 * 1024;
const WIDE_DIFF_MAX_FILES: usize = 60;

/// Optional resource limits for [`GitContextGatherPlugin`] (`max_diff_bytes: None` defaults to
/// [`DEFAULT_MAX_DIFF_BYTES`]; `max_flowchart_nodes: None` = unlimited).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GitGatherConfig {
    pub max_diff_bytes: Option<usize>,
    pub max_flowchart_nodes: Option<usize>,
}

impl GitGatherConfig {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_diff_bytes: None,
            max_flowchart_nodes: None,
        }
    }

    #[must_use]
    pub const fn with_max_diff_bytes(mut self, max_diff_bytes: Option<usize>) -> Self {
        self.max_diff_bytes = max_diff_bytes;
        self
    }

    #[must_use]
    pub const fn with_max_flowchart_nodes(mut self, max_flowchart_nodes: Option<usize>) -> Self {
        self.max_flowchart_nodes = max_flowchart_nodes;
        self
    }
}

/// Stage 2 [`GatherPlugin`] computing the `triage.git/*` artifacts in one pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitContextGatherPlugin {
    plugin_id: PluginId,
    version: PluginVersion,
    config: GitGatherConfig,
}

impl GitContextGatherPlugin {
    /// Constructs a validated [`GitContextGatherPlugin`] with id `triage.git`.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or version is invalid.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            config: GitGatherConfig::new(),
        })
    }

    #[must_use]
    pub const fn with_config(mut self, config: GitGatherConfig) -> Self {
        self.config = config;
        self
    }

    #[must_use]
    pub const fn config(&self) -> GitGatherConfig {
        self.config
    }
}

impl GatherPlugin<CodePrDomain> for GitContextGatherPlugin {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![
            DiffArtifact::descriptor()?,
            ChangedFilesArtifact::descriptor()?,
            ChangeClustersArtifact::descriptor()?,
            FlowchartArtifact::descriptor()?,
            LineageArtifact::descriptor()?,
            FileHistoryArtifact::descriptor()?,
            RegressionSurfaceArtifact::descriptor()?,
            BlastRadiusArtifact::descriptor()?,
            SizeFitArtifact::descriptor()?,
            ChangeRiskArtifact::descriptor()?,
            ReviewRoutingArtifact::descriptor()?,
        ])
    }

    fn cache_input_hash(&self, meta: &RunMeta<CodePrDomain>) -> Option<ContentHash> {
        let r = &meta.review;
        let base_sha = git_rev_parse(&r.repo_root, &r.base_ref).ok()?;
        let head_sha = git_rev_parse(&r.repo_root, &r.head_ref).ok()?;
        let diff_base = git_resolve_diff_base(&r.repo_root, &base_sha, &head_sha);
        let default_sha = git_detect_default_branch(&r.repo_root)
            .and_then(|(_, default_ref)| git_rev_parse(&r.repo_root, &default_ref).ok());
        let opt_bytes: [Option<[u8; 8]>; 2] =
            [self.config.max_diff_bytes, self.config.max_flowchart_nodes]
                .map(|o| o.map(|n| u64::try_from(n).unwrap_or(u64::MAX).to_le_bytes()));
        // The size section reads the kind of the title, and nothing else of the pull request text.
        let title_kind = title_kind(&r.pr_title);
        let mut parts: Vec<&[u8]> = vec![
            CACHE_INPUT_DOMAIN,
            base_sha.as_bytes(),
            diff_base.as_bytes(),
            head_sha.as_bytes(),
            default_sha
                .as_deref()
                .map_or(b"none".as_slice(), str::as_bytes),
            r.base_ref.as_bytes(),
            r.head_ref.as_bytes(),
            title_kind.as_deref().unwrap_or("none").as_bytes(),
        ];
        for opt in &opt_bytes {
            parts.push(opt.as_ref().map_or(b"none".as_slice(), <[u8; 8]>::as_slice));
        }
        Some(ContentHash::from_parts(&parts))
    }

    fn gather(&self, meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let r = &meta.review;
        let diff_base = git_resolve_diff_base(&r.repo_root, &r.base_ref, &r.head_ref);
        let parsed = gather_parsed_diff(
            &r.repo_root,
            &diff_base,
            &r.head_ref,
            self.config.max_diff_bytes.unwrap_or(DEFAULT_MAX_DIFF_BYTES),
        )?;
        let changed_files = extract_changed_files(&parsed);
        let regression = gather_regression_surface(&r.repo_root, &diff_base, &r.head_ref, &parsed);
        let flowchart = build_mermaid_flowchart(&changed_files, self.config.max_flowchart_nodes);
        let diff_artifact = DiffArtifact {
            base_ref: r.base_ref.clone(),
            head_ref: r.head_ref.clone(),
            diff: parsed,
        };
        let lineage = gather_lineage(&r.repo_root, &r.base_ref, &r.head_ref);
        let (clusters, clusters_section) = build_clusters(&changed_files);
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        builder.put(&diff_artifact)?;
        builder.put(&changed_files)?;
        if let Some(section) = clusters_section {
            builder.put_with_section(&clusters, section)?;
        } else {
            builder.put(&clusters)?;
        }
        builder.put(&flowchart)?;
        if let Some(section) = render_lineage_section(&lineage) {
            builder.put_with_section(&lineage, section)?;
        } else {
            builder.put(&lineage)?;
        }
        put_optional_section(
            &mut builder,
            &regression,
            render_regression_section(&regression),
        )?;
        let history = gather_file_history(&r.repo_root, &diff_base, &r.head_ref);
        put_optional_section(
            &mut builder,
            &history,
            render_file_history_section(&history),
        )?;
        put_decision_sections(&mut builder, r, &diff_base, &diff_artifact.diff)?;
        Ok(builder.finish())
    }
}

/// Adds the four decision artifacts, each with its section when it has something to say.
fn put_decision_sections(
    builder: &mut ArtifactBatchBuilder,
    review: &PrReviewContext,
    diff_base: &str,
    diff: &ParsedDiff,
) -> Result<(), StageError> {
    let facts = gather_decision_facts(
        &review.repo_root,
        diff_base,
        &review.head_ref,
        &review.pr_title,
        diff,
    );
    put_optional_section(builder, &facts.blast, render_blast_section(&facts.blast))?;
    put_optional_section(builder, &facts.size, render_size_section(&facts.size))?;
    put_optional_section(builder, &facts.risk, render_risk_section(&facts.risk))?;
    put_optional_section(
        builder,
        &facts.routing,
        render_routing_section(&facts.routing),
    )
}

fn put_optional_section<S: ArtifactSpec>(
    builder: &mut ArtifactBatchBuilder,
    payload: &S,
    section: Option<ContextSection>,
) -> Result<(), StageError> {
    match section {
        Some(section) => builder.put_with_section(payload, section)?,
        None => builder.put(payload)?,
    };
    Ok(())
}

fn gather_parsed_diff(
    repo_root: &Path,
    diff_base: &str,
    head_ref: &str,
    max_diff_bytes: usize,
) -> Result<ParsedDiff, StageError> {
    let wide_cap = max_diff_bytes.min(WIDE_DIFF_MAX_BYTES);
    match git_diff_bounded_with_context(
        repo_root,
        diff_base,
        head_ref,
        WIDE_DIFF_CONTEXT_LINES,
        wide_cap,
    ) {
        Ok(raw_diff) => {
            let parsed = parse_unified_diff(&raw_diff);
            if parsed.files.len() <= WIDE_DIFF_MAX_FILES {
                return Ok(parsed);
            }
        }
        Err(GitError::OutputLimitExceeded { .. }) => {}
        Err(err) => return Err(StageError::execution("gather", err.to_string())),
    }

    match git_diff_bounded_with_context(
        repo_root,
        diff_base,
        head_ref,
        DEFAULT_DIFF_CONTEXT_LINES,
        max_diff_bytes,
    ) {
        Ok(raw_diff) => Ok(parse_unified_diff(&raw_diff)),
        Err(GitError::OutputLimitExceeded { .. }) => {
            git_diff_summary_parsed(repo_root, diff_base, head_ref, DEFAULT_MAX_OUTPUT_BYTES)
                .map_err(|err| StageError::execution("gather", err.to_string()))
        }
        Err(err) => Err(StageError::execution("gather", err.to_string())),
    }
}

/// Extracts a deterministic [`ChangedFilesArtifact`] manifest from `diff`.
#[must_use]
pub fn extract_changed_files(diff: &ParsedDiff) -> ChangedFilesArtifact {
    let files = diff
        .files
        .iter()
        .filter_map(|file| {
            Some(ChangedFileEntry {
                path: file.display_path()?.to_owned(),
                status: file.status,
                additions: file.additions,
                deletions: file.deletions,
            })
        })
        .collect();
    ChangedFilesArtifact { files }
}

fn build_clusters(
    changed: &ChangedFilesArtifact,
) -> (ChangeClustersArtifact, Option<ContextSection>) {
    if changed.files.is_empty() {
        return (ChangeClustersArtifact::default(), None);
    }
    let mut grouped: BTreeMap<String, Vec<&ChangedFileEntry>> = BTreeMap::new();
    for entry in &changed.files {
        grouped
            .entry(path_area(&entry.path))
            .or_default()
            .push(entry);
    }
    let artifact = ChangeClustersArtifact {
        total_files: changed.files.len(),
        cluster_count: grouped.len(),
    };
    if changed.files.len() < MIN_FILES_FOR_CLUSTERS {
        return (artifact, None);
    }

    let mut clusters: Vec<(String, u64, u64, Vec<&ChangedFileEntry>)> = grouped
        .into_iter()
        .map(|(name, mut files)| {
            files.sort_by(|a, b| {
                entry_churn(b)
                    .cmp(&entry_churn(a))
                    .then_with(|| a.path.cmp(&b.path))
            });
            let (adds, dels) = files.iter().fold((0_u64, 0_u64), |(a, d), f| {
                (
                    a.saturating_add(u64::from(f.additions)),
                    d.saturating_add(u64::from(f.deletions)),
                )
            });
            (name, adds, dels, files)
        })
        .collect();
    clusters.sort_by(|a, b| {
        b.1.saturating_add(b.2)
            .cmp(&a.1.saturating_add(a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let extra_clusters = clusters.len().saturating_sub(MAX_CLUSTERS);
    let mut out = String::new();
    for (name, adds, dels, files) in clusters.into_iter().take(MAX_CLUSTERS) {
        let file_word = if files.len() == 1 { "file" } else { "files" };
        let listed = files
            .iter()
            .take(MAX_CLUSTER_FILES)
            .map(|f| {
                format!(
                    "`{}` (+{}/-{})",
                    sanitize_line(&f.path),
                    f.additions,
                    f.deletions
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let extra = files.len().saturating_sub(MAX_CLUSTER_FILES);
        if extra > 0 {
            let _ = writeln!(
                out,
                "- **{}** ({} {file_word}, +{adds}/-{dels}): {listed}, +{extra} more",
                sanitize_line(&name),
                files.len(),
            );
        } else {
            let _ = writeln!(
                out,
                "- **{}** ({} {file_word}, +{adds}/-{dels}): {listed}",
                sanitize_line(&name),
                files.len(),
            );
        }
    }
    if extra_clusters > 0 {
        let _ = writeln!(out, "- ... and {extra_clusters} more change cluster(s)");
    }
    (
        artifact,
        Some(ContextSection::new(CLUSTERS_SECTION_TITLE, out)),
    )
}

fn entry_churn(entry: &ChangedFileEntry) -> u64 {
    u64::from(entry.additions).saturating_add(u64::from(entry.deletions))
}

/// Collects lineage facts git failed to report.
#[derive(Default)]
struct Unresolved(Vec<String>);

impl Unresolved {
    fn record(&mut self, fact: &str, err: &GitError) {
        self.0.push(format!("{fact}: {err}"));
    }

    fn ok<T>(&mut self, fact: &str, result: Result<T, GitError>) -> Option<T> {
        result.map_err(|err| self.record(fact, &err)).ok()
    }
}

fn gather_lineage(repo_root: &Path, base_ref: &str, head_ref: &str) -> LineageArtifact {
    let mut unresolved = Unresolved::default();
    let merge_base_sha = match git_merge_base(repo_root, base_ref, head_ref) {
        Ok(sha) => sha,
        Err(err) => {
            // Exit code 1 is git's answer that the histories are unrelated, not a failure.
            if !matches!(
                err,
                GitError::CommandFailed {
                    exit_code: Some(1),
                    ..
                }
            ) {
                unresolved.record("merge base", &err);
            }
            return LineageArtifact {
                base_ref: base_ref.to_owned(),
                head_ref: head_ref.to_owned(),
                unresolved: unresolved.0,
                ..LineageArtifact::default()
            };
        }
    };
    let head_sha = unresolved
        .ok("head commit", git_rev_parse(repo_root, head_ref))
        .unwrap_or_default();
    let behind_base_count = unresolved
        .ok(
            "commits landed on the base since the split",
            git_rev_list_count(repo_root, &merge_base_sha, base_ref),
        )
        .unwrap_or(0);
    let own_commits = unresolved
        .ok(
            "this PR's own commits",
            list_lineage_commits(repo_root, &merge_base_sha, head_ref),
        )
        .unwrap_or_default();
    let own_commit_count = unresolved
        .ok(
            "this PR's commit count",
            git_rev_list_count(repo_root, &merge_base_sha, head_ref),
        )
        .unwrap_or(own_commits.len());

    let mut artifact = LineageArtifact {
        default_branch: None,
        base_ref: base_ref.to_owned(),
        head_ref: head_ref.to_owned(),
        head_sha,
        merge_base_sha,
        behind_base_count,
        own_commit_count,
        own_commits,
        is_stacked: false,
        stack_merge_base_sha: None,
        stack_commit_count: 0,
        stack_commits: Vec::new(),
        stack_changed_file_count: 0,
        stack_changed_files: Vec::new(),
        unresolved: Vec::new(),
    };

    gather_stack(repo_root, &mut artifact, &mut unresolved);
    artifact.unresolved = unresolved.0;
    artifact
}

/// Fills the stack fields of `artifact` when its base is a named non-default branch.
fn gather_stack(repo_root: &Path, artifact: &mut LineageArtifact, unresolved: &mut Unresolved) {
    if let Some((default_name, default_ref)) = git_detect_default_branch(repo_root) {
        artifact.default_branch = Some(default_name.clone());
        let default_full_ref = git_resolve_branch_ref(repo_root, &default_ref);
        let is_named_non_default_branch = git_resolve_branch_ref(repo_root, &artifact.base_ref)
            .is_some_and(|base_full_ref| {
                !is_default_branch_ref(&base_full_ref, &default_name, default_full_ref.as_deref())
            });
        let stack_count = if is_named_non_default_branch {
            unresolved
                .ok(
                    "whether this PR is stacked on another",
                    git_rev_list_count(repo_root, &default_ref, &artifact.merge_base_sha),
                )
                .unwrap_or(0)
        } else {
            0
        };
        if stack_count > 0
            && let Some(stack_mb) = unresolved.ok(
                "where the stack left the default branch",
                git_merge_base(repo_root, &default_ref, &artifact.merge_base_sha),
            )
        {
            let all_files = unresolved
                .ok(
                    "foundation files",
                    git_diff_range_name_only(
                        repo_root,
                        &stack_mb,
                        &artifact.merge_base_sha,
                        DEFAULT_MAX_OUTPUT_BYTES,
                    ),
                )
                .unwrap_or_default();
            artifact.is_stacked = true;
            artifact.stack_commits = unresolved
                .ok(
                    "foundation commits",
                    list_lineage_commits(repo_root, &stack_mb, &artifact.merge_base_sha),
                )
                .unwrap_or_default();
            artifact.stack_merge_base_sha = Some(stack_mb);
            artifact.stack_commit_count = stack_count;
            artifact.stack_changed_file_count = all_files.len();
            artifact.stack_changed_files = all_files.into_iter().take(MAX_STACK_FILES).collect();
        }
    }
}

fn is_default_branch_ref(
    base_full_ref: &str,
    default_name: &str,
    default_full_ref: Option<&str>,
) -> bool {
    if default_full_ref == Some(base_full_ref) {
        return true;
    }
    if base_full_ref
        .strip_prefix("refs/heads/")
        .is_some_and(|name| name == default_name)
    {
        return true;
    }
    base_full_ref
        .strip_prefix("refs/remotes/")
        .and_then(|rest| rest.split_once('/'))
        .is_some_and(|(remote, branch)| !remote.is_empty() && branch == default_name)
}

fn list_lineage_commits(
    repo_root: &Path,
    from_ref: &str,
    to_ref: &str,
) -> Result<Vec<LineageCommit>, GitError> {
    let commits = git_log_oneline(repo_root, from_ref, to_ref, MAX_LINEAGE_COMMITS)?;
    Ok(commits
        .into_iter()
        .map(|(short_sha, subject)| LineageCommit { short_sha, subject })
        .collect())
}

fn render_lineage_section(lineage: &LineageArtifact) -> Option<ContextSection> {
    let mut out = String::new();
    if !lineage.merge_base_sha.is_empty() {
        write_lineage(&mut out, lineage);
    }
    if !lineage.unresolved.is_empty() {
        out.push_str("\nGit could not report these facts, so do not assume them:\n");
        for item in &lineage.unresolved {
            let _ = writeln!(out, "- {}", sanitize_line(item));
        }
    }
    (!out.is_empty()).then(|| ContextSection::new(LINEAGE_SECTION_TITLE, out))
}

fn write_lineage(out: &mut String, lineage: &LineageArtifact) {
    let mb = lineage
        .merge_base_sha
        .get(..7)
        .unwrap_or(&lineage.merge_base_sha);
    let head = if lineage.head_sha.is_empty() {
        lineage.head_ref.as_str()
    } else {
        lineage.head_sha.get(..7).unwrap_or(&lineage.head_sha)
    };
    let _ = write!(
        out,
        "Judge this PR only on `{mb}..{head}` ({} {}).",
        lineage.own_commit_count,
        commit_word(lineage.own_commit_count),
    );
    if lineage.behind_base_count > 0 {
        let base = sanitize_line(&lineage.base_ref);
        let verb = if lineage.behind_base_count == 1 {
            "is"
        } else {
            "are"
        };
        let _ = write!(
            out,
            " {} {} landed on `{base}` after the split and {verb} not part of this PR.",
            lineage.behind_base_count,
            commit_word(lineage.behind_base_count),
        );
    }
    out.push('\n');

    if !lineage.own_commits.is_empty() {
        out.push_str("\nThis PR's own commits:\n");
        write_commits(out, &lineage.own_commits, lineage.own_commit_count, "");
    }

    if lineage.is_stacked {
        let _ = writeln!(
            out,
            "\nThe {} foundation {} and files below belong to parent PRs in the stack: use them to check cross-stack contracts, and never report foundation changes as this PR's bugs.",
            lineage.stack_commit_count,
            commit_word(lineage.stack_commit_count),
        );
        write_commits(
            out,
            &lineage.stack_commits,
            lineage.stack_commit_count,
            "foundation ",
        );
        if !lineage.stack_changed_files.is_empty() {
            let files = lineage
                .stack_changed_files
                .iter()
                .map(|p| sanitize_line(p))
                .collect::<Vec<_>>()
                .join(", ");
            if lineage.stack_changed_file_count > lineage.stack_changed_files.len() {
                let _ = writeln!(
                    out,
                    "Foundation files ({}, showing first {}): {files}",
                    lineage.stack_changed_file_count,
                    lineage.stack_changed_files.len()
                );
            } else {
                let _ = writeln!(
                    out,
                    "Foundation files ({}): {files}",
                    lineage.stack_changed_file_count
                );
            }
        }
    }
}

fn write_commits(out: &mut String, commits: &[LineageCommit], total: usize, prefix: &str) {
    for c in commits {
        let _ = writeln!(
            out,
            "- {prefix}{} {}",
            c.short_sha,
            sanitize_line(&c.subject)
        );
    }
    let extra = total.saturating_sub(commits.len());
    if extra > 0 {
        let _ = writeln!(out, "- ... and {extra} more {prefix}commit(s)");
    }
}

const fn commit_word(count: usize) -> &'static str {
    if count == 1 { "commit" } else { "commits" }
}

fn sanitize_line(s: &str) -> String {
    s.replace(['\r', '\n'], " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_default_branch_ref_matches_any_remote_default_branch() {
        assert!(is_default_branch_ref(
            "refs/heads/main",
            "main",
            Some("refs/remotes/origin/main"),
        ));
        assert!(is_default_branch_ref(
            "refs/remotes/origin/main",
            "main",
            Some("refs/heads/main"),
        ));
        assert!(is_default_branch_ref(
            "refs/remotes/upstream/main",
            "main",
            Some("refs/remotes/origin/main"),
        ));
        assert!(is_default_branch_ref(
            "refs/remotes/upstream/release/v1",
            "release/v1",
            None,
        ));
        assert!(!is_default_branch_ref(
            "refs/remotes/upstream/feature/main",
            "main",
            Some("refs/remotes/origin/main"),
        ));
        assert!(!is_default_branch_ref(
            "refs/heads/feature/stack",
            "main",
            Some("refs/remotes/origin/main"),
        ));
        assert!(!is_default_branch_ref("refs/remotes//main", "main", None));
    }

    #[test]
    fn failed_git_lookups_are_reported_instead_of_defaulted() {
        let lineage = gather_lineage(Path::new("/nonexistent/repo"), "main", "HEAD");
        assert!(
            matches!(lineage.unresolved.as_slice(), [fact] if fact.starts_with("merge base: ")),
            "{:?}",
            lineage.unresolved
        );
        let section = render_lineage_section(&lineage).map(|s| format!("{s:?}"));
        assert!(
            section.is_some_and(|text| text.contains("do not assume them")),
            "failed lookups must reach the reviewer"
        );
    }
}
