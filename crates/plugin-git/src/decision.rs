//! The four decision sections (Blast Radius, Size and Fit, Change Risk, Review Routing), built
//! from one read of the git history. They state measured facts that help a person decide to
//! merge, fix, split or ask someone. They give no score: the model and the person judge.

use std::collections::BTreeMap;
use std::path::Path;

use triage_git::diff::{FileStatus, ParsedDiff, is_lockfile};

use crate::blast::{BlastRadiusArtifact, gather_blast_radius};
use crate::git_read::{commits_between, commits_touching, files_at, merged_changes};
use crate::risk::{ChangeRiskArtifact, gather_change_risk};
use crate::routing::{ReviewRoutingArtifact, gather_routing};
use crate::size::{SizeFitArtifact, measure_size};

/// Earlier commits to the changed files that are read.
const MAX_FILE_COMMITS: usize = 400;
/// Earlier merged changes whose size is compared with this change.
const MAX_MERGED_CHANGES: usize = 300;
const MAX_OWN_COMMITS: usize = 200;

/// A number with its noun, as `1 file` or `3 files`.
pub(crate) fn count(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// The payloads of the four decision sections.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DecisionFacts {
    pub(crate) blast: BlastRadiusArtifact,
    pub(crate) size: SizeFitArtifact,
    pub(crate) risk: ChangeRiskArtifact,
    pub(crate) routing: ReviewRoutingArtifact,
}

/// Measures the decision facts of `diff`, the change that the pull request `title` names. A git
/// read that fails leaves its facts marked as not measured.
#[must_use]
pub(crate) fn gather_decision_facts(
    repo_root: &Path,
    diff_base: &str,
    head_ref: &str,
    title: &str,
    diff: &ParsedDiff,
) -> DecisionFacts {
    // Each changed file, under its old and its new name, with the lines this change edits in it.
    let mut changed: BTreeMap<&str, u32> = BTreeMap::new();
    let mut paths: Vec<&str> = Vec::new();
    for file in &diff.files {
        let lines = file.additions.saturating_add(file.deletions);
        let (old, new) = (file.old_path.as_deref(), file.new_path.as_deref());
        for path in [old, new].into_iter().flatten().filter(|p| !is_lockfile(p)) {
            changed.insert(path, lines);
        }
        if let Some(path) = old.or(new).filter(|p| !is_lockfile(p))
            && file.status != FileStatus::Added
        {
            paths.push(path);
        }
    }

    let touching = commits_touching(repo_root, diff_base, &paths, MAX_FILE_COMMITS);
    let merged = merged_changes(repo_root, diff_base, MAX_MERGED_CHANGES);
    let own = commits_between(repo_root, diff_base, head_ref, MAX_OWN_COMMITS);
    let base_files = files_at(repo_root, diff_base);

    DecisionFacts {
        blast: gather_blast_radius(
            repo_root,
            diff_base,
            head_ref,
            diff,
            touching.as_deref(),
            &changed,
        ),
        size: measure_size(diff, title, merged.as_deref(), base_files.as_deref()),
        risk: gather_change_risk(touching.as_deref(), &changed),
        routing: gather_routing(touching.as_deref(), own.as_deref(), &changed),
    }
}
