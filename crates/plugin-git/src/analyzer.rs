//! The analyzer of `triage.git`: facts about what the change takes away, as candidate findings.
//!
//! The gather step proves each fact with git and no model: a file that the change sets back to
//! an older version, a name that the change removes from the whole repository, a test file that
//! it deletes. A fact is not yet a problem: the change can mean to remove the thing. The
//! verifier reads each one against the pull request text and the tickets and decides.

use std::collections::{BTreeMap, BTreeSet};

use triage_git::CodePrDomain;
use triage_git::artifacts::{DiffArtifact, RegressionSurfaceArtifact, StaleFile, WeakenedTest};
use triage_git::diff::FileStatus;
use triage_git::domain::{CodeAnchor, PrFindingExt, PrSeverity, PrSignalKind};
use triage_proto::artifact::{ArtifactReader, ArtifactSpec as _, ContextScope};
use triage_proto::domain::{AnalyzerOutput, ExecutionMode, Finding};
use triage_proto::hooks::StageError;
use triage_proto::keys::{ArtifactKey, Fingerprint, KeyError, PluginId, PluginVersion, RuleId};
use triage_proto::stages::{Analyzer, RunMeta};

use crate::PLUGIN_VERSION;
use crate::blast::{BlastRadiusArtifact, RemovedName};
use crate::decision::count;

/// Plugin identifier of [`RemovalAnalyzer`].
pub const REMOVAL_PLUGIN_ID: &str = "triage.removal";

/// A fact that git proves is certain; whether it is a problem is the verifier's question.
const CONFIDENCE_BPS: u16 = 9_000;

/// Pure-compute analyzer: one candidate finding for each thing that the change takes away.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovalAnalyzer {
    plugin_id: PluginId,
    version: PluginVersion,
}

impl RemovalAnalyzer {
    /// Creates the analyzer.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if the static plugin id or version fails validation.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(REMOVAL_PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
        })
    }

    fn finding(
        &self,
        rule: &str,
        path: &str,
        severity: PrSeverity,
        [title, summary, evidence]: [String; 3],
    ) -> Result<Finding<CodePrDomain>, KeyError> {
        let rule_id = RuleId::from_parts(&self.plugin_id, rule)?;
        Ok(Finding {
            fingerprint: Fingerprint::derive(&rule_id, path, &title),
            rule_id,
            title,
            summary,
            anchor: Some(CodeAnchor::single_line(path.to_owned(), 1)),
            confidence_bps: CONFIDENCE_BPS,
            ext: PrFindingExt {
                kind: PrSignalKind::ProductRisk,
                severity,
                evidence,
                fixes: Vec::new(),
            },
        })
    }

    /// One finding for all the files that the change sets back: they have one cause, a branch
    /// that was built on an old base.
    fn stale(&self, files: &[StaleFile]) -> Result<Option<Finding<CodePrDomain>>, KeyError> {
        let Some(first) = files.first() else {
            return Ok(None);
        };
        let mut undone: BTreeMap<u64, &str> = BTreeMap::new();
        for pr in files.iter().flat_map(|f| &f.undone) {
            undone.insert(pr.number, &pr.title);
        }
        let numbers = undone
            .keys()
            .rev()
            .map(|n| format!("#{n}"))
            .collect::<Vec<_>>()
            .join(", ");
        let titles = undone
            .iter()
            .rev()
            .map(|(n, title)| format!("#{n} ({title})"))
            .collect::<Vec<_>>()
            .join("; ");
        let list = files
            .iter()
            .map(|f| format!("{} is the version of {}", f.path, f.same_as))
            .collect::<Vec<_>>()
            .join("; ");
        self.finding(
            "sets-files-back",
            &first.path,
            PrSeverity::High,
            [
                format!(
                    "The change sets {} back to an older version and undoes {numbers}",
                    count(files.len(), "file")
                ),
                format!(
                    "Each of these files at the head is, byte for byte, an older version of itself on the base branch. What merged into them since is gone: {titles}."
                ),
                format!(
                    "{list}. To verify: `git diff <that commit> <head> -- <path>` prints nothing, and `git show` of each undone pull request shows what the file loses. Dismiss when the pull request text or a ticket asks to undo those changes."
                ),
            ],
        )
        .map(Some)
    }

    /// One finding for each file that loses names that the repository no longer holds.
    fn removed(
        &self,
        path: &str,
        names: &[&RemovedName],
    ) -> Result<Finding<CodePrDomain>, KeyError> {
        let listed = names
            .iter()
            .map(|n| n.label())
            .collect::<Vec<_>>()
            .join(", ");
        let lead = names
            .iter()
            .take(3)
            .map(|n| format!("`{}`", n.name))
            .collect::<Vec<_>>()
            .join(", ");
        self.finding(
            "removes-names",
            path,
            PrSeverity::Medium,
            [
                format!("{path} loses names that nothing at the head holds: {lead}"),
                format!(
                    "The change removes these names, and no line at the head holds them: {listed}. Each one did a job for the files that held it at the base."
                ),
                "To verify: for each name, find what it did at the base (`git grep -n -w <name> <base>`) and what does that job at the head. Dismiss a name when the pull request text or a ticket asks for its removal, or when the head gives the same effect under another name.".to_owned(),
            ],
        )
    }

    /// One finding for all the tests that the change takes away while their code stays.
    fn lost_tests(
        &self,
        tests: &[&WeakenedTest],
    ) -> Result<Option<Finding<CodePrDomain>>, KeyError> {
        let Some(first) = tests.first() else {
            return Ok(None);
        };
        let checks: u32 = tests.iter().map(|t| t.removed_checks).sum();
        let list = tests
            .iter()
            .map(|t| {
                let how = if t.deleted_file { "deleted, " } else { "" };
                format!("{} ({how}{})", t.path, count_checks(t.removed_checks))
            })
            .collect::<Vec<_>>()
            .join("; ");
        self.finding(
            "removes-tests",
            &first.path,
            PrSeverity::Low,
            [
                format!(
                    "The change removes {} from {} and adds none there",
                    count_checks(checks),
                    count(tests.len(), "test file")
                ),
                "The behavior that these checks guarded has no check now, unless another test took them over.".to_owned(),
                format!(
                    "{list}. To verify: read the removed checks at the base (`git show <base>:<path>`), then find the code under test at the head and a test that guards the same behavior. Dismiss a file when its checks moved to another test, or when the pull request text or a ticket asks to remove the code under test."
                ),
            ],
        )
        .map(Some)
    }
}

/// The file that a test file tests, by its name: `a/x.test.ts` tests `a/x.ts`.
fn code_under_test(test_path: &str) -> Option<String> {
    [".test.", ".spec."]
        .iter()
        .find_map(|mark| test_path.rsplit_once(mark))
        .map(|(stem, extension)| format!("{stem}.{extension}"))
}

fn count_checks(n: u32) -> String {
    count(usize::try_from(n).unwrap_or(usize::MAX), "check")
}

impl Analyzer<CodePrDomain> for RemovalAnalyzer {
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
        Ok(vec![
            DiffArtifact::key()?,
            RegressionSurfaceArtifact::key()?,
            BlastRadiusArtifact::key()?,
        ])
    }

    fn analyze(
        &self,
        _meta: &RunMeta<CodePrDomain>,
        artifacts: ArtifactReader<'_>,
    ) -> Result<AnalyzerOutput<CodePrDomain>, StageError> {
        let surface = artifacts
            .get_required::<RegressionSurfaceArtifact>()?
            .payload;
        let blast = artifacts.get_required::<BlastRadiusArtifact>()?.payload;
        let diff = artifacts.get_required::<DiffArtifact>()?.payload;
        let deleted: BTreeSet<&str> = diff
            .diff
            .files
            .iter()
            .filter(|f| f.status == FileStatus::Deleted)
            .filter_map(|f| f.old_path.as_deref())
            .collect();
        let mut by_file: BTreeMap<&str, Vec<&RemovedName>> = BTreeMap::new();
        for name in blast.removed_names.iter().filter(|n| n.is_shared()) {
            by_file.entry(&name.path).or_default().push(name);
        }
        let lost: Vec<&WeakenedTest> = surface
            .weakened_tests
            .iter()
            .filter(|t| t.removed_checks > 0 && t.added_checks == 0)
            // A test that goes away with its code is part of that removal, not a loss of its
            // own.
            .filter(|t| {
                !code_under_test(&t.path).is_some_and(|code| deleted.contains(code.as_str()))
            })
            .collect();
        let findings = self
            .stale(&surface.stale_files)
            .transpose()
            .into_iter()
            .chain(
                by_file
                    .iter()
                    .map(|(path, names)| self.removed(path, names)),
            )
            .chain(self.lost_tests(&lost).transpose())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| StageError::execution("analyze", e.to_string()))?;
        // No finding means that the change takes nothing away that git can prove: report it as
        // skipped, so a run whose model lenses all fail still fails closed.
        let skipped = findings.is_empty();
        Ok(AnalyzerOutput {
            plugin_id: self.plugin_id.clone(),
            plugin_version: self.version.clone(),
            execution_mode: ExecutionMode::PureCompute,
            findings,
            ruled_out: Vec::new(),
            notes: Vec::new(),
            skipped,
        })
    }
}
