//! Skeptic verifier backend with deterministic 25-line source excerpt pre-loading,
//! shell reproduction and individual verdicts.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use triage_git::CodePrDomain;
use triage_git::artifacts::DiffArtifact;
use triage_git::domain::{CodeAnchor, PrSignalKind};
use triage_git::extract_line_window;
use triage_git::git::{
    DEFAULT_MAX_OUTPUT_BYTES, git_resolve_diff_base, git_show_bounded, read_line_window_bounded,
};
use triage_llm::{AgentLoopConfig, LlmClient, agent_cli};
use triage_proto::artifact::ContextScope;
use triage_proto::builtin::verifier::{
    FindingVerdict, VerifierBackend, VerifierDecision, VerifierError,
};
use triage_proto::domain::Finding;
use triage_proto::isolation::Isolation;
use triage_proto::keys::Fingerprint;
use triage_proto::stages::ReadOnlyContext;

use crate::sections::build_full_system_prompt;

/// Default line radius pre-loaded around every cited finding anchor (`+/- 25` lines).
pub const VERIFIER_EXCERPT_RADIUS: u32 = 25;

/// LLM-backed [`VerifierBackend`] paired with L0's [`triage_proto::builtin::verifier::SkepticVerifierPostHook`].
#[derive(Debug, Clone)]
pub struct LlmSkepticVerifierBackend {
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    agent_config: AgentLoopConfig,
    system_base: String,
    excerpt_radius: u32,
    max_file_bytes: usize,
}

#[cfg_attr(
    not(feature = "native"),
    expect(dead_code, reason = "only the native verifier reads these fields")
)]
#[derive(Clone, Copy)]
struct ExcerptSource<'a> {
    repo_root: &'a Path,
    head_ref: Option<&'a str>,
    base_ref: Option<&'a str>,
    radius: u32,
    max_file_bytes: usize,
}

#[derive(Debug)]
struct Verdicts {
    candidates: BTreeMap<usize, Fingerprint>,
    pending: BTreeSet<usize>,
    filed: Vec<FindingVerdict>,
}

impl agent_cli::Commands for Verdicts {
    fn help(&self) -> &'static str {
        "verdict ID keep|dismiss 'REASON'"
    }
    fn pending(&self) -> Option<String> {
        self.pending
            .first()
            .map(|id| format!("File triage verdict {id} keep|dismiss 'reason' next."))
    }
    fn identifiable(&self, original: &[&str]) -> bool {
        self.retry_target(original).is_some()
    }
    fn retry_target(&self, args: &[&str]) -> Option<String> {
        let ["verdict", id, ..] = args else {
            return None;
        };
        self.candidates
            .contains_key(&id.parse().ok()?)
            .then(|| format!("verdict {id}"))
    }
    fn submit(&mut self, args: &[&str]) -> Result<(), String> {
        let ["verdict", id, decision, reason] = args else {
            return Err(self.help().into());
        };
        let number = id
            .parse::<usize>()
            .map_err(|_| "Use a numbered candidate.")?;
        if reason.trim().is_empty() {
            return Err("Give the evidence for this decision.".into());
        }
        let decision = match *decision {
            "keep" => VerifierDecision::Keep {
                reason: (*reason).into(),
            },
            "dismiss" => VerifierDecision::Dismiss {
                reason: (*reason).into(),
            },
            _ => return Err(self.help().into()),
        };
        // Preserve conflicting submissions for the protocol's duplicate verdict check.
        let fingerprint = self
            .candidates
            .get(&number)
            .ok_or("Use a listed candidate ID.")?
            .clone();
        self.pending.remove(&number);
        self.filed.push(FindingVerdict {
            fingerprint,
            decision,
        });
        Ok(())
    }
}

impl LlmSkepticVerifierBackend {
    #[must_use]
    pub fn from_agent_config(
        client: Arc<dyn LlmClient>,
        isolation: Arc<dyn Isolation>,
        agent_config: AgentLoopConfig,
    ) -> Self {
        Self {
            client,
            isolation,
            agent_config,
            system_base: include_str!("context.txt").to_owned(),
            excerpt_radius: VERIFIER_EXCERPT_RADIUS,
            max_file_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }

    #[must_use]
    pub fn with_system_base(mut self, system_base: impl Into<String>) -> Self {
        self.system_base = system_base.into();
        self
    }

    #[must_use]
    pub fn with_agent_config(mut self, config: AgentLoopConfig) -> Self {
        self.agent_config = config;
        self
    }
}

const SHELL_GUIDANCE: &str = "Use the numbered excerpts and supplied documents to test the claim independently. If they settle it, file directly. Inspect only missing evidence. Cite evidence for each ID exactly once in the same shell call, e.g. triage verdict 1 keep 'reason' && triage verdict 2 dismiss 'reason' --done.";
fn build_pass_a_instructions() -> String {
    let sources = "the pre-loaded source excerpts, shared diff, linked documents and the workspace";
    format!(
        "### Skeptic Verifier Task\n\
         You are acting as the Triage Skeptic Verifier.\n\
         Verify every candidate finding below against {sources}.\n\
         Keep a demonstrated defect, regression or risk even if it is intentional, rare or costly to fix. State the trigger, consequence and uncertainty. Policy determines priority and blocking.\n\
         For intent, compare the PR and commit messages (git log --format=%B BASE..HEAD using the supplied revisions) with the supplied decisions. A broad title cannot expand explicit scope. Keep a documented conflict as an open question unless evidence resolves it. Proposing a change does not itself supersede an earlier decision.\n\
         Keep verified defects on lines the pull request adds, rewrites, refactors, moves, or newly relies on, even if a similar bug also existed before; dismiss as pre-existing only when the buggy code is completely untouched and unrelated to the pull request's changes.\n\
         Never dismiss concrete SSRF, XSS, reachable nil or null dereferences, auth or permission gaps, or leaked or orphaned state solely because an admin configures the input, a background job might eventually clean it up, or current callers happen not to pass nil yet when the function signature or contract permits nullable input.\n\
         Dismiss a finding ONLY when:\n\
         1. Concrete evidence disproves the claim or proves the code path is impossible to reach, or the buggy code is completely untouched and unrelated to the pull request's changes.\n\
         2. It reports the exact same root cause in the same file or symbol as a stronger kept finding (keep the single strongest copy with the highest severity and most precise anchor and evidence, dismiss the duplicate with reason \"Duplicate of #<kept-id>: <same defect>\", never collapse distinct broken files into one coarse summary finding, and keep distinct root-cause mechanisms separate).\n\
         3. The claim lacks supporting evidence. Identify the missing trigger, consequence or requirement. Explicitly check for a change to existing callers or defaults before dismissing it.\n\
         Before claiming a standard-library, runtime, or framework API does not exist or fails at runtime, check the repository's pinned runtime and lockfiles (such as `.python-version`, `pyproject.toml`, `package.json`, `Gemfile.lock`, `go.mod`, `Cargo.toml`) rather than assuming the sandbox's installed interpreter version matches the repo.\n\
         Before keeping a missing-guard, missing-auth, or wrong-order claim, check the enclosing function and file-level guards (such as controller filters, early returns, or feature flags) outside the pre-loaded 25-line excerpt.\n\
         When a candidate makes a claim about a framework adapter, feature flag, or sibling file, read that file to verify the claim before keeping.\n\
         {SHELL_GUIDANCE}"
    )
}

fn build_pass_b_instructions(kept_pass_a: &[String]) -> String {
    let sources = "the source excerpts, shared diff and workspace";
    let kept_block = if kept_pass_a.is_empty() {
        String::new()
    } else {
        let mut s = String::from(
            "Already kept Pass A findings (read-only; dismiss a `churn_bloat` candidate only when it duplicates the exact same defect already kept below, using reason \"Overlaps kept core finding: <title>\", and keep distinct high-risk churn or maintenance drag even when it touches the same file):\n",
        );
        for item in kept_pass_a {
            let _ = writeln!(s, "- {item}");
        }
        s
    };

    format!(
        "### Skeptic Verifier Task (Churn & Bloat Pass)\n\
         You are acting as the Triage Skeptic Verifier reviewing `churn_bloat` candidates.\n\
         Verify each candidate on disk against {sources} and keep evidence of a concrete maintenance burden (dead production exports or modules, verbatim multi-line duplicate logic, test-only production hooks, or unrequested scaffolding), including distinct high-risk churn or maintenance drag that touches the same file as a kept Pass A defect.\n\
         {kept_block}\
         Dismiss a candidate when it is disproved on disk, duplicates the exact same defect already kept in Pass A (reason \"Overlaps kept core finding: <title>\"), duplicates a stronger kept churn candidate in this pass (reason \"Duplicate of #<kept-id>: <same issue>\"), or lacks a concrete maintenance consequence. State the evidence independently of the effort to fix it.\n\
         {SHELL_GUIDANCE}"
    )
}

type CandidateList<'a> = Vec<(usize, &'a Finding<CodePrDomain>)>;

fn partition_candidates(
    findings: &[Finding<CodePrDomain>],
) -> (CandidateList<'_>, CandidateList<'_>) {
    let mut seen = BTreeSet::new();
    let mut core = Vec::new();
    let mut churn = Vec::new();
    for f in findings {
        if !seen.insert(&f.fingerprint) {
            continue;
        }
        if f.ext.kind == PrSignalKind::ChurnBloat {
            churn.push((churn.len().saturating_add(1), f));
        } else {
            core.push((core.len().saturating_add(1), f));
        }
    }
    (core, churn)
}

fn format_kept_core_findings(
    core_candidates: &[(usize, &Finding<CodePrDomain>)],
    verdicts: &[FindingVerdict],
) -> Vec<String> {
    let kept_fps: BTreeSet<&Fingerprint> = verdicts
        .iter()
        .filter(|v| matches!(v.decision, VerifierDecision::Keep { .. }))
        .map(|v| &v.fingerprint)
        .collect();
    core_candidates
        .iter()
        .filter(|(_, f)| kept_fps.contains(&f.fingerprint))
        .map(|(_, f)| {
            let loc = f.anchor.as_ref().map_or_else(
                || "unanchored".to_owned(),
                |a| format!("{}:{}", a.path, a.start_line),
            );
            format!("[{}] {loc} {}", f.ext.severity.as_str(), f.title)
        })
        .collect()
}

fn read_verifier_excerpt(
    source: &ExcerptSource<'_>,
    anchor: &CodeAnchor,
) -> Result<String, String> {
    let normalized_anchor = CodeAnchor {
        path: anchor.path.trim().trim_start_matches("./").to_owned(),
        start_line: anchor.start_line,
        end_line: anchor.end_line,
    };
    // Read git object at head_ref (falling back to base_ref for deleted files) without falling back to disk so historical reviews never leak stale working-tree lines.
    if let Some(rev) = source.head_ref.map(str::trim).filter(|rev| !rev.is_empty()) {
        let primary = git_show_bounded(
            source.repo_root,
            rev,
            &normalized_anchor.path,
            source.max_file_bytes,
        )
        .and_then(|blob| extract_line_window(&blob, &normalized_anchor, source.radius));
        if primary.is_ok() {
            return primary.map_err(|err| err.to_string());
        }
        if let Some(base) = source
            .base_ref
            .map(str::trim)
            .filter(|b| !b.is_empty() && *b != rev)
            && let Ok(excerpt) = git_show_bounded(
                source.repo_root,
                base,
                &normalized_anchor.path,
                source.max_file_bytes,
            )
            .and_then(|blob| extract_line_window(&blob, &normalized_anchor, source.radius))
        {
            return Ok(excerpt);
        }
        return primary.map_err(|err| err.to_string());
    }
    read_line_window_bounded(
        source.repo_root,
        &normalized_anchor,
        source.radius,
        source.max_file_bytes,
    )
    .map_err(|err| err.to_string())
}

fn markdown_code_fence(body: &str) -> String {
    let mut max_run = 0usize;
    let mut current = 0usize;
    for ch in body.chars() {
        if ch == '`' {
            current = current.saturating_add(1);
            max_run = max_run.max(current);
        } else {
            current = 0;
        }
    }
    "`".repeat(max_run.saturating_add(1).max(3))
}

fn render_verifier_evidence_pack(
    source: &ExcerptSource<'_>,
    candidates: &[(usize, &Finding<CodePrDomain>)],
) -> String {
    let mut out = String::with_capacity(candidates.len().saturating_mul(512));
    out.push_str("# Candidate Findings & Pre-Loaded Source Excerpts\n");
    for &(id, f) in candidates {
        let _ = write!(
            out,
            "\n## Candidate #{id}\n- id: {id}\n- kind: {}\n- rule_id: {}\n- severity: {:?}\n\
             - confidence_bps: {}\n- title: {}\n- summary: {}\n",
            f.ext.kind.as_str(),
            f.rule_id,
            f.ext.severity,
            f.confidence_bps
                .map_or_else(|| "unknown".to_owned(), |n| n.to_string()),
            f.title,
            f.summary
        );
        for item in &f.ext.evidence {
            if let Some(name) = item
                .data
                .get("filename")
                .filter(|_| item.data.get("file").is_some())
            {
                let _ = writeln!(
                    out,
                    "- attached file ({}): {name} (contents not shown)",
                    item.kind
                );
            } else {
                let _ = writeln!(out, "- evidence: {item}", item = serde_json::json!(item));
            }
        }
        match &f.anchor {
            Some(anchor) => {
                let _ = writeln!(
                    out,
                    "- anchor: {}:{}..={}",
                    anchor.path, anchor.start_line, anchor.end_line
                );
                match read_verifier_excerpt(source, anchor) {
                    Ok(excerpt) => {
                        let fence = markdown_code_fence(&excerpt);
                        let nl = if excerpt.ends_with('\n') { "" } else { "\n" };
                        let _ = write!(out, "{fence}text\n{excerpt}{nl}{fence}\n");
                    }
                    Err(err) => {
                        let _ = writeln!(out, "- excerpt_error: {err}");
                    }
                }
            }
            None => out.push_str("- anchor: (unanchored)\n"),
        }
    }
    out
}

impl LlmSkepticVerifierBackend {
    fn run_pass(
        &self,
        system_prompt: &str,
        map_details: &Arc<str>,
        user_prompt: &str,
        candidates: &[(usize, &Finding<CodePrDomain>)],
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        let commands = Verdicts {
            candidates: candidates
                .iter()
                .map(|(id, f)| (*id, f.fingerprint.clone()))
                .collect(),
            pending: candidates.iter().map(|(id, _)| *id).collect(),
            filed: Vec::new(),
        };
        let (verdicts, stopped) = agent_cli::run(
            Arc::clone(&self.client),
            Arc::clone(&self.isolation),
            system_prompt,
            user_prompt,
            &AgentLoopConfig {
                gathered_from: Some(self.system_base.trim_end_matches('\n').len()),
                map_details: Arc::clone(map_details),
                ..self.agent_config.clone()
            },
            commands,
        )
        .map_err(|e| VerifierError::new(e.to_string()))?;
        if let Some(err) = stopped {
            return Err(VerifierError::new(err.to_string()));
        }
        Ok(verdicts.filed)
    }
}

impl VerifierBackend<CodePrDomain> for LlmSkepticVerifierBackend {
    fn verify(
        &self,
        findings: &[Finding<CodePrDomain>],
        ctx: &ReadOnlyContext<CodePrDomain>,
    ) -> Result<Vec<FindingVerdict>, VerifierError> {
        let (core_candidates, churn_candidates) = partition_candidates(findings);
        if core_candidates.is_empty() && churn_candidates.is_empty() {
            return Ok(Vec::new());
        }
        let reader = ctx.view(ContextScope::Full);
        let details = self
            .agent_config
            .render_map_details(reader)
            .map_err(|err| VerifierError::new(err.to_string()))?;
        let system_prompt = if let Ok(diff) = reader.get_required::<DiffArtifact>() {
            build_full_system_prompt(&self.system_base, &diff.payload, reader).map_err(|err| {
                VerifierError::new(format!("failed to build verifier context: {err}"))
            })?
        } else {
            self.system_base.clone()
        };
        let resolved_base = git_resolve_diff_base(
            &ctx.review().repo_root,
            &ctx.review().base_ref,
            &ctx.review().head_ref,
        );
        let source = ExcerptSource {
            repo_root: &ctx.review().repo_root,
            head_ref: Some(ctx.review().head_ref.as_str()),
            base_ref: Some(resolved_base.as_str()),
            radius: self.excerpt_radius,
            max_file_bytes: self.max_file_bytes,
        };
        let mut all_verdicts =
            Vec::with_capacity(core_candidates.len().saturating_add(churn_candidates.len()));
        let mut kept_pass_a = Vec::new();

        if !core_candidates.is_empty() {
            let evidence = render_verifier_evidence_pack(&source, &core_candidates);
            let prompt = format!("{}\n\n{evidence}", build_pass_a_instructions());
            let pass_a = self.run_pass(&system_prompt, &details, &prompt, &core_candidates)?;
            kept_pass_a = format_kept_core_findings(&core_candidates, &pass_a);
            all_verdicts.extend(pass_a);
        }

        if !churn_candidates.is_empty() {
            let evidence = render_verifier_evidence_pack(&source, &churn_candidates);
            let prompt = format!("{}\n\n{evidence}", build_pass_b_instructions(&kept_pass_a));
            let pass_b = self.run_pass(&system_prompt, &details, &prompt, &churn_candidates)?;
            all_verdicts.extend(pass_b);
        }

        Ok(all_verdicts)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn run_test_git(root: &Path, args: &[&str]) -> Result<String, Box<dyn std::error::Error>> {
        let out = Command::new("git")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .arg("-C")
            .arg(root)
            .args(args)
            .output()?;
        if !out.status.success() {
            return Err(format!(
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            )
            .into());
        }
        Ok(String::from_utf8(out.stdout)?.trim().to_owned())
    }

    #[test]
    fn read_verifier_excerpt_errors_instead_of_reading_working_tree_when_missing_at_head_ref()
    -> Result<(), Box<dyn std::error::Error>> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = std::env::temp_dir().join(format!(
            "triage-verifier-head-ref-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(root.join("src"))?;

        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            run_test_git(&root, &["init"])?;
            run_test_git(&root, &["config", "user.name", "Triage Test"])?;
            run_test_git(&root, &["config", "user.email", "triage@example.com"])?;
            fs::write(root.join("src/tracked.rs"), "pub fn tracked() {}\n")?;
            fs::write(root.join("src/deleted.rs"), "pub fn removed_fn() {}\n")?;
            run_test_git(&root, &["add", "-A"])?;
            run_test_git(&root, &["commit", "-m", "initial"])?;
            let base_sha = run_test_git(&root, &["rev-parse", "HEAD"])?;

            fs::remove_file(root.join("src/deleted.rs"))?;
            run_test_git(&root, &["add", "-A"])?;
            run_test_git(&root, &["commit", "-m", "delete file"])?;
            let head_sha = run_test_git(&root, &["rev-parse", "HEAD"])?;

            let git_source = ExcerptSource {
                repo_root: &root,
                head_ref: Some(&head_sha),
                base_ref: Some(&base_sha),
                radius: 5,
                max_file_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            };
            let disk_source = ExcerptSource {
                repo_root: &root,
                head_ref: None,
                base_ref: None,
                radius: 5,
                max_file_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            };

            // Deleted file absent at head_ref falls back cleanly to base_ref.
            let deleted_anchor = CodeAnchor::single_line("src/deleted.rs", 1);
            let deleted_excerpt = read_verifier_excerpt(&git_source, &deleted_anchor)?;
            assert_eq!(deleted_excerpt, "1: pub fn removed_fn() {}");

            // Exists on disk in working tree, but NOT in committed head_ref or base_ref.
            fs::write(root.join("src/untracked.rs"), "pub fn stale_disk() {}\n")?;
            let anchor = CodeAnchor::single_line("src/untracked.rs", 1);

            let with_head_ref = read_verifier_excerpt(&git_source, &anchor);
            assert!(
                with_head_ref.is_err(),
                "expected error when file is absent at head_ref and base_ref, got {with_head_ref:?}"
            );

            let without_head_ref = read_verifier_excerpt(&disk_source, &anchor)?;
            assert_eq!(without_head_ref, "1: pub fn stale_disk() {}");

            // Leading whitespace and repeated `./` normalize cleanly while absolute and `..` paths fail closed.
            let dot_slash = CodeAnchor::single_line("  ././src/tracked.rs  ", 1);
            let tracked_excerpt = read_verifier_excerpt(&git_source, &dot_slash)?;
            assert_eq!(tracked_excerpt, "1: pub fn tracked() {}");

            for unsafe_path in ["/etc/passwd", "  /etc/passwd  ", "../escape.rs"] {
                let bad = CodeAnchor::single_line(unsafe_path, 1);
                assert!(
                    read_verifier_excerpt(&git_source, &bad).is_err(),
                    "unsafe path '{unsafe_path}' must be rejected at head_ref"
                );
                assert!(
                    read_verifier_excerpt(&disk_source, &bad).is_err(),
                    "unsafe path '{unsafe_path}' must be rejected on working tree"
                );
            }
            assert_eq!(markdown_code_fence("plain code"), "```");
            assert_eq!(
                markdown_code_fence("/// ```rust\nfn x() {}\n/// ```"),
                "````"
            );
            Ok(())
        })();

        let _ = fs::remove_dir_all(&root);
        result
    }
}
