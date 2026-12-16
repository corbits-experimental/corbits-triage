#![cfg(feature = "native")]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use triage_git::CodePrDomain;
use triage_git::artifacts::{
    ChangedFileEntry, ChangedFilesArtifact, DiffArtifact, DocsBundleArtifact, FlowchartArtifact,
};
use triage_git::diff::{
    DiffHunk, DiffLineKind, FileStatus, ParsedDiff, is_line_in_diff_hunks, parse_unified_diff,
};
use triage_git::domain::{
    CodeAnchor, CodeFix, LinkedDoc, PrBlockingPolicy, PrDeliveryMode, PrFindingExt, PrOutcome,
    PrPolicyExt, PrPolicyPatch, PrSeverity, PrSignalKind, apply_pr_policy_patch,
};
use triage_git::git::{
    DEFAULT_MAX_OUTPUT_BYTES, GitError, git_detect_default_branch, git_diff, git_diff_bounded,
    git_diff_parsed, git_diff_summary_parsed, git_grep_bounded, git_resolve_diff_base,
    git_rev_parse, git_show, git_show_bounded, read_line_window, read_line_window_bounded,
};
use triage_proto::artifact::{ArtifactSpec, ContextScope, StoreError, TypedBlobStore};
use triage_proto::domain::{GateMode, Policy, PolicyError, PolicyProposal};
use triage_proto::keys::{PluginId, PluginVersion};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_git(repo: &Path, args: &[&str]) -> TestResult {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(())
}

fn setup_sample_repo(repo: &Path) -> Result<(String, String), Box<dyn std::error::Error>> {
    run_git(repo, &["init", "-q"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    let src = repo.join("src");
    fs::create_dir_all(&src)?;

    let mut base_lib = String::new();
    for line_no in 1..=20 {
        writeln!(base_lib, "pub fn f{line_no}() -> u32 {{ {line_no} }}")?;
    }
    fs::write(src.join("lib.rs"), &base_lib)?;
    fs::write(src.join("old.rs"), "pub fn obsolete() {}\n")?;
    fs::write(src.join("keep.rs"), "pub const VERSION: u32 = 1;\n")?;

    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "base commit"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    // Modify line 10 and add lines including `--` / `++` markers inside hunk.
    let head_lib = base_lib.replace(
        "pub fn f10() -> u32 { 10 }\n",
        "pub fn f10() -> u32 {\n    // -- marker inside hunk\n    // ++ marker inside hunk\n    100\n}\n",
    );
    fs::write(src.join("lib.rs"), head_lib)?;
    fs::remove_file(src.join("old.rs"))?;
    fs::rename(src.join("keep.rs"), src.join("renamed.rs"))?;
    fs::write(
        src.join("added.rs"),
        "pub fn brand_new() -> bool { true }\n",
    )?;

    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "head commit"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    Ok((base_sha, head_sha))
}

#[test]
fn real_git_repo_diff_parse_show_and_anchor_validation() -> TestResult {
    let tmp = TempDir::new("triage-git-repo")?;
    let (base_sha, head_sha) = setup_sample_repo(tmp.path())?;
    assert_ne!(base_sha, head_sha);

    let base_old = git_show(tmp.path(), &base_sha, "src/old.rs")?;
    assert_eq!(base_old, "pub fn obsolete() {}\n");

    let parsed = git_diff_parsed(tmp.path(), &base_sha, &head_sha)?;
    assert_eq!(parsed.files.len(), 4);

    let added = parsed
        .files
        .iter()
        .find(|f| f.new_path.as_deref() == Some("src/added.rs"))
        .ok_or("missing src/added.rs in parsed diff")?;
    assert_eq!(added.status, FileStatus::Added);
    assert_eq!(added.old_path, None);
    assert_eq!(added.additions, 1);
    assert_eq!(added.deletions, 0);

    let deleted = parsed
        .files
        .iter()
        .find(|f| f.old_path.as_deref() == Some("src/old.rs"))
        .ok_or("missing src/old.rs in parsed diff")?;
    assert_eq!(deleted.status, FileStatus::Deleted);
    assert_eq!(deleted.new_path, None);
    assert_eq!(deleted.deletions, 1);

    let renamed = parsed
        .files
        .iter()
        .find(|f| f.new_path.as_deref() == Some("src/renamed.rs"))
        .ok_or("missing src/renamed.rs in parsed diff")?;
    assert_eq!(renamed.status, FileStatus::Renamed);
    assert_eq!(renamed.old_path.as_deref(), Some("src/keep.rs"));

    let modified = parsed
        .files
        .iter()
        .find(|f| f.new_path.as_deref() == Some("src/lib.rs"))
        .ok_or("missing src/lib.rs in parsed diff")?;
    assert_eq!(modified.status, FileStatus::Modified);
    assert_eq!(modified.additions, 5);
    assert_eq!(modified.deletions, 1);
    assert_eq!(modified.hunks.len(), 1);
    let hunk = modified
        .hunks
        .first()
        .ok_or("missing hunk for src/lib.rs")?;
    assert!(
        hunk.lines
            .iter()
            .any(|l| l.kind == DiffLineKind::Added && l.content.contains("-- marker"))
    );

    // Anchor inside the modified hunk passes; lines far outside fail.
    assert!(is_line_in_diff_hunks(
        &parsed,
        &CodeAnchor {
            path: "src/lib.rs".to_owned(),
            start_line: 10,
            end_line: 14,
        }
    ));
    assert!(!is_line_in_diff_hunks(
        &parsed,
        &CodeAnchor::single_line("src/lib.rs", 1)
    ));
    assert!(!is_line_in_diff_hunks(
        &parsed,
        &CodeAnchor::single_line("src/lib.rs", 0)
    ));
    assert!(!is_line_in_diff_hunks(
        &parsed,
        &CodeAnchor {
            path: "src/lib.rs".to_owned(),
            start_line: 12,
            end_line: 11,
        }
    ));
    assert!(!is_line_in_diff_hunks(
        &parsed,
        &CodeAnchor::single_line("src/old.rs", 1)
    ));

    // Bounded stdout limit enforcement.
    let raw = git_diff(tmp.path(), &base_sha, &head_sha)?;
    assert!(raw.len() > 64);
    let err = git_diff_bounded(tmp.path(), &base_sha, &head_sha, 32);
    assert!(matches!(
        err,
        Err(GitError::OutputLimitExceeded { limit: 32 })
    ));

    // ParsedDiff serde round-trip on live diff output.
    let bytes = serde_json::to_vec(&parsed)?;
    let decoded: ParsedDiff = serde_json::from_slice(&bytes)?;
    assert_eq!(decoded, parsed);
    Ok(())
}

#[test]
fn git_ref_path_hardening_and_cat_file_blob_rejection() -> TestResult {
    let tmp = TempDir::new("triage-git-hardening")?;
    let (base_sha, head_sha) = setup_sample_repo(tmp.path())?;
    let expected = git_diff_parsed(tmp.path(), &base_sha, &head_sha)?;

    // Option/range/colon/dot injection rejected across rev-parse, diff, and show.
    for bad_ref in ["--all", "HEAD..HEAD", ":/", ":0", ".main", "main."] {
        assert!(matches!(
            git_rev_parse(tmp.path(), bad_ref),
            Err(GitError::InvalidRef { .. })
        ));
        assert!(matches!(
            git_diff(tmp.path(), bad_ref, &head_sha),
            Err(GitError::InvalidRef { .. })
        ));
        assert!(matches!(
            git_show_bounded(tmp.path(), bad_ref, "src/lib.rs", 4096),
            Err(GitError::InvalidRef { .. })
        ));
    }

    // Current-directory path components rejected.
    for bad_path in [".", "./src/lib.rs", "src/."] {
        assert!(matches!(
            git_show_bounded(tmp.path(), &head_sha, bad_path, 4096),
            Err(GitError::PathTraversal { .. })
        ));
    }

    // `git_show_bounded` strictly reads blobs via `cat-file blob` and rejects trees/directories.
    assert!(matches!(
        git_show_bounded(tmp.path(), &head_sha, "src", 4096),
        Err(GitError::CommandFailed { .. })
    ));

    // Non-default repo diff config does not break deterministic `a/` and `b/` parsing.
    run_git(tmp.path(), &["config", "diff.noprefix", "true"])?;
    run_git(tmp.path(), &["config", "diff.mnemonicPrefix", "true"])?;
    let parsed_with_custom_cfg = git_diff_parsed(tmp.path(), &base_sha, &head_sha)?;
    assert_eq!(parsed_with_custom_cfg, expected);

    Ok(())
}

#[test]
fn read_line_window_extracts_context_and_blocks_traversal() -> TestResult {
    let workspace = TempDir::new("triage-git-window")?;
    let repo = workspace.path().join("repo");
    fs::create_dir_all(repo.join("src"))?;
    let outside = workspace.path().join("secret.txt");
    fs::write(&outside, "TOP_SECRET_OUTSIDE_REPO\n")?;

    let mut content = String::new();
    for i in 1..=30 {
        writeln!(content, "line-{i}")?;
    }
    fs::write(repo.join("src/app.rs"), &content)?;

    let excerpt = read_line_window(&repo, &CodeAnchor::single_line("src/app.rs", 15), 2)?;
    assert_eq!(
        excerpt,
        "13: line-13\n14: line-14\n15: line-15\n16: line-16\n17: line-17"
    );

    // Rejects `..`, absolute paths, NUL bytes, invalid ranges, and oversized files.
    assert!(matches!(
        read_line_window(&repo, &CodeAnchor::single_line("../secret.txt", 1), 5),
        Err(GitError::PathTraversal { .. })
    ));
    assert!(matches!(
        read_line_window(
            &repo,
            &CodeAnchor::single_line(outside.to_string_lossy().into_owned(), 1),
            5
        ),
        Err(GitError::PathTraversal { .. })
    ));
    assert!(matches!(
        read_line_window(&repo, &CodeAnchor::single_line(".", 1), 5),
        Err(GitError::PathTraversal { .. })
    ));
    assert!(matches!(
        read_line_window(&repo, &CodeAnchor::single_line("src", 1), 5),
        Err(GitError::PathTraversal { .. })
    ));
    assert!(matches!(
        read_line_window(&repo, &CodeAnchor::single_line("src/app.rs", 0), 5),
        Err(GitError::InvalidLineRange { .. })
    ));
    assert!(matches!(
        read_line_window_bounded(&repo, &CodeAnchor::single_line("src/app.rs", 1), 2, 16),
        Err(GitError::OutputLimitExceeded { limit: 16 })
    ));

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, repo.join("src/escape_link.rs"))?;
        assert!(matches!(
            read_line_window(&repo, &CodeAnchor::single_line("src/escape_link.rs", 1), 5),
            Err(GitError::PathTraversal { .. })
        ));
    }

    Ok(())
}

#[test]
fn domain_codecs_and_policy_patches_round_trip() -> TestResult {
    let anchor = CodeAnchor {
        path: "src/auth.rs".to_owned(),
        start_line: 40,
        end_line: 44,
    };
    assert_eq!(
        serde_json::from_slice::<CodeAnchor>(&serde_json::to_vec(&anchor)?)?,
        anchor
    );

    let ext = PrFindingExt {
        kind: PrSignalKind::ProductRisk,
        severity: PrSeverity::High,
        evidence: "unverified JWT signature".to_owned(),
        fixes: vec![CodeFix {
            description: "Verify signature before decoding claims".to_owned(),
            replacement: "verify_jwt(&token, &key)?;".to_owned(),
        }],
    };
    assert_eq!(
        serde_json::from_slice::<PrFindingExt>(&serde_json::to_vec(&ext)?)?,
        ext
    );
    assert!(PrSignalKind::Defect < PrSignalKind::IntentDrift);
    assert!(PrSignalKind::IntentDrift < PrSignalKind::ProductRisk);
    assert!(PrSignalKind::ProductRisk < PrSignalKind::ChurnBloat);
    // Omitted `kind` defaults to `PrSignalKind::Defect`.
    let legacy_ext: PrFindingExt =
        serde_json::from_str(r#"{"severity":"Low","evidence":"legacy","fixes":[]}"#)?;
    assert_eq!(legacy_ext.kind, PrSignalKind::Defect);

    let outcome = PrOutcome::RouteToPerson {
        owner: "@sec-team".to_owned(),
        reason: "touches auth middleware".to_owned(),
    };
    assert_eq!(
        serde_json::from_slice::<PrOutcome>(&serde_json::to_vec(&outcome)?)?,
        outcome
    );

    // Invalid enum variant rejected cleanly.
    assert!(serde_json::from_str::<PrSeverity>("\"Unknown\"").is_err());

    // All 7 PrPolicyPatch variants apply cleanly; Some(0) is rejected.
    let base_policy = Policy::<CodePrDomain>::new(GateMode::Active);
    let proposal = PolicyProposal::<CodePrDomain> {
        base_policy_hash: base_policy.hash(),
        reason: "tune PR delivery settings".to_owned(),
        rule_changes: Vec::new(),
        ext_patches: vec![
            PrPolicyPatch::DeliveryMode(PrDeliveryMode::InlineOnly),
            PrPolicyPatch::MaxInlineComments(Some(5)),
            PrPolicyPatch::MaxReviewRounds(Some(3)),
            PrPolicyPatch::EmitCiCheck(false),
            PrPolicyPatch::BlockingPolicy(PrBlockingPolicy::EscalateCritical),
            PrPolicyPatch::AutoMergeOnClean(true),
            PrPolicyPatch::IncludeFlowchart(false),
        ],
        evidence: None,
    };
    let updated = base_policy.apply_proposal(&proposal, apply_pr_policy_patch)?;
    assert_ne!(updated.hash(), base_policy.hash());
    assert_eq!(
        updated.ext,
        PrPolicyExt {
            delivery_mode: PrDeliveryMode::InlineOnly,
            max_inline_comments: Some(5),
            max_review_rounds: Some(3),
            emit_ci_check: false,
            blocking_policy: PrBlockingPolicy::EscalateCritical,
            auto_merge_on_clean: true,
            include_flowchart: false,
        }
    );
    assert_eq!(
        serde_json::from_slice::<PrPolicyExt>(&serde_json::to_vec(&updated.ext)?)?,
        updated.ext
    );

    let mut bad_ext = PrPolicyExt::default();
    assert!(matches!(
        apply_pr_policy_patch(&mut bad_ext, &PrPolicyPatch::MaxInlineComments(Some(0))),
        Err(PolicyError::ExtPatchRejected { .. })
    ));
    assert!(matches!(
        apply_pr_policy_patch(&mut bad_ext, &PrPolicyPatch::MaxReviewRounds(Some(0))),
        Err(PolicyError::ExtPatchRejected { .. })
    ));

    Ok(())
}

#[test]
fn shared_artifacts_store_and_audience_enforcement() -> TestResult {
    // Store and retrieve all 4 shared ArtifactSpec types with Audience enforcement.
    let git_plugin = PluginId::parse("triage.git")?;
    let docs_plugin = PluginId::parse("triage.docs")?;
    let ver = PluginVersion::parse("0.1.0")?;
    let mut store = TypedBlobStore::new();

    let diff_artifact = DiffArtifact {
        base_ref: "main".to_owned(),
        head_ref: "HEAD".to_owned(),
        diff: parse_unified_diff("--- a/a.rs\n+++ b/a.rs\n@@ -1 +1,2 @@\n fn a() {}\n+fn b() {}\n"),
    };
    let changed_files = ChangedFilesArtifact {
        files: vec![ChangedFileEntry {
            path: "a.rs".to_owned(),
            status: FileStatus::Modified,
            additions: 1,
            deletions: 0,
        }],
    };
    let flowchart = FlowchartArtifact {
        title: "PR Change Flow".to_owned(),
        mermaid: "flowchart LR\n  A[a.rs] --> B[b()]".to_owned(),
    };
    let docs = DocsBundleArtifact {
        docs: vec![LinkedDoc {
            id: "ISSUE-101".to_owned(),
            title: "Auth hardening".to_owned(),
            source: "linear".to_owned(),
            content: "Enforce strict signature checks.".to_owned(),
        }],
    };

    store.put(&diff_artifact, &git_plugin, &ver)?;
    store.put(&changed_files, &git_plugin, &ver)?;
    store.put(&flowchart, &git_plugin, &ver)?;
    store.put(&docs, &docs_plugin, &ver)?;

    let lean = store.reader(ContextScope::LeanOnly);
    assert_eq!(lean.get_required::<DiffArtifact>()?.payload, diff_artifact);
    assert_eq!(
        lean.get_required::<ChangedFilesArtifact>()?.payload,
        changed_files
    );
    assert!(matches!(
        lean.get::<FlowchartArtifact>(),
        Err(StoreError::AudienceDenied { .. })
    ));
    assert!(matches!(
        lean.get::<DocsBundleArtifact>(),
        Err(StoreError::AudienceDenied { .. })
    ));

    let full = store.reader(ContextScope::Full);
    assert_eq!(full.get_required::<FlowchartArtifact>()?.payload, flowchart);
    assert_eq!(full.get_required::<DocsBundleArtifact>()?.payload, docs);
    assert_eq!(DiffArtifact::key()?.as_str(), "triage.git/diff");
    assert_eq!(
        ChangedFilesArtifact::key()?.as_str(),
        "triage.git/changed-files"
    );
    assert_eq!(FlowchartArtifact::key()?.as_str(), "triage.git/flowchart");
    assert_eq!(DocsBundleArtifact::key()?.as_str(), "triage.docs/context");

    Ok(())
}

#[test]
fn diff_parser_preserves_b_prefix_quoted_headers_and_zero_start_hunks() -> TestResult {
    // Header-only entries (e.g., mode/binary changes without ---/+++ lines) must not
    // double-strip `b/` from paths inside a `b/` directory.
    let unquoted = "diff --git a/b/main.rs b/b/main.rs\nindex 1111111..2222222 100644\n";
    let parsed_unquoted = parse_unified_diff(unquoted);
    assert_eq!(parsed_unquoted.files.len(), 1);
    let file = parsed_unquoted
        .files
        .first()
        .ok_or("missing file for b/main.rs")?;
    assert_eq!(file.old_path.as_deref(), Some("b/main.rs"));
    assert_eq!(file.new_path.as_deref(), Some("b/main.rs"));

    // Quoted header paths with spaces and nested `b/` directory are preserved cleanly.
    let quoted = "diff --git \"a/b/my file.rs\" \"b/b/my file.rs\"\n\
                  --- \"a/b/my file.rs\"\n\
                  +++ \"b/b/my file.rs\"\n\
                  @@ -1 +1,2 @@\n\
                   fn main() {}\n\
                  +fn helper() {}\n";
    let parsed_quoted = parse_unified_diff(quoted);
    assert_eq!(parsed_quoted.files.len(), 1);
    let qfile = parsed_quoted
        .files
        .first()
        .ok_or("missing file for quoted b/my file.rs")?;
    assert_eq!(qfile.old_path.as_deref(), Some("b/my file.rs"));
    assert_eq!(qfile.new_path.as_deref(), Some("b/my file.rs"));
    assert_eq!(qfile.additions, 1);

    // `DiffHunk::new_line_range` returns `None` when `new_start == 0` or `new_count == 0`.
    let zero_start = DiffHunk {
        old_start: 1,
        old_count: 1,
        new_start: 0,
        new_count: 3,
        lines: Vec::new(),
    };
    assert_eq!(zero_start.new_line_range(), None);

    let zero_count = DiffHunk {
        old_start: 1,
        old_count: 2,
        new_start: 5,
        new_count: 0,
        lines: Vec::new(),
    };
    assert_eq!(zero_count.new_line_range(), None);

    let malformed_zero_hunk = parse_unified_diff(
        "diff --git a/b/main.rs b/b/main.rs\n\
         --- a/b/main.rs\n\
         +++ b/b/main.rs\n\
         @@ -1,1 +0,2 @@\n\
         -old\n\
         +new1\n\
         +new2\n",
    );
    let mfile = malformed_zero_hunk
        .files
        .first()
        .ok_or("missing malformed zero-start file")?;
    assert_eq!(mfile.old_path.as_deref(), Some("b/main.rs"));
    assert_eq!(mfile.new_path.as_deref(), Some("b/main.rs"));
    let mhunk = mfile.hunks.first().ok_or("missing malformed hunk")?;
    assert_eq!(mhunk.new_line_range(), None);
    assert!(
        mhunk.lines.iter().all(
            |line| line.old_line.is_none_or(|n| n >= 1) && line.new_line.is_none_or(|n| n >= 1)
        )
    );
    assert!(!is_line_in_diff_hunks(
        &malformed_zero_hunk,
        &CodeAnchor::single_line("b/main.rs", 1)
    ));

    Ok(())
}

#[test]
fn detect_default_branch_prefers_origin_head_over_stale_local_main() -> TestResult {
    let tmp = TempDir::new("triage-git-origin-head")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(repo.join("a.txt"), "v1\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "stale local main"])?;
    let stale_main_sha = git_rev_parse(repo, "HEAD")?;

    run_git(repo, &["checkout", "-q", "-b", "remote-tip"])?;
    fs::write(repo.join("a.txt"), "v2\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "newer origin/main"])?;
    let remote_main_sha = git_rev_parse(repo, "HEAD")?;

    run_git(
        repo,
        &["update-ref", "refs/remotes/origin/main", &remote_main_sha],
    )?;
    run_git(
        repo,
        &[
            "symbolic-ref",
            "refs/remotes/origin/HEAD",
            "refs/remotes/origin/main",
        ],
    )?;
    run_git(repo, &["checkout", "-q", "main"])?;

    assert_eq!(
        git_detect_default_branch(repo),
        Some(("main".to_owned(), "origin/main".to_owned()))
    );
    assert_eq!(git_rev_parse(repo, "main")?, stale_main_sha);
    assert_eq!(git_rev_parse(repo, "origin/main")?, remote_main_sha);
    Ok(())
}

#[test]
fn resolve_diff_base_returns_merge_base_on_diverged_branch_and_falls_back_on_orphan() -> TestResult
{
    let tmp = TempDir::new("triage-git-diff-base")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(repo.join("base.txt"), "base\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "common ancestor"])?;
    let merge_base_sha = git_rev_parse(repo, "HEAD")?;

    run_git(repo, &["checkout", "-q", "-b", "feat/work"])?;
    fs::write(repo.join("feat.txt"), "feat\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "feature commit"])?;

    run_git(repo, &["checkout", "-q", "main"])?;
    fs::write(repo.join("main_only.txt"), "main\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "post-split main commit"])?;

    assert_eq!(
        git_resolve_diff_base(repo, "main", "feat/work"),
        merge_base_sha
    );

    run_git(repo, &["checkout", "-q", "--orphan", "unrelated"])?;
    run_git(repo, &["rm", "-rf", "-q", "."])?;
    fs::write(repo.join("orphan.txt"), "orphan\n")?;
    run_git(repo, &["add", "."])?;
    run_git(repo, &["commit", "-q", "-m", "orphan root"])?;

    assert_eq!(git_resolve_diff_base(repo, "main", "unrelated"), "main");
    Ok(())
}

#[test]
fn lossy_utf8_diff_grep_and_summary_diff_handle_latin1_and_renames() -> TestResult {
    let tmp = TempDir::new("triage-git-latin1")?;
    let repo = tmp.path();
    run_git(repo, &["init", "-q", "-b", "main"])?;
    run_git(repo, &["config", "user.email", "triage@example.com"])?;
    run_git(repo, &["config", "user.name", "Triage Test"])?;
    run_git(repo, &["config", "commit.gpgsign", "false"])?;

    fs::write(repo.join("latin1.txt"), b"hello caf\xe9\nold_name\n")?;
    fs::write(repo.join("rename_me.rs"), "pub fn alpha() {}\n")?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "base"])?;
    let base_sha = git_rev_parse(repo, "HEAD")?;

    // Invalid UTF-8 (Latin-1 0xe9) in both modified line and grep target.
    fs::write(
        repo.join("latin1.txt"),
        b"hello caf\xe9\nlatin1_symbol caf\xe9\n",
    )?;
    fs::rename(repo.join("rename_me.rs"), repo.join("renamed.rs"))?;
    run_git(repo, &["add", "-A"])?;
    run_git(repo, &["commit", "-q", "-m", "head"])?;
    let head_sha = git_rev_parse(repo, "HEAD")?;

    let diff_text = git_diff(repo, &base_sha, &head_sha)?;
    assert!(diff_text.contains("latin1_symbol"));
    assert!(diff_text.contains('\u{FFFD}'));

    let grep_text = git_grep_bounded(
        repo,
        &head_sha,
        "latin1_symbol",
        Some(4),
        &["."],
        DEFAULT_MAX_OUTPUT_BYTES,
    )?;
    assert!(grep_text.contains("latin1.txt"));
    assert!(grep_text.contains('\u{FFFD}'));

    let summary = git_diff_summary_parsed(repo, &base_sha, &head_sha, DEFAULT_MAX_OUTPUT_BYTES)?;
    assert_eq!(summary.files.len(), 2);
    let renamed = summary
        .files
        .iter()
        .find(|f| f.status == FileStatus::Renamed)
        .ok_or("missing renamed file in summary diff")?;
    assert_eq!(renamed.old_path.as_deref(), Some("rename_me.rs"));
    assert_eq!(renamed.new_path.as_deref(), Some("renamed.rs"));
    assert_eq!(renamed.hunks.len(), 0);
    let latin1 = summary
        .files
        .iter()
        .find(|f| f.display_path() == Some("latin1.txt"))
        .ok_or("missing latin1.txt in summary diff")?;
    assert_eq!(latin1.status, FileStatus::Modified);
    assert_eq!(latin1.additions, 1);
    assert_eq!(latin1.deletions, 1);
    Ok(())
}
