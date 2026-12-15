//! Deterministic pull-request facts sheet builder derived from diff and PR metadata.

use std::collections::BTreeSet;
use std::path::Path;

use triage_git::artifacts::{ChangedFilesArtifact, FactsArtifact, PrFact};
use triage_git::diff::{DiffLineKind, ParsedDiff};
use triage_git::domain::PrReviewContext;

use crate::path_area;
use crate::regressions::{count_try_catch_markers, is_test_file_path};

const CONSTRAINT_PHRASES: &[&str] = &[
    "must not",
    "do not",
    "stay unchanged",
    "keep unchanged",
    "only touch",
    "only change",
    "no new dependenc",
    "out of scope",
    "idempotent",
    "pinned",
    "single source of truth",
    "reuse",
    "no parallel",
];
const CODE_EXTENSIONS: &str = "ts tsx js jsx mjs cjs py go rs java kt rb php cs cpp c h swift sql";

fn is_code_file(path: &str) -> bool {
    Path::new(path).extension().is_some_and(|ext| {
        CODE_EXTENSIONS
            .split(' ')
            .any(|c| ext.eq_ignore_ascii_case(c))
    })
}

fn is_migration_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.starts_with("migrations/")
        || lower.contains("/migrations/")
        || Path::new(path)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("sql"))
}

fn count_embedded_images(body: &str) -> usize {
    let lower = body.to_ascii_lowercase();
    let html = lower
        .match_indices("<img")
        .filter(|(i, _)| {
            lower
                .get(i + 4..)
                .and_then(|r| r.split_once('>'))
                .is_some_and(|(t, _)| t.contains("src="))
        })
        .count();
    let md = body
        .match_indices("![")
        .filter(|(i, _)| {
            body.get(i + 2..)
                .and_then(|r| r.split_once("]("))
                .is_some_and(|(_, t)| t.contains(')'))
        })
        .count();
    html + md
}

fn extract_explicit_constraints(review: &PrReviewContext, max: Option<usize>) -> Vec<String> {
    if max == Some(0) {
        return Vec::new();
    }
    let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
    let docs = review
        .linked_docs
        .iter()
        .map(|d| (d.id.as_str(), d.content.as_str()));
    let body = (!review.pr_body.trim().is_empty()).then_some(("PR body", review.pr_body.as_str()));
    for (label, text) in docs.chain(body) {
        for raw in text.lines() {
            let trimmed = raw
                .trim_start_matches(['-', '*', '>', '#', ' ', '\t'])
                .trim();
            if trimmed.len() < 8 {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            if !CONSTRAINT_PHRASES.iter().any(|p| lower.contains(p)) {
                continue;
            }
            let clipped: String = trimmed.chars().take(220).collect();
            if seen.insert(clipped.to_ascii_lowercase()) {
                out.push(format!("[{label}] {clipped}"));
                if max.is_some_and(|limit| out.len() >= limit) {
                    return out;
                }
            }
        }
    }
    out
}

fn looks_like_path_or_symbol(token: &str) -> bool {
    if !(3..=120).contains(&token.len()) || token.contains(char::is_whitespace) {
        return false;
    }
    if token.contains('/') {
        return token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'/'));
    }
    if token.contains('_') {
        return token
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    }
    is_code_file(token)
        || (token.bytes().next().is_some_and(|b| b.is_ascii_lowercase())
            && token.bytes().any(|b| b.is_ascii_uppercase())
            && token.bytes().all(|b| b.is_ascii_alphanumeric()))
}

fn extract_missing_ticket_symbols(
    diff: &ParsedDiff,
    changed_files: &ChangedFilesArtifact,
    review: &PrReviewContext,
    max: Option<usize>,
) -> Vec<String> {
    let mut tokens = BTreeSet::new();
    for doc in &review.linked_docs {
        let mut rest = doc.content.as_str();
        while let Some((_, after)) = rest.split_once('`') {
            let Some((cand, tail)) = after.split_once('`') else {
                break;
            };
            let trimmed = cand.trim();
            if !trimmed.contains('\n') && looks_like_path_or_symbol(trimmed) {
                tokens.insert(trimmed.to_owned());
            }
            rest = tail;
        }
    }
    let missing = tokens.into_iter().filter(|tok| {
        !changed_files.files.iter().any(|e| e.path.contains(tok))
            && !diff.files.iter().any(|f| {
                f.hunks
                    .iter()
                    .any(|h| h.lines.iter().any(|l| l.content.contains(tok)))
            })
    });
    match max {
        Some(limit) => missing.take(limit).collect(),
        None => missing.collect(),
    }
}

fn scan_diff_red_flags(diff: &ParsedDiff) -> (Vec<String>, Vec<String>) {
    let (mut unpinned_docker, mut removed_try_catch) = (Vec::new(), Vec::new());
    for file in &diff.files {
        let Some(path) = file.display_path() else {
            continue;
        };
        let name = path.rsplit('/').next().unwrap_or(path);
        let docker = name == "Dockerfile" || name.starts_with("Dockerfile.");
        let (mut removed_try, mut added_try) = (0usize, 0usize);
        for line in file.hunks.iter().flat_map(|h| &h.lines) {
            match line.kind {
                DiffLineKind::Added => {
                    added_try += count_try_catch_markers(&line.content);
                    if docker {
                        let mut parts = line.content.split_whitespace();
                        if parts.next().is_some_and(|d| d.eq_ignore_ascii_case("FROM"))
                            && let Some(img) = parts.find(|t| !t.starts_with("--"))
                            && !img.contains("@sha256:")
                            && (!img.contains(':') || img.ends_with(":latest"))
                        {
                            unpinned_docker.push(format!("{path}:{img}"));
                        }
                    }
                }
                DiffLineKind::Deleted => removed_try += count_try_catch_markers(&line.content),
                DiffLineKind::Context => {}
            }
        }
        if removed_try > added_try {
            removed_try_catch.push(format!(
                "{path} ({removed_try} removed vs {added_try} added)"
            ));
        }
    }
    (unpinned_docker, removed_try_catch)
}

/// Builds a deterministic [`FactsArtifact`] from the parsed diff, changed files, and PR metadata.
#[must_use]
pub fn build_facts(
    diff: &ParsedDiff,
    changed_files: &ChangedFilesArtifact,
    review: &PrReviewContext,
    max_constraints: Option<usize>,
    max_missing_symbols: Option<usize>,
) -> FactsArtifact {
    let (mut additions, mut deletions) = (0u64, 0u64);
    let (mut has_code, mut has_tests, mut migrations, mut vendor) = (false, false, false, false);
    let mut areas = BTreeSet::new();
    for entry in &changed_files.files {
        additions = additions.saturating_add(u64::from(entry.additions));
        deletions = deletions.saturating_add(u64::from(entry.deletions));
        areas.insert(path_area(&entry.path, "(root)"));
        if is_test_file_path(&entry.path) {
            has_tests = true;
        } else if is_code_file(&entry.path) {
            has_code = true;
        }
        migrations |= is_migration_path(&entry.path);
        vendor |= entry.path.starts_with("vendor/") || entry.path.contains("/vendor/");
    }

    let areas_joined = if areas.is_empty() {
        "(none)".to_owned()
    } else {
        areas.into_iter().collect::<Vec<_>>().join(", ")
    };
    let constraints = extract_explicit_constraints(review, max_constraints);
    let missing_symbols =
        extract_missing_ticket_symbols(diff, changed_files, review, max_missing_symbols);
    let (docker_warnings, removed_try_catch) = scan_diff_red_flags(diff);

    let mut facts: Vec<PrFact> = [
        ("files_changed", changed_files.files.len().to_string()),
        ("total_additions", additions.to_string()),
        ("total_deletions", deletions.to_string()),
        (
            "is_pure_deletion",
            (additions == 0 && deletions > 0).to_string(),
        ),
        ("touched_areas", areas_joined),
        ("touches_migrations", migrations.to_string()),
        ("touches_vendor", vendor.to_string()),
        ("source_without_tests", (has_code && !has_tests).to_string()),
        (
            "visual_proof_images",
            count_embedded_images(&review.pr_body).to_string(),
        ),
        ("explicit_constraints_count", constraints.len().to_string()),
    ]
    .into_iter()
    .map(|(k, v)| PrFact {
        key: k.to_owned(),
        value: v,
    })
    .collect();

    for (idx, c) in constraints.into_iter().enumerate() {
        facts.push(PrFact {
            key: format!("explicit_constraint.{idx}"),
            value: c,
        });
    }
    for (key, list) in [
        ("missing_ticket_symbols", missing_symbols),
        ("unpinned_docker_images", docker_warnings),
        ("removed_try_catch_files", removed_try_catch),
    ] {
        if !list.is_empty() {
            facts.push(PrFact {
                key: key.to_owned(),
                value: list.join(", "),
            });
        }
    }
    FactsArtifact { facts }
}
