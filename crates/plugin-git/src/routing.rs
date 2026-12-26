//! Review Routing: who knows the files a change edits, read from the commits that changed them
//! before. The facts let a person, or the brief, name who should look and say why.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use triage_proto::artifact::{ArtifactSpec, Audience, ContextSection};

use crate::decision::count;
use crate::flowchart::path_area;
use crate::git_read::Commit;

pub const REVIEW_ROUTING_SECTION_TITLE: &str = "Review Routing";

/// One author of earlier commits to the changed files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorShare {
    pub name: String,
    pub commits: usize,
    /// The day of the author's latest commit to the changed files, as `YYYY-MM-DD`.
    pub last_day: String,
    pub wrote_this_change: bool,
}

/// The earlier commits to the changed files of one area, and the person with the most of them
/// who did not write this change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AreaKnowledge {
    pub area: String,
    pub commits: usize,
    /// Name and commits. `None` when only the authors of this change edited the area before.
    pub other: Option<(String, usize)>,
}

/// Full-audience routing facts of the change (`triage.git/review-routing`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewRoutingArtifact {
    /// Earlier commits by people to the changed files. `None` when git gave none.
    pub commits: Option<usize>,
    /// Their authors, the one with the most commits first.
    pub authors: Vec<AuthorShare>,
    /// The areas with such commits, the one with the most first.
    pub areas: Vec<AreaKnowledge>,
}

impl ArtifactSpec for ReviewRoutingArtifact {
    const PLUGIN: &'static str = crate::PLUGIN_ID;
    const NAME: &'static str = "review-routing";
    const SCHEMA: &'static str = "triage.git.review-routing.v1";
    const AUDIENCE: Audience = Audience::Full;
}
const _: [(); 1] = [(); <ReviewRoutingArtifact as ArtifactSpec>::IS_VALID as usize];

/// Counts the authors of `touching`, the earlier commits to the files that are the keys of
/// `changed`. `own` holds the commits of this change. Each is `None` when git did not give it.
#[must_use]
pub(crate) fn gather_routing(
    touching: Option<&[Commit]>,
    own: Option<&[Commit]>,
    changed: &BTreeMap<&str, u32>,
) -> ReviewRoutingArtifact {
    let (Some(touching), Some(own)) = (touching, own) else {
        return ReviewRoutingArtifact::default();
    };
    let own_ids: BTreeSet<&str> = own.iter().map(|c| c.author_id.as_str()).collect();
    let mut total: usize = 0;
    let mut by_id: BTreeMap<&str, AuthorShare> = BTreeMap::new();
    let mut by_area: BTreeMap<String, BTreeMap<&str, usize>> = BTreeMap::new();
    // A bot, as in `renovate[bot]`, cannot review.
    for commit in touching.iter().filter(|c| !c.author.ends_with("[bot]")) {
        total = total.saturating_add(1);
        let id = commit.author_id.as_str();
        // Commits arrive newest first, so the first one of an author holds the latest name and day.
        let share = by_id.entry(id).or_insert_with(|| AuthorShare {
            name: commit.author.clone(),
            commits: 0,
            last_day: commit.day.clone(),
            wrote_this_change: own_ids.contains(id),
        });
        share.commits = share.commits.saturating_add(1);
        let areas: BTreeSet<String> = commit
            .files
            .iter()
            .filter(|f| changed.contains_key(f.path.as_str()))
            .map(|f| path_area(&f.path))
            .collect();
        for area in areas {
            let n = by_area.entry(area).or_default().entry(id).or_default();
            *n = n.saturating_add(1);
        }
    }
    let mut areas: Vec<AreaKnowledge> = by_area
        .into_iter()
        .map(|(area, counts)| AreaKnowledge {
            area,
            commits: counts.values().fold(0, |n, c| n.saturating_add(*c)),
            other: counts
                .iter()
                .filter(|(id, _)| !own_ids.contains(*id))
                .max_by_key(|(_, n)| **n)
                .and_then(|(id, n)| Some((by_id.get(id)?.name.clone(), *n))),
        })
        .collect();
    areas.sort_by_key(|a| Reverse(a.commits));
    let mut authors: Vec<AuthorShare> = by_id.into_values().collect();
    authors.sort_by_key(|a| Reverse(a.commits));
    ReviewRoutingArtifact {
        commits: Some(total),
        authors,
        areas,
    }
}

/// Renders the section, or `None` when the changed files have no earlier commits to count.
#[must_use]
pub fn render_routing_section(routing: &ReviewRoutingArtifact) -> Option<ContextSection> {
    let Some(commits) = routing.commits else {
        return Some(ContextSection::new(
            REVIEW_ROUTING_SECTION_TITLE,
            "Who knows the changed files: not measured, git gave no history.\n",
        ));
    };
    if commits == 0 {
        return None;
    }
    let mut out = format!(
        "Who knows the files this change edits, from the last {} to them. Use it to name the person to ask, with the reason.\n\n",
        count(commits, "commit")
    );
    for a in &routing.authors {
        let own = if a.wrote_this_change {
            " (an author of this change)"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "- {}{own}: {}, the latest on {}",
            a.name,
            count(a.commits, "commit"),
            a.last_day
        );
    }
    if routing.areas.len() > 1 {
        out.push_str(
            "\nBy area, the person with the most commits who did not write this change:\n",
        );
        for a in &routing.areas {
            let _ = match &a.other {
                Some((name, n)) => writeln!(out, "- {}: {name}, {n} of {}", a.area, a.commits),
                None => writeln!(
                    out,
                    "- {}: nobody else, in {}",
                    a.area,
                    count(a.commits, "commit")
                ),
            };
        }
    }
    Some(ContextSection::new(REVIEW_ROUTING_SECTION_TITLE, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::git_read::FileLines;

    fn commit(name: &str, id: &str, day: &str, path: &str) -> Commit {
        Commit {
            sha: "a1".to_owned(),
            author: name.to_owned(),
            author_id: id.to_owned(),
            day: day.to_owned(),
            title: "feat: change".to_owned(),
            files: vec![FileLines {
                path: path.to_owned(),
                lines: 1,
            }],
        }
    }

    #[test]
    fn names_who_else_knows_each_area_and_counts_one_person_under_two_names_once() {
        let (web, server) = ("apps/web/a.ts", "apps/server/b.ts");
        let touching = [
            commit("Sam Rivera", "sam@example.com", "2026-01-09", web),
            commit("renovate[bot]", "bot@example.com", "2026-01-08", web),
            commit("Sam", "sam@example.com", "2026-01-05", web),
            commit("Dana", "dana@example.com", "2026-01-03", web),
            commit("Dana", "dana@example.com", "2026-01-02", server),
        ];
        let own = [commit("Dana", "dana@example.com", "2026-01-10", web)];
        let changed = BTreeMap::from([(web, 3), (server, 9)]);
        let routing = gather_routing(Some(&touching), Some(&own), &changed);
        let text = render_routing_section(&routing)
            .map(|s| s.body)
            .unwrap_or_default();
        assert!(text.contains("from the last 4 commits"), "{text}");
        assert!(
            text.contains("- Sam Rivera: 2 commits, the latest on 2026-01-09\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "- Dana (an author of this change): 2 commits, the latest on 2026-01-03\n"
            ),
            "{text}"
        );
        assert!(
            text.ends_with(
                "- apps/web: Sam Rivera, 2 of 3\n- apps/server: nobody else, in 1 commit\n"
            ),
            "{text}"
        );
    }
}
