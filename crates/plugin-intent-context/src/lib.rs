//! L2 gather plugin that says whether a review has the intent context it needs
//! (`triage.intent_context/report`).
//!
//! It knows nothing about git or any tracker. It reads only what the host passed in: the title,
//! the description, the name of the head ref, and the linked documents. It finds the ticket keys
//! these name, links each key to a linked document that covers it, and reports the keys left
//! without one. A key with no document is a context gap: the review cannot see that ticket's
//! outcome, scope or decisions.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use triage_git::CodePrDomain;
use triage_git::domain::{LinkedDoc, PrReviewContext};
use triage_proto::PluginPack;
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec, Audience, ContextSection,
};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

pub const PLUGIN_ID: &str = "triage.intent_context";
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

const CACHE_INPUT_DOMAIN: &[u8] = b"plugin-intent-context:gather:v2";
const REPORT_SECTION_TITLE: &str = "Intent Context Report";
/// A description shorter than this, with no linked document, counts as no intent context.
const MIN_INTENT_BODY_CHARS: usize = 200;
/// Keys that only linked documents name, listed at most.
const MAX_DOC_ONLY_REFS: usize = 10;
/// Prefixes that look like ticket keys but are standards or encodings.
const NOT_TICKET_PREFIXES: &[&str] = &["SHA", "UTF", "ISO", "RFC", "MD", "TLS", "SSL", "HTTP"];

/// Where a ticket key was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RefSource {
    Title,
    Description,
    RefName,
    LinkedDoc,
}

impl RefSource {
    const fn label(self) -> &'static str {
        match self {
            Self::Title => "title",
            Self::Description => "description",
            Self::RefName => "branch name",
            Self::LinkedDoc => "a linked document",
        }
    }
}

/// One ticket key, where it was found, and the linked document that covers it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketRef {
    pub key: String,
    pub sources: Vec<RefSource>,
    /// Id of the first linked document whose id or title names the key.
    pub provided_by: Option<String>,
}

impl TicketRef {
    /// True when the change itself names the key, not only a linked document.
    #[must_use]
    pub fn named_by_change(&self) -> bool {
        self.sources.iter().any(|s| *s != RefSource::LinkedDoc)
    }
}

/// Payload of `triage.intent_context/report`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntentContextArtifact {
    pub linked_doc_count: usize,
    pub ticket_refs: Vec<TicketRef>,
    pub gaps: Vec<String>,
}

impl ArtifactSpec for IntentContextArtifact {
    const PLUGIN: &'static str = PLUGIN_ID;
    const NAME: &'static str = "report";
    const SCHEMA: &'static str = "triage.intent_context.report.v1";
    const AUDIENCE: Audience = Audience::Full;
}
const _: [(); 1] = [(); <IntentContextArtifact as ArtifactSpec>::IS_VALID as usize];

/// Finds ticket keys such as `ENG-106` or `OPS-12766` in `text`.
///
/// With `any_case`, lowercase keys such as `eng-93` in a branch name count too, and come back
/// uppercase.
#[must_use]
pub fn find_ticket_keys(text: &str, any_case: bool) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .flat_map(|word| {
            let parts: Vec<&str> = word.split('-').collect();
            parts
                .windows(2)
                .filter_map(|pair| ticket_key(pair.first()?, pair.get(1)?, any_case))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn ticket_key(prefix: &str, number: &str, any_case: bool) -> Option<String> {
    let letters_ok = if any_case {
        prefix.chars().all(|c| c.is_ascii_alphabetic())
    } else {
        prefix.chars().all(|c| c.is_ascii_uppercase())
    };
    let prefix_upper = prefix.to_ascii_uppercase();
    let ok = letters_ok
        && (2..=10).contains(&prefix.len())
        && number.len() >= 2
        && number.chars().all(|c| c.is_ascii_digit())
        && !NOT_TICKET_PREFIXES.contains(&prefix_upper.as_str());
    ok.then(|| format!("{prefix_upper}-{number}"))
}

/// A linked document covers a key when its id or title names it. A passing mention in its body
/// does not count: the document is then about something else.
fn covering_doc<'a>(docs: &'a [LinkedDoc], key: &str) -> Option<&'a LinkedDoc> {
    docs.iter().find(|doc| {
        find_ticket_keys(&doc.id, true).iter().any(|k| k == key)
            || find_ticket_keys(&doc.title, true).iter().any(|k| k == key)
    })
}

/// Builds the report from the host's inputs alone.
#[must_use]
pub fn build_intent_context(review: &PrReviewContext) -> IntentContextArtifact {
    let mut found: BTreeMap<String, BTreeSet<RefSource>> = BTreeMap::new();
    let mut add = |keys: Vec<String>, source: RefSource| {
        for key in keys {
            found.entry(key).or_default().insert(source);
        }
    };
    add(find_ticket_keys(&review.pr_title, false), RefSource::Title);
    add(
        find_ticket_keys(&review.pr_body, false),
        RefSource::Description,
    );
    add(find_ticket_keys(&review.head_ref, true), RefSource::RefName);
    for doc in &review.linked_docs {
        add(find_ticket_keys(&doc.content, false), RefSource::LinkedDoc);
    }
    let ticket_refs: Vec<TicketRef> = found
        .into_iter()
        .map(|(key, sources)| TicketRef {
            provided_by: covering_doc(&review.linked_docs, &key).map(|d| d.id.clone()),
            key,
            sources: sources.into_iter().collect(),
        })
        .collect();

    let mut gaps = Vec::new();
    let body_len = review.pr_body.trim().chars().count();
    if review.linked_docs.is_empty() {
        gaps.push(if body_len < MIN_INTENT_BODY_CHARS {
            "No intent context: no ticket, spec or decision was passed in, and the description is short. Intent findings rest on the title alone.".to_owned()
        } else {
            "No linked documents: intent rests on the description alone. Decisions recorded in tickets or threads are not visible.".to_owned()
        });
    }
    let missing: Vec<&str> = ticket_refs
        .iter()
        .filter(|r| r.named_by_change() && r.provided_by.is_none())
        .map(|r| r.key.as_str())
        .collect();
    if !missing.is_empty() {
        gaps.push(format!(
            "Named by this change but not provided: {}. Their outcomes, scope and decisions are unknown to this review.",
            missing.join(", ")
        ));
    }
    IntentContextArtifact {
        linked_doc_count: review.linked_docs.len(),
        ticket_refs,
        gaps,
    }
}

/// Renders the report section body.
#[must_use]
pub fn render_report(artifact: &IntentContextArtifact) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Linked documents passed in: {}.",
        artifact.linked_doc_count
    );
    let (named, doc_only): (Vec<&TicketRef>, Vec<&TicketRef>) = artifact
        .ticket_refs
        .iter()
        .partition(|r| r.named_by_change());
    if named.is_empty() {
        out.push_str("Tickets named by this change: none.\n");
    } else {
        out.push_str("Tickets named by this change:\n");
        for r in named {
            let sources: Vec<&str> = r.sources.iter().map(|s| s.label()).collect();
            let status = r.provided_by.as_ref().map_or_else(
                || "NOT provided".to_owned(),
                |id| format!("provided as `{id}`"),
            );
            let _ = writeln!(out, "- {} (in {}): {status}", r.key, sources.join(", "));
        }
    }
    let unprovided: Vec<&str> = doc_only
        .iter()
        .filter(|r| r.provided_by.is_none())
        .take(MAX_DOC_ONLY_REFS)
        .map(|r| r.key.as_str())
        .collect();
    if !unprovided.is_empty() {
        let _ = writeln!(
            out,
            "Tickets that linked documents mention but that were not provided: {}.",
            unprovided.join(", ")
        );
    }
    // Only a ticket that was provided can be checked, and only a provided one is surely a ticket:
    // a title such as "bump node-22" also has the form of a key.
    if artifact.ticket_refs.iter().any(|r| {
        r.provided_by.is_some()
            && r.sources
                .iter()
                .any(|s| matches!(s, RefSource::Title | RefSource::RefName))
    }) {
        out.push_str(
            "A provided ticket that the title or branch name names is this change's goal, even when the description does not mention it. Check that the change delivers that ticket's outcome and stays in its scope; if it does neither, report it as `intent_drift`.\n",
        );
    }
    if !artifact.gaps.is_empty() {
        out.push_str(
            "\nGaps in this review's context. Do not assume what these would say; where an intent conclusion depends on one, say so in the finding:\n",
        );
        for gap in &artifact.gaps {
            let _ = writeln!(out, "- {gap}");
        }
    }
    out
}

/// Stage 2 [`GatherPlugin`] producing [`IntentContextArtifact`].
#[derive(Debug, Clone)]
pub struct IntentContextGatherer {
    plugin_id: PluginId,
    version: PluginVersion,
}

impl IntentContextGatherer {
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or package version is invalid.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            plugin_id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
        })
    }
}

impl GatherPlugin<CodePrDomain> for IntentContextGatherer {
    fn id(&self) -> PluginId {
        self.plugin_id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![IntentContextArtifact::descriptor()?])
    }

    fn cache_input_hash(&self, meta: &RunMeta<CodePrDomain>) -> Option<ContentHash> {
        let r = &meta.review;
        let mut parts: Vec<&[u8]> = vec![
            CACHE_INPUT_DOMAIN,
            r.head_ref.as_bytes(),
            r.pr_title.as_bytes(),
            r.pr_body.as_bytes(),
        ];
        for d in &r.linked_docs {
            parts.extend([d.id.as_bytes(), d.title.as_bytes(), d.content.as_bytes()]);
        }
        Some(ContentHash::from_parts(&parts))
    }

    fn gather(&self, meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let artifact = build_intent_context(&meta.review);
        let mut builder = ArtifactBatchBuilder::new(self.id(), self.version());
        builder.put_with_section(
            &artifact,
            ContextSection::new(REPORT_SECTION_TITLE, render_report(&artifact)),
        )?;
        Ok(builder.finish())
    }
}

/// [`PluginPack`] registering [`IntentContextGatherer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IntentContextPluginPack;

impl IntentContextPluginPack {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl PluginPack<CodePrDomain> for IntentContextPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        engine.add_gather_plugin(IntentContextGatherer::new()?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn review(title: &str, body: &str, head: &str, docs: Vec<LinkedDoc>) -> PrReviewContext {
        PrReviewContext {
            repo_root: PathBuf::new(),
            base_ref: "main".to_owned(),
            head_ref: head.to_owned(),
            pr_title: title.to_owned(),
            pr_body: body.to_owned(),
            linked_docs: docs,
            changed_paths_override: None,
            review_round: 1,
        }
    }

    fn doc(id: &str, title: &str, content: &str) -> LinkedDoc {
        LinkedDoc {
            id: id.to_owned(),
            title: title.to_owned(),
            source: "file".to_owned(),
            content: content.to_owned(),
        }
    }

    #[test]
    fn finds_ticket_keys_in_text_and_branch_names() {
        assert_eq!(
            find_ticket_keys("Resolves ENG-106\nResolves OPS-12766.", false),
            vec!["ENG-106", "OPS-12766"]
        );
        assert_eq!(
            find_ticket_keys("feat/eng-93-export-targets", true),
            vec!["ENG-93"]
        );
    }

    #[test]
    fn ignores_lookalikes() {
        assert_eq!(
            find_ticket_keys("UTF-8 and SHA-256 and v1-2", true),
            Vec::<String>::new()
        );
        assert_eq!(
            find_ticket_keys("eng-93 in prose is not a key", false),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_ticket_named_only_by_the_branch_is_a_gap() {
        let art = build_intent_context(&review(
            "fix(server): keep the other values",
            "",
            "feat/eng-93-export-targets",
            vec![],
        ));
        let text = render_report(&art);
        assert!(text.contains("- ENG-93 (in branch name): NOT provided"));
        assert!(text.contains("Named by this change but not provided: ENG-93."));
        assert!(text.contains("No intent context"));
        assert!(!text.contains("is this change's goal"));
    }

    #[test]
    fn a_doc_titled_with_the_key_covers_it_and_a_passing_mention_does_not() {
        let art = build_intent_context(&review(
            "feat: notifications",
            "Resolves ENG-106. Resolves OPS-12766.",
            "feat/eng-106-notifications",
            vec![doc(
                "10-ticket-ENG-106.md",
                "ENG-106 notifications",
                "Related to OPS-12766 and ENG-77.",
            )],
        ));
        let text = render_report(&art);
        assert!(text.contains(
            "- ENG-106 (in description, branch name): provided as `10-ticket-ENG-106.md`"
        ));
        assert!(text.contains("- OPS-12766 (in description, a linked document): NOT provided"));
        assert!(text.contains("linked documents mention but that were not provided: ENG-77."));
        assert!(text.contains("Named by this change but not provided: OPS-12766."));
    }
}
