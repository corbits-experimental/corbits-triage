//! Pure-std L2 Gather plugin producing full-audience PR and linked-document context
//! ([`DocsBundleArtifact`], `triage.docs/context`).
//!
//! ```no_run
//! use plugin_docs::DocsPluginPack;
//! use triage_git::CodePrDomain;
//! use triage_proto::engine::TriageEngine;
//! # use triage_proto::hooks::StageError;
//! # fn wire(mut engine: TriageEngine<CodePrDomain>) -> Result<(), StageError> {
//! engine.register_pack(DocsPluginPack::new())?;
//! # Ok(())
//! # }
//! ```

use triage_git::CodePrDomain;
use triage_git::artifacts::DocsBundleArtifact;
use triage_git::domain::{LinkedDoc, PrReviewContext};
use triage_proto::PluginPack;
use triage_proto::artifact::{
    ArtifactBatch, ArtifactBatchBuilder, ArtifactDescriptor, ArtifactSpec,
};
use triage_proto::engine::TriageEngine;
use triage_proto::hooks::StageError;
use triage_proto::keys::{ContentHash, KeyError, PluginId, PluginVersion};
use triage_proto::stages::{GatherPlugin, RunMeta};

pub const PLUGIN_ID: &str = DocsBundleArtifact::PLUGIN;
pub const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const PR_DESCRIPTION_DOC_ID: &str = "pr-description";
pub const PR_DESCRIPTION_SOURCE: &str = "pull-request";

const CACHE_INPUT_DOMAIN: &[u8] = b"triage.docs.input:v1";
const TRUNCATION_MARKER: &str = "\n[truncated]";

/// Stage 2 [`GatherPlugin`] normalizing PR metadata and linked docs into [`DocsBundleArtifact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocsGatherPlugin {
    id: PluginId,
    version: PluginVersion,
    max_doc_bytes: Option<usize>,
}

impl DocsGatherPlugin {
    /// Creates a [`DocsGatherPlugin`] with unlimited document byte length.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the static plugin identifier or package version fails validation.
    pub fn new() -> Result<Self, KeyError> {
        Ok(Self {
            id: PluginId::parse(PLUGIN_ID)?,
            version: PluginVersion::parse(PLUGIN_VERSION)?,
            max_doc_bytes: None,
        })
    }

    #[must_use]
    pub fn with_version(mut self, version: PluginVersion) -> Self {
        self.version = version;
        self
    }

    #[must_use]
    pub const fn with_max_doc_bytes(mut self, max_doc_bytes: Option<usize>) -> Self {
        self.max_doc_bytes = max_doc_bytes;
        self
    }

    #[must_use]
    pub const fn max_doc_bytes(&self) -> Option<usize> {
        self.max_doc_bytes
    }
}

impl GatherPlugin<CodePrDomain> for DocsGatherPlugin {
    fn id(&self) -> PluginId {
        self.id.clone()
    }
    fn version(&self) -> PluginVersion {
        self.version.clone()
    }
    fn declares(&self) -> Result<Vec<ArtifactDescriptor>, KeyError> {
        Ok(vec![DocsBundleArtifact::descriptor()?])
    }

    fn cache_input_hash(&self, meta: &RunMeta<CodePrDomain>) -> Option<ContentHash> {
        let r = &meta.review;
        let len_le = r.linked_docs.len().to_le_bytes();
        let lim_le = self
            .max_doc_bytes
            .map(|n| u64::try_from(n).unwrap_or(u64::MAX).to_le_bytes());
        let mut parts: Vec<&[u8]> = vec![
            CACHE_INPUT_DOMAIN,
            r.pr_title.as_bytes(),
            r.pr_body.as_bytes(),
            &len_le,
        ];
        for d in &r.linked_docs {
            parts.extend([
                d.id.as_bytes(),
                d.title.as_bytes(),
                d.source.as_bytes(),
                d.content.as_bytes(),
            ]);
        }
        parts.push(
            lim_le
                .as_ref()
                .map_or(b"none".as_slice(), <[u8; 8]>::as_slice),
        );
        Some(ContentHash::from_parts(&parts))
    }

    fn gather(&self, meta: &RunMeta<CodePrDomain>) -> Result<ArtifactBatch, StageError> {
        let mut builder = ArtifactBatchBuilder::new(self.id.clone(), self.version.clone());
        builder.put(&build_docs_bundle(&meta.review, self.max_doc_bytes))?;
        Ok(builder.finish())
    }
}

/// [`PluginPack`] registering [`DocsGatherPlugin`] onto a [`TriageEngine`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DocsPluginPack {
    max_doc_bytes: Option<usize>,
}

impl DocsPluginPack {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_doc_bytes: None,
        }
    }

    #[must_use]
    pub const fn with_max_doc_bytes(mut self, max_doc_bytes: Option<usize>) -> Self {
        self.max_doc_bytes = max_doc_bytes;
        self
    }

    #[must_use]
    pub const fn max_doc_bytes(&self) -> Option<usize> {
        self.max_doc_bytes
    }
}

impl PluginPack<CodePrDomain> for DocsPluginPack {
    fn register(self, engine: &mut TriageEngine<CodePrDomain>) -> Result<(), StageError> {
        engine.add_gather_plugin(DocsGatherPlugin::new()?.with_max_doc_bytes(self.max_doc_bytes));
        Ok(())
    }
}

/// Normalizes PR title, PR body, and linked documents into a [`DocsBundleArtifact`].
#[must_use]
pub fn build_docs_bundle(
    review: &PrReviewContext,
    max_doc_bytes: Option<usize>,
) -> DocsBundleArtifact {
    let mut docs = Vec::with_capacity(review.linked_docs.len() + 1);
    let pr_title = normalize_inline(&review.pr_title);
    let pr_body = normalize_markdown(&review.pr_body);
    if !pr_title.is_empty() || !pr_body.is_empty() {
        let title = if pr_title.is_empty() {
            "Pull Request Description".to_owned()
        } else {
            pr_title
        };
        let md = if pr_body.is_empty() {
            format!("# {title}")
        } else {
            format!("# {title}\n\n{pr_body}")
        };
        docs.push(LinkedDoc {
            id: PR_DESCRIPTION_DOC_ID.to_owned(),
            title,
            source: PR_DESCRIPTION_SOURCE.to_owned(),
            content: truncate_utf8_bytes(&md, max_doc_bytes),
        });
    }
    for doc in &review.linked_docs {
        let (id, title, source, body) = (
            doc.id.trim().to_owned(),
            normalize_inline(&doc.title),
            doc.source.trim().to_owned(),
            normalize_markdown(&doc.content),
        );
        let mut md = match (id.is_empty(), title.is_empty()) {
            (false, false) => format!("## [{id}] {title}"),
            (true, false) => format!("## {title}"),
            (false, true) => format!("## [{id}]"),
            (true, true) => "## Linked Document".to_owned(),
        };
        if !source.is_empty() {
            md.push_str("\n\n_Source: ");
            md.push_str(&source);
            md.push('_');
        }
        if !body.is_empty() {
            md.push_str("\n\n");
            md.push_str(&body);
        }
        docs.push(LinkedDoc {
            id,
            title,
            source,
            content: truncate_utf8_bytes(&md, max_doc_bytes),
        });
    }
    DocsBundleArtifact { docs }
}

/// Joins every normalized document section inside `bundle` into one markdown string.
#[must_use]
pub fn render_docs_markdown(bundle: &DocsBundleArtifact) -> String {
    bundle
        .docs
        .iter()
        .filter(|d| !d.content.is_empty())
        .map(|d| d.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n---\n\n")
}

fn normalize_inline(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_markdown(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let (mut out, mut pending_blank) = (String::with_capacity(normalized.len()), false);
    for line in normalized.lines().map(str::trim_end) {
        if line.is_empty() {
            pending_blank = !out.is_empty();
            continue;
        }
        if !out.is_empty() {
            out.push_str(if pending_blank { "\n\n" } else { "\n" });
        }
        pending_blank = false;
        out.push_str(line);
    }
    out
}

fn truncate_utf8_bytes(text: &str, max_bytes: Option<usize>) -> String {
    let Some(limit) = max_bytes.filter(|&limit| text.len() > limit) else {
        return text.to_owned();
    };
    let slice_utf8 = |max: usize| {
        let mut end = max.min(text.len());
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        text.get(..end).unwrap_or_default()
    };
    let Some(budget) = limit.checked_sub(TRUNCATION_MARKER.len()) else {
        return slice_utf8(limit).to_owned();
    };
    let prefix = slice_utf8(budget).trim_end();
    if prefix.is_empty() {
        return TRUNCATION_MARKER.trim_start().to_owned();
    }
    format!("{prefix}{TRUNCATION_MARKER}")
}
