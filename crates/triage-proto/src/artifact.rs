//! Typed, audience-scoped artifact storage and batch/bundle transfer contracts.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::keys::{
    ArtifactKey, ContentHash, KeyError, PluginId, PluginVersion, SchemaId,
    validate_static_member_segment, validate_static_plugin_id, validate_static_schema_id,
};

/// Visibility tier governing which downstream [`ContextScope`]s may read an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Audience {
    Lean,
    Full,
    Renderable,
}

/// Access scope granted to an [`ArtifactReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ContextScope {
    LeanOnly,
    Full,
}

impl ContextScope {
    /// Reports whether this scope allows reading an artifact with `audience`.
    #[must_use]
    pub const fn allows(self, audience: Audience) -> bool {
        match self {
            Self::LeanOnly => matches!(audience, Audience::Lean),
            Self::Full => true,
        }
    }
}

/// Static declaration metadata for one artifact produced by a Gather plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactDescriptor {
    pub key: ArtifactKey,
    pub schema_id: SchemaId,
    pub audience: Audience,
}

/// Compile-time contract binding a payload type to its key, schema, and [`Audience`].
pub trait ArtifactSpec: Serialize + DeserializeOwned + Send + Sync + 'static {
    const PLUGIN: &'static str;
    const NAME: &'static str;
    const SCHEMA: &'static str;
    const AUDIENCE: Audience;

    const IS_VALID: bool = validate_static_plugin_id(Self::PLUGIN)
        && validate_static_member_segment(Self::NAME)
        && validate_static_schema_id(Self::SCHEMA);

    /// Builds the validated [`ArtifactKey`] for this spec.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if [`Self::PLUGIN`] or [`Self::NAME`] is invalid.
    fn key() -> Result<ArtifactKey, KeyError> {
        ArtifactKey::new_static(Self::PLUGIN, Self::NAME)
    }

    /// Parses the validated [`SchemaId`] for this spec.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if [`Self::SCHEMA`] is invalid.
    fn schema_id() -> Result<SchemaId, KeyError> {
        SchemaId::parse(Self::SCHEMA)
    }

    /// Builds the full [`ArtifactDescriptor`] for this spec.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if any static identifier fails validation.
    fn descriptor() -> Result<ArtifactDescriptor, KeyError> {
        Ok(ArtifactDescriptor {
            key: Self::key()?,
            schema_id: Self::schema_id()?,
            audience: Self::AUDIENCE,
        })
    }
}

/// Integrity and provenance metadata stored alongside an artifact payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactMeta {
    pub key: ArtifactKey,
    pub schema_id: SchemaId,
    pub audience: Audience,
    pub content_hash: ContentHash,
    pub byte_len: usize,
    pub producer_plugin: PluginId,
    pub producer_version: PluginVersion,
}

/// Optional human-readable context section attached to a stored artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextSection {
    pub heading: String,
    pub body: String,
}

impl ContextSection {
    /// Creates a new [`ContextSection`] from `heading` and `body`.
    #[must_use]
    pub fn new(heading: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            heading: heading.into(),
            body: body.into(),
        }
    }

    /// Reports whether either `heading` or `body` is empty or whitespace-only.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heading.trim().is_empty() || self.body.trim().is_empty()
    }
}

/// Decoded artifact payload paired with its verified [`ArtifactMeta`] and optional [`ContextSection`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactRecord<T> {
    pub meta: ArtifactMeta,
    pub payload: T,
    pub section: Option<ContextSection>,
}

/// Error returned by artifact batch, bundle, or store operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, serde::Serialize, serde::Deserialize)]
pub enum StoreError {
    #[error("invalid artifact key: {0}")]
    InvalidKey(#[from] KeyError),
    #[error("plugin '{producer}' cannot write artifact '{key}' outside its namespace")]
    NamespaceViolation {
        producer: PluginId,
        key: ArtifactKey,
    },
    #[error("artifact '{key}' has producer '{actual}', expected '{expected}'")]
    ProducerMismatch {
        expected: PluginId,
        actual: PluginId,
        key: ArtifactKey,
    },
    #[error("artifact batch has producer '{actual}', expected '{expected}'")]
    BatchProducerMismatch {
        expected: PluginId,
        actual: PluginId,
    },
    #[error("byte length mismatch for '{key}': metadata declares {declared}, payload has {actual}")]
    ByteLenMismatch {
        key: ArtifactKey,
        declared: usize,
        actual: usize,
    },
    #[error("schema mismatch for '{key}': expected '{expected}', found '{actual}'")]
    SchemaMismatch {
        key: ArtifactKey,
        expected: SchemaId,
        actual: SchemaId,
    },
    #[error("audience mismatch for '{key}': expected {expected:?}, found {actual:?}")]
    AudienceMismatch {
        key: ArtifactKey,
        expected: Audience,
        actual: Audience,
    },
    #[error("context scope {scope:?} denied access to {audience:?} artifact '{key}'")]
    AudienceDenied {
        key: ArtifactKey,
        audience: Audience,
        scope: ContextScope,
    },
    #[error("serialization error for '{key}': {message}")]
    Serialization { key: ArtifactKey, message: String },
    #[error("missing artifact '{0}'")]
    MissingArtifact(ArtifactKey),
    #[error("duplicate artifact key '{0}'")]
    DuplicateArtifactKey(ArtifactKey),
    #[error("corrupted content hash for '{key}': expected {expected}, actual {actual}")]
    CorruptedDigest {
        key: ArtifactKey,
        expected: ContentHash,
        actual: ContentHash,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredBlob {
    meta: ArtifactMeta,
    bytes: Vec<u8>,
    section: Option<ContextSection>,
}

fn encode_blob<S: ArtifactSpec>(
    payload: &S,
    section: Option<ContextSection>,
    producer: &PluginId,
    version: &PluginVersion,
) -> Result<StoredBlob, StoreError> {
    let key = S::key()?;
    let schema_id = S::schema_id()?;
    if producer.as_str() != key.plugin_prefix() {
        return Err(StoreError::NamespaceViolation {
            producer: producer.clone(),
            key,
        });
    }
    let bytes = serde_json::to_vec(payload).map_err(|err| StoreError::Serialization {
        key: key.clone(),
        message: err.to_string(),
    })?;
    let meta = ArtifactMeta {
        key,
        schema_id,
        audience: S::AUDIENCE,
        content_hash: ContentHash::from_bytes(&bytes),
        byte_len: bytes.len(),
        producer_plugin: producer.clone(),
        producer_version: version.clone(),
    };
    Ok(StoredBlob {
        meta,
        bytes,
        section,
    })
}

fn validate_stored_blob(
    entry: &StoredBlob,
    expected_plugin: Option<&PluginId>,
) -> Result<(), StoreError> {
    if entry.meta.producer_plugin.as_str() != entry.meta.key.plugin_prefix() {
        return Err(StoreError::NamespaceViolation {
            producer: entry.meta.producer_plugin.clone(),
            key: entry.meta.key.clone(),
        });
    }
    if let Some(expected) = expected_plugin
        && &entry.meta.producer_plugin != expected
    {
        return Err(StoreError::ProducerMismatch {
            expected: expected.clone(),
            actual: entry.meta.producer_plugin.clone(),
            key: entry.meta.key.clone(),
        });
    }
    if entry.meta.byte_len != entry.bytes.len() {
        return Err(StoreError::ByteLenMismatch {
            key: entry.meta.key.clone(),
            declared: entry.meta.byte_len,
            actual: entry.bytes.len(),
        });
    }
    let actual = ContentHash::from_bytes(&entry.bytes);
    if actual != entry.meta.content_hash {
        return Err(StoreError::CorruptedDigest {
            key: entry.meta.key.clone(),
            expected: entry.meta.content_hash.clone(),
            actual,
        });
    }
    Ok(())
}

/// Per-plugin artifact output batch produced by [`crate::stages::GatherPlugin::gather`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactBatch {
    producer: PluginId,
    entries: Vec<StoredBlob>,
}

impl ArtifactBatch {
    #[must_use]
    pub const fn producer(&self) -> &PluginId {
        &self.producer
    }

    #[must_use]
    pub fn metas(&self) -> Vec<ArtifactMeta> {
        self.entries.iter().map(|e| e.meta.clone()).collect()
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Builder enforcing namespace ownership while a Gather plugin constructs its [`ArtifactBatch`].
#[derive(Debug)]
pub struct ArtifactBatchBuilder {
    producer: PluginId,
    version: PluginVersion,
    entries: Vec<StoredBlob>,
}

impl ArtifactBatchBuilder {
    #[must_use]
    pub const fn new(producer: PluginId, version: PluginVersion) -> Self {
        Self {
            producer,
            version,
            entries: Vec::new(),
        }
    }

    /// Serializes `payload` and appends it to the batch after verifying namespace ownership.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] on key validation, namespace violation, or serialization failure.
    pub fn put<S: ArtifactSpec>(&mut self, payload: &S) -> Result<ArtifactMeta, StoreError> {
        self.push(payload, None)
    }

    /// Serializes `payload` alongside a [`ContextSection`] and appends it to the batch.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] on key validation, namespace violation, or serialization failure.
    pub fn put_with_section<S: ArtifactSpec>(
        &mut self,
        payload: &S,
        section: ContextSection,
    ) -> Result<ArtifactMeta, StoreError> {
        self.push(payload, Some(section))
    }

    fn push<S: ArtifactSpec>(
        &mut self,
        payload: &S,
        section: Option<ContextSection>,
    ) -> Result<ArtifactMeta, StoreError> {
        let blob = encode_blob(payload, section, &self.producer, &self.version)?;
        let meta = blob.meta.clone();
        self.entries.push(blob);
        Ok(meta)
    }

    #[must_use]
    pub fn finish(self) -> ArtifactBatch {
        ArtifactBatch {
            producer: self.producer,
            entries: self.entries,
        }
    }
}

/// Opaque serializable artifact snapshot for [`crate::stages::GatherCache`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactBundle {
    entries: Vec<StoredBlob>,
}

impl ArtifactBundle {
    #[must_use]
    pub fn metas(&self) -> Vec<ArtifactMeta> {
        self.entries.iter().map(|e| e.meta.clone()).collect()
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Scope-enforced read-only handle over a [`TypedBlobStore`].
#[derive(Debug, Clone, Copy)]
pub struct ArtifactReader<'a> {
    store: &'a TypedBlobStore,
    scope: ContextScope,
}

impl ArtifactReader<'_> {
    #[must_use]
    pub const fn scope(&self) -> ContextScope {
        self.scope
    }

    /// Reads and decodes an optional artifact if allowed by this reader's [`ContextScope`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if scope denies access, schema/audience mismatches, or decoding fails.
    pub fn get<S: ArtifactSpec>(&self) -> Result<Option<ArtifactRecord<S>>, StoreError> {
        let key = S::key()?;
        if !self.scope.allows(S::AUDIENCE) {
            return Err(StoreError::AudienceDenied {
                key,
                audience: S::AUDIENCE,
                scope: self.scope,
            });
        }
        let expected_schema = S::schema_id()?;
        let Some(blob) = self.store.blobs.get(&key) else {
            return Ok(None);
        };
        if !self.scope.allows(blob.meta.audience) {
            return Err(StoreError::AudienceDenied {
                key,
                audience: blob.meta.audience,
                scope: self.scope,
            });
        }
        if blob.meta.schema_id != expected_schema {
            return Err(StoreError::SchemaMismatch {
                key,
                expected: expected_schema,
                actual: blob.meta.schema_id.clone(),
            });
        }
        if blob.meta.audience != S::AUDIENCE {
            return Err(StoreError::AudienceMismatch {
                key,
                expected: S::AUDIENCE,
                actual: blob.meta.audience,
            });
        }
        let payload =
            serde_json::from_slice(&blob.bytes).map_err(|err| StoreError::Serialization {
                key,
                message: err.to_string(),
            })?;
        Ok(Some(ArtifactRecord {
            meta: blob.meta.clone(),
            payload,
            section: blob.section.clone(),
        }))
    }

    /// Reads and decodes a required artifact, failing if absent.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::MissingArtifact`] if absent, or any error from [`Self::get`].
    pub fn get_required<S: ArtifactSpec>(&self) -> Result<ArtifactRecord<S>, StoreError> {
        let key = S::key()?;
        self.get::<S>()?.ok_or(StoreError::MissingArtifact(key))
    }

    #[must_use]
    pub fn list_meta(&self) -> Vec<ArtifactMeta> {
        self.store
            .blobs
            .values()
            .filter(|b| self.scope.allows(b.meta.audience))
            .map(|b| b.meta.clone())
            .collect()
    }

    #[must_use]
    pub fn list_renderable_keys(&self) -> Vec<ArtifactKey> {
        if !self.scope.allows(Audience::Renderable) {
            return Vec::new();
        }
        self.store
            .blobs
            .values()
            .filter(|b| b.meta.audience == Audience::Renderable)
            .map(|b| b.meta.key.clone())
            .collect()
    }

    /// Returns all non-empty [`ContextSection`]s from non-renderable artifacts visible under
    /// this reader's [`ContextScope`], in deterministic sorted [`ArtifactKey`] order.
    #[must_use]
    pub fn context_sections(&self) -> Vec<ContextSection> {
        self.collect_sections(|audience| {
            audience != Audience::Renderable && self.scope.allows(audience)
        })
    }

    /// Returns all non-empty [`ContextSection`]s matching `audience`, in sorted key order.
    #[must_use]
    pub fn context_sections_for(&self, audience: Audience) -> Vec<ContextSection> {
        if audience == Audience::Renderable || !self.scope.allows(audience) {
            return Vec::new();
        }
        self.collect_sections(|candidate| candidate == audience)
    }

    fn collect_sections(&self, allow: impl Fn(Audience) -> bool) -> Vec<ContextSection> {
        self.store
            .blobs
            .values()
            .filter(|b| allow(b.meta.audience))
            .filter_map(|b| b.section.as_ref().filter(|s| !s.is_empty()).cloned())
            .collect()
    }
}

/// Deterministic, integrity-checked in-memory store for serialized review artifacts.
#[derive(Debug, Default, Clone)]
pub struct TypedBlobStore {
    blobs: BTreeMap<ArtifactKey, StoredBlob>,
}

impl TypedBlobStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encodes and inserts a single artifact directly after verifying namespace ownership.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] on key validation, namespace violation, or serialization failure.
    pub fn put<S: ArtifactSpec>(
        &mut self,
        payload: &S,
        producer: &PluginId,
        version: &PluginVersion,
    ) -> Result<ArtifactMeta, StoreError> {
        self.insert(payload, None, producer, version)
    }

    /// Encodes and inserts a single artifact with a [`ContextSection`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] on key validation, namespace violation, or serialization failure.
    pub fn put_with_section<S: ArtifactSpec>(
        &mut self,
        payload: &S,
        section: ContextSection,
        producer: &PluginId,
        version: &PluginVersion,
    ) -> Result<ArtifactMeta, StoreError> {
        self.insert(payload, Some(section), producer, version)
    }

    fn insert<S: ArtifactSpec>(
        &mut self,
        payload: &S,
        section: Option<ContextSection>,
        producer: &PluginId,
        version: &PluginVersion,
    ) -> Result<ArtifactMeta, StoreError> {
        let blob = encode_blob(payload, section, producer, version)?;
        let meta = blob.meta.clone();
        self.blobs.insert(meta.key.clone(), blob);
        Ok(meta)
    }

    /// Atomically validates and commits a plugin's [`ArtifactBatch`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] on producer mismatch, duplicate keys, or integrity violations.
    pub fn commit_batch(
        &mut self,
        batch: ArtifactBatch,
        expected_plugin: &PluginId,
    ) -> Result<Vec<ArtifactMeta>, StoreError> {
        if &batch.producer != expected_plugin {
            return Err(StoreError::BatchProducerMismatch {
                expected: expected_plugin.clone(),
                actual: batch.producer,
            });
        }
        self.commit_blobs(batch.entries, Some(expected_plugin))
    }

    #[must_use]
    pub const fn reader(&self, scope: ContextScope) -> ArtifactReader<'_> {
        ArtifactReader { store: self, scope }
    }

    #[must_use]
    pub fn meta(&self, key: &ArtifactKey) -> Option<&ArtifactMeta> {
        self.blobs.get(key).map(|b| &b.meta)
    }

    #[must_use]
    pub fn list_meta(&self) -> Vec<ArtifactMeta> {
        self.blobs.values().map(|b| b.meta.clone()).collect()
    }

    /// Exports the requested `keys` into an opaque [`ArtifactBundle`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::MissingArtifact`] if any key is absent.
    pub fn export_bundle(&self, keys: &[ArtifactKey]) -> Result<ArtifactBundle, StoreError> {
        let mut entries = Vec::with_capacity(keys.len());
        for key in keys {
            let blob = self
                .blobs
                .get(key)
                .ok_or_else(|| StoreError::MissingArtifact(key.clone()))?;
            entries.push(blob.clone());
        }
        Ok(ArtifactBundle { entries })
    }

    /// Atomically validates every entry before inserting into the store.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] on duplicate keys, producer/namespace violations, or corrupt digests.
    pub fn import_bundle(
        &mut self,
        bundle: &ArtifactBundle,
        expected_plugin: Option<&PluginId>,
    ) -> Result<Vec<ArtifactMeta>, StoreError> {
        self.commit_blobs(bundle.entries.clone(), expected_plugin)
    }

    fn commit_blobs(
        &mut self,
        entries: Vec<StoredBlob>,
        expected_plugin: Option<&PluginId>,
    ) -> Result<Vec<ArtifactMeta>, StoreError> {
        let mut seen = BTreeSet::new();
        for entry in &entries {
            if !seen.insert(&entry.meta.key) {
                return Err(StoreError::DuplicateArtifactKey(entry.meta.key.clone()));
            }
            validate_stored_blob(entry, expected_plugin)?;
        }
        let mut metas = Vec::with_capacity(entries.len());
        for entry in entries {
            metas.push(entry.meta.clone());
            self.blobs.insert(entry.meta.key.clone(), entry);
        }
        Ok(metas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::cache::InMemoryGatherCache;
    use crate::domain::{GateMode, Policy};
    use crate::keys::{CacheKey, RevisionKey, SubjectKey};
    use crate::stages::GatherCache as _;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    macro_rules! define_spec {
        ($name:ident, $plugin:literal, $member:literal, $schema:literal, $audience:expr) => {
            #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
            struct $name(String);

            impl ArtifactSpec for $name {
                const PLUGIN: &'static str = $plugin;
                const NAME: &'static str = $member;
                const SCHEMA: &'static str = $schema;
                const AUDIENCE: Audience = $audience;
            }
        };
    }

    define_spec!(
        LeanZetaSpec,
        "triage.zeta",
        "summary",
        "triage.zeta.v1",
        Audience::Lean
    );
    define_spec!(
        LeanAlphaSpec,
        "triage.alpha",
        "summary",
        "triage.alpha.v1",
        Audience::Lean
    );
    define_spec!(
        LeanBlankSpec,
        "triage.alpha",
        "blank",
        "triage.alpha.blank.v1",
        Audience::Lean
    );
    define_spec!(
        FullBetaSpec,
        "triage.beta",
        "notes",
        "triage.beta.v1",
        Audience::Full
    );
    define_spec!(
        RenderableSpec,
        "triage.gamma",
        "diagram",
        "triage.gamma.v1",
        Audience::Renderable
    );

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct DummyDomain;

    impl crate::domain::TriageDomain for DummyDomain {
        type Trigger = ();
        type ReviewContext = ();
        type Anchor = ();
        type FindingExt = ();
        type PolicyExt = ();
        type BriefOutcome = ();
        type OutboundAction = ();
        type WorkflowRequest = ();
        type PolicyPatch = ();
    }

    #[test]
    fn context_sections_enforce_scope_visibility_and_sorted_key_order() -> TestResult {
        let ver = PluginVersion::parse("1.0.0")?;
        let mut store = TypedBlobStore::new();

        let mut zeta = ArtifactBatchBuilder::new(PluginId::parse("triage.zeta")?, ver.clone());
        zeta.put_with_section(
            &LeanZetaSpec("z".to_owned()),
            ContextSection::new("Zeta Section", "zeta body"),
        )?;
        store.commit_batch(zeta.finish(), &PluginId::parse("triage.zeta")?)?;

        let mut alpha = ArtifactBatchBuilder::new(PluginId::parse("triage.alpha")?, ver.clone());
        alpha.put_with_section(
            &LeanAlphaSpec("a".to_owned()),
            ContextSection::new("Alpha Section", "alpha body"),
        )?;
        alpha.put_with_section(
            &LeanBlankSpec("blank".to_owned()),
            ContextSection::new("Blank Section", "   \n "),
        )?;
        store.commit_batch(alpha.finish(), &PluginId::parse("triage.alpha")?)?;

        let mut beta = ArtifactBatchBuilder::new(PluginId::parse("triage.beta")?, ver.clone());
        beta.put_with_section(
            &FullBetaSpec("b".to_owned()),
            ContextSection::new("Beta Full", "full-only body"),
        )?;
        store.commit_batch(beta.finish(), &PluginId::parse("triage.beta")?)?;

        let mut gamma = ArtifactBatchBuilder::new(PluginId::parse("triage.gamma")?, ver);
        gamma.put_with_section(
            &RenderableSpec("g".to_owned()),
            ContextSection::new("Gamma Renderable", "diagram body"),
        )?;
        store.commit_batch(gamma.finish(), &PluginId::parse("triage.gamma")?)?;

        let alpha_sec = ContextSection::new("Alpha Section", "alpha body");
        let zeta_sec = ContextSection::new("Zeta Section", "zeta body");
        let beta_sec = ContextSection::new("Beta Full", "full-only body");

        let lean = store.reader(ContextScope::LeanOnly);
        assert_eq!(
            lean.context_sections(),
            vec![alpha_sec.clone(), zeta_sec.clone()]
        );
        assert_eq!(
            lean.context_sections_for(Audience::Lean),
            vec![alpha_sec.clone(), zeta_sec.clone()]
        );
        assert_eq!(
            lean.context_sections_for(Audience::Full),
            Vec::<ContextSection>::new()
        );
        assert_eq!(
            lean.context_sections_for(Audience::Renderable),
            Vec::<ContextSection>::new()
        );

        let full = store.reader(ContextScope::Full);
        assert_eq!(
            full.context_sections(),
            vec![alpha_sec.clone(), beta_sec.clone(), zeta_sec.clone()]
        );
        assert_eq!(
            full.context_sections_for(Audience::Lean),
            vec![alpha_sec.clone(), zeta_sec]
        );
        assert_eq!(full.context_sections_for(Audience::Full), vec![beta_sec]);
        assert_eq!(
            full.context_sections_for(Audience::Renderable),
            Vec::<ContextSection>::new()
        );

        let record = lean.get_required::<LeanAlphaSpec>()?;
        assert_eq!(record.section, Some(alpha_sec));
        Ok(())
    }

    #[test]
    fn gather_cache_and_bundle_serde_preserve_context_sections() -> TestResult {
        let plugin = PluginId::parse("triage.alpha")?;
        let ver = PluginVersion::parse("1.0.0")?;
        let section = ContextSection::new("Alpha Section", "cached markdown body");
        let policy = Policy::<DummyDomain>::new(GateMode::Active).snapshot();
        let cache_key = CacheKey::derive_gather(
            &SubjectKey::parse("repo:acme#1")?,
            &RevisionKey::parse("abc123")?,
            &plugin,
            &ver,
            &policy.hash,
            &ContentHash::from_bytes(b"input-v1"),
        );

        let mut store1 = TypedBlobStore::new();
        let mut builder = ArtifactBatchBuilder::new(plugin.clone(), ver);
        builder.put_with_section(&LeanAlphaSpec("v1".to_owned()), section.clone())?;
        store1.commit_batch(builder.finish(), &plugin)?;

        let bundle = store1.export_bundle(&[LeanAlphaSpec::key()?])?;
        let wire = serde_json::to_vec(&bundle)?;
        let decoded: ArtifactBundle = serde_json::from_slice(&wire)?;

        let mut wire_store = TypedBlobStore::new();
        wire_store.import_bundle(&decoded, Some(&plugin))?;
        assert_eq!(
            wire_store
                .reader(ContextScope::LeanOnly)
                .context_sections_for(Audience::Lean),
            vec![section.clone()]
        );

        let cache = InMemoryGatherCache::new();
        assert!(cache.get(&cache_key)?.is_none());
        cache.put(cache_key.clone(), bundle)?;
        let cached = cache.get(&cache_key)?.ok_or("expected cached bundle")?;
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.writes(), 1);

        let mut store2 = TypedBlobStore::new();
        store2.import_bundle(&cached, Some(&plugin))?;
        assert_eq!(
            store2
                .reader(ContextScope::LeanOnly)
                .context_sections_for(Audience::Lean),
            vec![section]
        );
        Ok(())
    }
}
