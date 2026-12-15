//! Thread-safe in-memory [`GatherCache`] implementation with hit/miss/write metrics.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::artifact::ArtifactBundle;
use crate::hooks::StageError;
use crate::keys::CacheKey;
use crate::stages::GatherCache;

#[derive(Debug, Default)]
struct CacheInner {
    entries: BTreeMap<CacheKey, ArtifactBundle>,
    hits: usize,
    misses: usize,
    writes: usize,
}

/// Cloneable, thread-safe in-memory [`GatherCache`] backed by an `Arc<Mutex<_>>`.
#[derive(Debug, Clone, Default)]
pub struct InMemoryGatherCache {
    inner: Arc<Mutex<CacheInner>>,
}

impl InMemoryGatherCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn hits(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.hits)
    }

    #[must_use]
    pub fn misses(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.misses)
    }

    #[must_use]
    pub fn writes(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.writes)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.entries.len())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl GatherCache for InMemoryGatherCache {
    fn get(&self, key: &CacheKey) -> Result<Option<ArtifactBundle>, StageError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| StageError::execution("gather-cache", "cache mutex poisoned"))?;
        if let Some(bundle) = guard.entries.get(key).cloned() {
            guard.hits += 1;
            Ok(Some(bundle))
        } else {
            guard.misses += 1;
            Ok(None)
        }
    }

    fn put(&self, key: CacheKey, bundle: ArtifactBundle) -> Result<(), StageError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| StageError::execution("gather-cache", "cache mutex poisoned"))?;
        guard.entries.insert(key, bundle);
        guard.writes += 1;
        Ok(())
    }
}
