//! Thread-safe in-memory [`GatherCache`] implementation with hit/miss/write metrics.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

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

    fn lock(&self) -> Result<MutexGuard<'_, CacheInner>, StageError> {
        self.inner
            .lock()
            .map_err(|_| StageError::execution("gather-cache", "cache mutex poisoned"))
    }
}

impl GatherCache for InMemoryGatherCache {
    fn get(&self, key: &CacheKey) -> Result<Option<ArtifactBundle>, StageError> {
        let mut guard = self.lock()?;
        let bundle = guard.entries.get(key).cloned();
        if bundle.is_some() {
            guard.hits = guard.hits.saturating_add(1);
        } else {
            guard.misses = guard.misses.saturating_add(1);
        }
        drop(guard);
        Ok(bundle)
    }

    fn put(&self, key: CacheKey, bundle: ArtifactBundle) -> Result<(), StageError> {
        let mut guard = self.lock()?;
        guard.entries.insert(key, bundle);
        guard.writes = guard.writes.saturating_add(1);
        drop(guard);
        Ok(())
    }
}
