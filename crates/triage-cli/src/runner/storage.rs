//! One Core store per review. Lock only that review, including across a restart.
use super::{
    CliError, CodePrDomain, ContentHash, OutputFormat, ReviewConfig, ReviewRunReport, RunTelemetry,
    RuntimeWiring, SavedReview, StageError,
};
use corbits_core::{Id, Stores, blobs::store::BlobPart, node::drive::random_id};
use std::env;
use std::fs;
use std::os::unix::fs::DirBuilderExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use triage_llm::agent::ReviewHost;

pub(super) fn failed(error: impl std::fmt::Display) -> CliError {
    CliError::Runtime(format!("review storage: {error}"))
}

fn directory(dir: Option<&Path>) -> Result<PathBuf, CliError> {
    if let Some(dir) = dir {
        return std::path::absolute(dir).map_err(failed);
    }
    let state = env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            env::home_dir().map(|home| {
                home.join(if cfg!(target_os = "macos") {
                    "Library/Application Support"
                } else {
                    ".local/state"
                })
            })
        })
        .ok_or_else(|| failed("Set --checkpoint-dir outside the checkout or use --ephemeral."))?;
    Ok(state.join("triage/reviews"))
}

type Report = ReviewRunReport<CodePrDomain>;

struct ReviewLock(fs::File);

impl Drop for ReviewLock {
    fn drop(&mut self) {
        // A descriptor inherited during process launch can outlive this session.
        let _ = self.0.unlock();
    }
}

pub(super) struct Session {
    pub host: Arc<ReviewHost>,
    stores: Stores,
    lock: Option<ReviewLock>,
    resuming: bool,
}

impl Session {
    pub(super) fn fresh(config: &ReviewConfig, checkout: &Path) -> Result<Self, CliError> {
        let id = random_id();
        if config.ephemeral {
            if config.checkpoint_dir.is_some() {
                return Err(failed("Choose either --ephemeral or --checkpoint-dir."));
            }
            return Self::new(id, Stores::in_memory(), None, false);
        }
        let root = directory(config.checkpoint_dir.as_deref())?;
        let parent = root
            .ancestors()
            .find(|p| p.exists())
            .ok_or_else(|| failed("Missing state directory parent"))?;
        if parent.canonicalize().map_err(failed)?.starts_with(checkout) {
            return Err(failed("Keep review state outside the reviewed checkout."));
        }

        let mut builder = fs::DirBuilder::new();
        builder
            .mode(0o700)
            .recursive(true)
            .create(&root)
            .map_err(failed)?;
        let root = root.canonicalize().map_err(failed)?;
        if root.starts_with(checkout) {
            return Err(failed("Keep review state outside the reviewed checkout."));
        }
        let dir = root.join(id.as_str());
        builder.recursive(false).create(&dir).map_err(failed)?;
        Self::sqlite(id, &dir, false)
    }

    pub(super) fn existing(saved: &SavedReview) -> Result<Self, CliError> {
        let id = Id::new(saved.run_id.as_str()).map_err(failed)?;
        if !id
            .as_str()
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b'-')
        {
            return Err(failed("Supply a review ID."));
        }
        let dir = directory(saved.checkpoint_dir.as_deref())?.join(id.as_str());
        if !dir.join("reviews.sqlite3").is_file() {
            return Err(failed(
                "No saved review with that ID. Check --checkpoint-dir.",
            ));
        }
        Self::sqlite(id, &dir, true)
    }

    fn sqlite(id: Id, dir: &Path, resuming: bool) -> Result<Self, CliError> {
        let lock = fs::File::open(dir).map_err(failed)?;
        lock.try_lock()
            .map_err(|e| failed(format!("Cannot lock review {id}: {e}")))?;
        let lock = ReviewLock(lock);
        let stores =
            corbits_core_sqlite::open(&dir.join("reviews.sqlite3"), "triage").map_err(failed)?;
        Self::new(id, stores, Some(lock), resuming)
    }

    fn new(
        id: Id,
        stores: Stores,
        lock: Option<ReviewLock>,
        resuming: bool,
    ) -> Result<Self, CliError> {
        let host = Arc::new(ReviewHost::new(stores.clone(), id).map_err(failed)?);
        Ok(Self {
            host,
            stores,
            lock,
            resuming,
        })
    }

    pub(super) fn run(&self) -> Result<corbits_core::Run, CliError> {
        self.host
            .block_on(self.host.runtime.open(self.host.review.as_str()))
            .map_err(failed)
    }

    fn blobs(&self) -> Result<&dyn corbits_core::blobs::store::BlobStore, CliError> {
        self.stores
            .blobs
            .as_deref()
            .ok_or_else(|| failed("This store lacks blob support."))
    }

    pub(super) fn config(&self, saved: &SavedReview) -> Result<ReviewConfig, CliError> {
        let run = self.run()?;
        let state = self.host.block_on(run.state()).map_err(failed)?;
        let name = state
            .status
            .labels
            .as_ref()
            .and_then(|l| l.get("settings"))
            .ok_or_else(|| failed("No saved settings. Use show for a completed review."))?;
        let settings = self
            .host
            .block_on(
                self.blobs()?
                    .get(run.id(), name.as_str(), BlobPart::Content),
            )
            .map_err(failed)?
            .ok_or_else(|| failed("Missing review settings."))?;
        let mut config: ReviewConfig = serde_json::from_slice(&settings.bytes).map_err(failed)?;
        config.output_format = if saved.json {
            OutputFormat::Json
        } else {
            OutputFormat::Markdown
        };
        Ok(config)
    }

    pub(super) fn telemetry(&self) -> RunTelemetry {
        let usage = self.host.block_on(self.host.usage());
        RunTelemetry {
            duration: usage.duration,
            metrics: usage.metrics,
            executed_commands: usage.executed_commands,
            host_commands: 0,
        }
    }

    // The router can hand the review directly to a person without starting any agents.
    pub(super) fn handoff(&self, report: &Report) -> Result<(), CliError> {
        let job =
            corbits_core::Workflow::new("review/handoff", "1", |_, value: Report| async move {
                Ok(Ok::<_, StageError>(value))
            });
        self.host.block_on(async {
            let run = self
                .host
                .runtime
                .start(&job, report)
                .run_id(self.host.review.as_str())
                .await
                .map_err(failed)?;
            run.output::<Result<Report, StageError>>()
                .await
                .map_err(failed)??;
            Ok(())
        })
    }

    pub(super) fn start(
        &self,
        config: &ReviewConfig,
        runtime: &RuntimeWiring,
    ) -> Result<triage_runtime::Start, CliError> {
        use triage_runtime::Start;
        if self.lock.is_none() {
            return Ok(Start::Fresh);
        }
        let exe = env::current_exe()
            .and_then(fs::File::open)
            .map_err(failed)?;
        let mut settings = config.clone();
        settings.repo_root = settings.repo_root.canonicalize().map_err(failed)?;
        for path in [&mut settings.pr_body_file, &mut settings.docs_dir]
            .into_iter()
            .flatten()
        {
            *path = std::path::absolute(&*path).map_err(failed)?;
        }
        let revision = ContentHash::from_bytes(&serde_json::to_vec(&(
            ContentHash::from_reader(exe).map_err(failed)?,
            &settings,
            &runtime.model,
            &runtime.endpoint,
            runtime.turn_budget,
            runtime.reasoning,
            &runtime.analyzer_specs,
            runtime.isolation.policy(),
        ))?);
        if self.resuming {
            return Ok(Start::Resume { revision });
        }
        let bytes = serde_json::to_vec(&settings)?;
        let settings = self
            .host
            .block_on(self.blobs()?.put(&self.host.review, None, &bytes))
            .map_err(failed)?
            .blob;
        eprintln!("Review ID: {}", self.host.review);
        Ok(Start::Record { revision, settings })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.host.block_on(self.host.runtime.shutdown());
    }
}

#[test]
fn only_a_live_session_blocks_reopening() -> Result<(), Box<dyn std::error::Error>> {
    let id = random_id();
    let dir = env::temp_dir().join(id.as_str());
    fs::create_dir(&dir)?;
    let owner = Session::sqlite(id.clone(), &dir, false)?;
    // A concurrent process launch can hold a copy until exec.
    let ReviewLock(file) = owner.lock.as_ref().ok_or("missing lock")?;
    let copy = file.try_clone()?;
    assert!(Session::sqlite(id.clone(), &dir, true).is_err());
    drop(owner);
    let reopened = Session::sqlite(id, &dir, true);
    drop(copy);
    drop(reopened?);
    fs::remove_dir_all(dir)?;
    Ok(())
}
