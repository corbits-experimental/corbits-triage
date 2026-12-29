//! The four Corbits Core stores backed by a shared `SQLite` database.
//! Schema and open-file locking follow the TypeScript SDK's `sqlite()`.

use corbits_core::{
    Stores,
    ports::{PortCall, PortError},
    time::{Clock, instant_ms, system_clock},
};
use rusqlite::{Connection, ErrorCode, OpenFlags, Transaction, TransactionBehavior};
use std::{
    fmt::Display,
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};

mod blobs;
mod inbox;
mod lease;
mod log;

#[derive(Clone)]
struct Database {
    db: Arc<Mutex<Connection>>,
    clock: Clock,
    // Holding a shared transaction until the last store closes lets the next
    // sole opener distinguish an interrupted executor from a live process.
    _owner: Arc<Mutex<Connection>>,
}

fn sql(error: impl Display) -> PortError {
    PortError::new(format!("SQLite: {error}"))
}

impl Database {
    fn read_db<T>(&self, f: impl FnOnce(&Connection) -> PortCall<T>) -> PortCall<T> {
        let db = self.db.lock().map_err(sql)?;
        f(&db)
    }

    fn write_db<T>(&self, f: impl FnOnce(&Transaction<'_>) -> PortCall<T>) -> PortCall<T> {
        let mut db = self.db.lock().map_err(sql)?;
        let tx = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(sql)?;
        let value = f(&tx)?;
        tx.commit().map_err(sql)?;
        drop(db);
        Ok(value)
    }
}

fn connect(path: &Path) -> PortCall<Connection> {
    let mut options = std::fs::OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    if path.is_symlink() {
        return Err(sql("refusing a symbolic link"));
    }
    // Closing an existing file outside SQLite drops this process's POSIX locks.
    if let Err(error) = options.open(path)
        && error.kind() != std::io::ErrorKind::AlreadyExists
    {
        return Err(error.into());
    }
    Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )
    .map_err(sql)
}

/// Open stores for a named Core executor. When no other process holds this
/// database, make that executor's abandoned leases recoverable immediately.
///
/// # Errors
/// Returns a port error on invalid paths, locking failures or database errors.
pub fn open(path: &Path, executor: &str) -> PortCall<Stores> {
    // SQLite NOFOLLOW also rejects links in parent directories (e.g. /tmp on
    // macOS). Resolve the directory only, keeping the database name protected.
    let path = std::path::absolute(path)?;
    let dir = path
        .parent()
        .ok_or_else(|| sql("missing database directory"))?;
    let path = dir.canonicalize()?.join(
        path.file_name()
            .ok_or_else(|| sql("missing database name"))?,
    );
    let mut db = connect(&path)?;
    let busy = Duration::from_secs(5); // Same busy timeout as SDK sqlite().
    db.busy_timeout(busy).map_err(sql)?;
    // Commit the schema once. Leave the separate ownership database in rollback
    // mode because its exclusive transaction must block a second opener.
    let mode: String = db
        .query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))
        .map_err(sql)?;
    if mode != "wal" {
        return Err(sql("SQLite could not enable write-ahead logging"));
    }
    db.execute_batch("PRAGMA synchronous = FULL; PRAGMA secure_delete = ON")
        .map_err(sql)?;
    let schema = db
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(sql)?;
    schema
        .execute_batch(include_str!("schema.sql"))
        .map_err(sql)?;
    schema.commit().map_err(sql)?;
    let mut lock_path = path.into_os_string();
    lock_path.push("-open");
    let owner = connect(Path::new(&lock_path))?;
    owner.busy_timeout(Duration::ZERO).map_err(sql)?;
    let clock = system_clock();
    match owner.execute_batch("BEGIN EXCLUSIVE") {
        Ok(()) => {
            let now = instant_ms(&clock()).ok_or_else(|| sql("invalid clock"))?;
            db.execute(
                "UPDATE leases SET expires_at=?1 WHERE executor_id=?2 AND expires_at>?1",
                rusqlite::params![now, executor],
            )
            .map_err(sql)?;
            owner.execute_batch("COMMIT").map_err(sql)?;
        }
        Err(err) if err.sqlite_error_code() == Some(ErrorCode::DatabaseBusy) => {}
        Err(err) => return Err(sql(err)),
    }
    owner.busy_timeout(busy).map_err(sql)?;
    owner
        .execute_batch("BEGIN; SELECT count(*) FROM sqlite_master;")
        .map_err(sql)?;
    let db = Database {
        db: Arc::new(Mutex::new(db)),
        clock,
        _owner: Arc::new(Mutex::new(owner)),
    };
    Ok(Stores::new(db.clone(), db.clone(), db.clone()).with_blobs(db))
}

// Like the SDK, poll for writes from other processes. Start the wait at
// registration even if the future is first polled later.
fn listen() -> corbits_core::ports::Listening<'static> {
    let start = tokio::time::Instant::now();
    Box::pin(async move {
        tokio::time::sleep(Duration::from_millis(250).saturating_sub(start.elapsed())).await;
        Ok(())
    })
}
