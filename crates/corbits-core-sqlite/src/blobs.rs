//! Each run's blobs in `SQLite`, in the tables the TypeScript adapter shares:
//! `blobs (run_id, id, bytes)` and `blobs_closed (run_id)`.

use corbits_core::blobs::store::{
    BlobBody, BlobPart, BlobStore, BlobWriter, Deleting, PutError, PutResult, RunClosed,
    SALT_BYTES, blob_name,
};
use corbits_core::ports::{PortCall, PortError};
use corbits_core::{Id, async_trait};
use rusqlite::{Connection, OptionalExtension as _, params};

use crate::{Database, sql};

// One statement, so no close comes between the check and the insert.
const INSERT: &str = "INSERT OR IGNORE INTO blobs (run_id, id, bytes) SELECT ?1, ?2, ?3
     WHERE NOT EXISTS (SELECT 1 FROM blobs_closed WHERE run_id = ?1)";
const CLOSED: &str = "SELECT EXISTS (SELECT 1 FROM blobs_closed WHERE run_id = ?1)";
const BYTES: &str = "SELECT bytes FROM blobs WHERE run_id = ?1 AND id = ?2";
// A row whose bytes are not a blob has no length to trust.
const SIZE: &str = "SELECT CASE typeof(bytes) WHEN 'blob' THEN length(bytes) ELSE -1 END
     FROM blobs WHERE run_id = ?1 AND id = ?2";
const REMOVE: &str = "DELETE FROM blobs WHERE run_id = ?1";
const REMOVE_SOME: &str =
    "DELETE FROM blobs WHERE run_id = ?1 AND id IN (SELECT value FROM json_each(?2))";
const REMOVE_OTHERS: &str =
    "DELETE FROM blobs WHERE run_id = ?1 AND id NOT IN (SELECT value FROM json_each(?2))";
const MARK: &str = "INSERT OR IGNORE INTO blobs_closed (run_id) VALUES (?1)";

fn closed(db: &Connection, run: &str) -> PortCall<bool> {
    db.query_row(CLOSED, [run], |row| row.get(0)).map_err(sql)
}

fn corrupt(run: &str, blob: &str) -> PortError {
    PortError::new(format!(
        "blob {blob} of run {run} is corrupt: its stored bytes are not what its name is the hash of"
    ))
}

/// The content size of a stored form of `length` bytes, its salt not counted.
fn content_size(length: i64) -> Option<u64> {
    let content = usize::try_from(length).ok()?.checked_sub(SALT_BYTES)?;
    u64::try_from(content).ok()
}

#[async_trait]
impl BlobStore for Database {
    async fn put(
        &self,
        run_id: &Id,
        size: Option<u64>,
        bytes: &[u8],
    ) -> Result<PutResult, PutError> {
        let run = run_id.to_string();
        let owner = run.clone();
        if self.read_db(move |db| closed(db, &owner))? {
            return Err(RunClosed(run).into());
        }
        let mut writer = BlobWriter::new(size);
        writer.write(bytes)?;
        let (put, stored) = writer.finish()?;
        let (owner, name) = (run.clone(), put.blob.clone());
        let refused = self.write_db(move |tx| {
            let kept = tx
                .execute(INSERT, params![owner, name, stored])
                .map_err(sql)?;
            // Nothing kept is a blob already held, unless the run was closed.
            if kept > 0 {
                return Ok(false);
            }
            closed(tx, &owner)
        })?;
        if refused {
            return Err(RunClosed(run).into());
        }
        Ok(put)
    }

    async fn get(&self, run_id: &Id, blob: &str, part: BlobPart) -> PortCall<Option<BlobBody>> {
        let (run, name) = (run_id.to_string(), blob.to_owned());
        let held: Option<Vec<u8>> = self.read_db(move |db| {
            db.query_row(BYTES, [&run, &name], |row| row.get(0))
                .optional()
                .map_err(sql)
        })?;
        let Some(held) = held else {
            return Ok(None);
        };
        if held.len() < SALT_BYTES || blob_name(&held) != blob {
            return Err(corrupt(run_id.as_ref(), blob));
        }
        Ok(Some(BlobBody::of(&held, part)))
    }

    async fn stat(&self, run_id: &Id, blobs: &[String]) -> PortCall<Vec<Option<u64>>> {
        let (run, names) = (run_id.to_string(), blobs.to_vec());
        self.read_db(move |db| {
            let mut size = db.prepare(SIZE).map_err(sql)?;
            let mut sizes = Vec::with_capacity(names.len());
            for name in &names {
                let length: Option<i64> = size
                    .query_row([&run, name], |row| row.get(0))
                    .optional()
                    .map_err(sql)?;
                sizes.push(match length {
                    Some(length) => Some(content_size(length).ok_or_else(|| corrupt(&run, name))?),
                    None => None,
                });
            }
            Ok(sizes)
        })
    }

    async fn delete(&self, run_id: &Id, what: &Deleting) -> PortCall<()> {
        let (run, what) = (run_id.to_string(), what.clone());
        self.write_db(move |tx| {
            let (statement, names) = match &what {
                Deleting::All => {
                    tx.execute(REMOVE, [&run]).map_err(sql)?;
                    return Ok(());
                }
                Deleting::Only(names) => (REMOVE_SOME, names),
                Deleting::Except(names) => (REMOVE_OTHERS, names),
            };
            let names = serde_json::to_string(names)?;
            tx.execute(statement, [&run, &names]).map_err(sql)?;
            Ok(())
        })
    }

    async fn close(&self, run_id: &Id) -> PortCall<()> {
        let run = run_id.to_string();
        self.write_db(move |tx| {
            tx.execute(MARK, [&run]).map_err(sql)?;
            tx.execute(REMOVE, [&run]).map_err(sql)?;
            Ok(())
        })
    }
}
