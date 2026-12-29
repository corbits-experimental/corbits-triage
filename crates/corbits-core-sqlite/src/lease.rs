//! Who holds each run, in the `leases` table the TypeScript adapter shares.
//!
//! A row outlives its holder (`executor_id` NULL after release), so the next
//! lease is above every one the run had. `expires_at` is when the lease runs
//! out, or since when the run waits; 0 once given back finished, and
//! `RETIRED_EXPIRY` once its id is never leased again.

use corbits_core::async_trait;
use corbits_core::event::{Id, Name};
use corbits_core::ports::{
    Abandoned, AcquireRequest, AcquireResult, Holder, Lease, Listening, NodeLease, PortCall,
    ReleaseRequest, ReleaseResult, RenewRequest, RenewResult, WaitingRequest,
};
use corbits_core::time::{Clock, instant_ms, iso_ms};
use rusqlite::{Connection, OptionalExtension as _, params};

use crate::{Database, sql};

/// The end of the year 9999, the last instant the protocol can spell.
const LAST_MS: i64 = 253_402_300_799_999;
/// Given back finished: no one waits.
const FINISHED_EXPIRY: i64 = 0;
/// Its id is never leased again.
const RETIRED_EXPIRY: i64 = -1;

const GET: &str = "SELECT lease, executor_id, expires_at FROM leases WHERE run_id = ?";
const GRANT: &str = "INSERT INTO leases (run_id, lease, executor_id, expires_at)
     VALUES (?, ?, ?, ?) ON CONFLICT (run_id) DO UPDATE SET
     lease = excluded.lease, executor_id = excluded.executor_id,
     expires_at = excluded.expires_at";
const EXTEND: &str = "UPDATE leases SET expires_at = ?
     WHERE run_id = ? AND lease = ?
     AND executor_id IS NOT NULL AND expires_at > ?";
const FREE: &str = "UPDATE leases SET executor_id = NULL, expires_at = ?
     WHERE run_id = ? AND lease = ?
     AND executor_id IS NOT NULL";
const RETIRE: &str = "UPDATE leases SET executor_id = NULL, expires_at = ?
     WHERE run_id = ? AND lease = ?";
const ABANDONED: &str = "SELECT run_id, lease, ? - expires_at AS waited FROM leases
     WHERE expires_at > 0 AND expires_at <= ?
     ORDER BY expires_at LIMIT ?";
const ABANDONED_RUN: &str = "SELECT run_id, lease, ? - expires_at AS waited FROM leases
     WHERE run_id = ? AND expires_at > 0 AND expires_at <= ?";

/// A run's row: its last lease, who holds it, and until when.
struct Row {
    lease: i64,
    executor_id: Option<String>,
    expires_at: i64,
}

impl Row {
    /// Who holds the run at `now`.
    fn held(&self, now: i64) -> Option<&str> {
        self.executor_id
            .as_deref()
            .filter(|_| self.expires_at > now)
    }
}

fn get(db: &Connection, run_id: &Id) -> PortCall<Option<Row>> {
    let mut query = db.prepare_cached(GET).map_err(sql)?;
    let row = query
        .query_row(params![run_id.as_str()], |row| {
            Ok(Row {
                lease: row.get(0)?,
                executor_id: row.get(1)?,
                expires_at: row.get(2)?,
            })
        })
        .optional()
        .map_err(sql)?;
    Ok(row)
}

/// The clock's reading, in milliseconds since 1970.
fn now_ms(clock: &Clock) -> PortCall<i64> {
    instant_ms(&clock()).ok_or_else(|| sql("the clock names no instant"))
}

fn expiry(now: i64, ttl_ms: u64) -> i64 {
    now.saturating_add_unsigned(ttl_ms).min(LAST_MS)
}

fn number(lease: i64) -> PortCall<u64> {
    u64::try_from(lease).map_err(sql)
}

fn abandoned_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<(String, i64, i64)> {
    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
}

#[async_trait]
impl Lease for Database {
    async fn acquire(&self, req: AcquireRequest) -> PortCall<AcquireResult> {
        let clock = std::sync::Arc::clone(&self.clock);
        // One immediate transaction: the check and the grant hold the
        // database's write lock together, across connections and processes.
        self.write_db(move |tx| {
            let now = now_ms(&clock)?;
            let row = get(tx, &req.run_id)?;
            if row
                .as_ref()
                .is_some_and(|row| row.expires_at == RETIRED_EXPIRY)
            {
                return Ok(AcquireResult::Retired);
            }
            if let Some(holder) = row.as_ref().and_then(|row| row.held(now)) {
                let held_by = Name::new(holder).map_err(sql)?;
                return Ok(AcquireResult::Held { held_by });
            }
            let last = row.map_or(0, |row| row.lease);
            let next = last.checked_add(1).ok_or_else(|| sql("no lease is left"))?;
            let lease = number(next)?;
            let expires = expiry(now, req.ttl_ms.get());
            let mut grant = tx.prepare_cached(GRANT).map_err(sql)?;
            grant
                .execute(params![
                    req.run_id.as_str(),
                    next,
                    req.executor_id.as_str(),
                    expires
                ])
                .map_err(sql)?;
            Ok(AcquireResult::Acquired {
                lease,
                expires_at: iso_ms(expires),
            })
        })
    }

    async fn renew(&self, req: RenewRequest) -> PortCall<RenewResult> {
        let clock = std::sync::Arc::clone(&self.clock);
        self.write_db(move |tx| {
            // A lease no row can have.
            let Ok(lease) = i64::try_from(req.lease) else {
                return Ok(RenewResult::Lost);
            };
            let now = now_ms(&clock)?;
            let expires = expiry(now, req.ttl_ms.get());
            let mut extend = tx.prepare_cached(EXTEND).map_err(sql)?;
            let changes = extend
                .execute(params![expires, req.run_id.as_str(), lease, now])
                .map_err(sql)?;
            Ok(if changes == 1 {
                RenewResult::Renewed {
                    expires_at: iso_ms(expires),
                }
            } else {
                RenewResult::Lost
            })
        })
    }

    async fn release(&self, req: ReleaseRequest) -> PortCall<ReleaseResult> {
        let clock = std::sync::Arc::clone(&self.clock);
        self.write_db(move |tx| {
            let Ok(lease) = i64::try_from(req.lease) else {
                return Ok(ReleaseResult::Lost);
            };
            let now = now_ms(&clock)?;
            let expires = match (req.retire, req.unfinished) {
                (true, _) => RETIRED_EXPIRY,
                (false, true) => now,
                (false, false) => FINISHED_EXPIRY,
            };
            // A lease that is not the run's last is stale: it changes
            // nothing. The last one retires however it stands, and releases
            // once.
            let how = if req.retire { RETIRE } else { FREE };
            let mut how = tx.prepare_cached(how).map_err(sql)?;
            let changes = how
                .execute(params![expires, req.run_id.as_str(), lease])
                .map_err(sql)?;
            if changes == 1 {
                return Ok(ReleaseResult::Released);
            }
            let last = get(tx, &req.run_id)?.map(|row| row.lease);
            Ok(if last == Some(lease) {
                ReleaseResult::Released
            } else {
                ReleaseResult::Lost
            })
        })
    }
}

#[async_trait]
impl NodeLease for Database {
    async fn abandoned(&self, req: WaitingRequest) -> PortCall<Vec<Abandoned>> {
        let clock = std::sync::Arc::clone(&self.clock);
        self.read_db(move |db| {
            let now = now_ms(&clock)?;
            let rows: Vec<(String, i64, i64)> = if let Some(only) = &req.run_id {
                let mut query = db.prepare_cached(ABANDONED_RUN).map_err(sql)?;
                let rows = query
                    .query_map(params![now, only.as_str(), now], abandoned_row)
                    .map_err(sql)?;
                rows.collect::<rusqlite::Result<_>>().map_err(sql)?
            } else {
                let limit = i64::try_from(req.limit.get()).unwrap_or(i64::MAX);
                let mut query = db.prepare_cached(ABANDONED).map_err(sql)?;
                let rows = query
                    .query_map(params![now, now, limit], abandoned_row)
                    .map_err(sql)?;
                rows.collect::<rusqlite::Result<_>>().map_err(sql)?
            };
            rows.into_iter()
                .map(|(run_id, lease, waited_ms)| {
                    Ok(Abandoned {
                        run_id: Id::new(run_id).map_err(sql)?,
                        lease: number(lease)?,
                        waited_ms,
                    })
                })
                .collect()
        })
    }

    async fn holder(&self, run_id: &Id) -> PortCall<Option<Holder>> {
        let clock = std::sync::Arc::clone(&self.clock);
        let run_id = run_id.clone();
        self.read_db(move |db| {
            let now = now_ms(&clock)?;
            let Some(row) = get(db, &run_id)? else {
                return Ok(None);
            };
            let Some(executor_id) = row.held(now) else {
                return Ok(None);
            };
            Ok(Some(Holder {
                executor_id: Name::new(executor_id).map_err(sql)?,
                lease: number(row.lease)?,
                expires_at: iso_ms(row.expires_at),
            }))
        })
    }

    fn listen(&self) -> Listening<'_> {
        crate::listen()
    }
}
