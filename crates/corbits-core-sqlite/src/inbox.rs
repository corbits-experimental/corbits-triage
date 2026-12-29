//! The inbox in `SQLite`: the tables and statements of the TypeScript
//! `createInboxSqlite`, so both read and write one database.

use std::num::NonZeroU64;
use std::time::{Duration, Instant};

use corbits_core::async_trait;
use corbits_core::blobs::store::RunClosed;
use corbits_core::event::{Failure, Id, IsoTime, NewInput};
use corbits_core::json::jcs_bytes;
use corbits_core::ports::{
    AckRequest, Inbox, Listening, NodeInbox, PortCall, PullRequest, Waiting, WaitingRequest,
};
use corbits_core::time::instant_ms;
use rusqlite::{Connection, params};

use crate::{Database, sql};

/// An empty waiting pull re-reads the table this often: nothing wakes it for
/// a push from another connection, nor for a delayed input falling due.
const POLL: Duration = Duration::from_millis(50);

// One statement, so no close comes between the check and the insert.
const INSERT: &str = "INSERT OR IGNORE INTO inbox (run_id, input_id, json, due)
     SELECT ?, ?, ?, ? WHERE NOT EXISTS
     (SELECT 1 FROM inbox_closed WHERE run_id = ?)";
const CLOSED: &str = "SELECT run_id FROM inbox_closed WHERE run_id = ?";
const CLOSE: &str = "INSERT OR IGNORE INTO inbox_closed (run_id) VALUES (?)";
const DUE: &str = "SELECT json FROM inbox WHERE run_id = ? AND due <= ?
     ORDER BY rowid LIMIT ?";
const ACKNOWLEDGE: &str = "DELETE FROM inbox
     WHERE run_id = ? AND input_id IN (SELECT value FROM json_each(?))";
const DROP: &str = "DELETE FROM inbox WHERE run_id = ?";
const WAITING: &str = "SELECT run_id, ? - MIN(due) AS waited FROM inbox WHERE due <= ?
     GROUP BY run_id ORDER BY MIN(due), MIN(rowid) LIMIT ?";
const WAITING_RUN: &str = "SELECT run_id, ? - MIN(due) AS waited FROM inbox
     WHERE run_id = ? AND due <= ? GROUP BY run_id";

/// A count as `SQLite` takes one; one past `i64` is past any table.
fn count(n: NonZeroU64) -> i64 {
    i64::try_from(n.get()).unwrap_or(i64::MAX)
}

/// Whether the run was closed.
fn closed(db: &Connection, run: &str) -> PortCall<bool> {
    let mut query = db.prepare_cached(CLOSED).map_err(sql)?;
    query.exists(params![run]).map_err(sql)
}

/// The run's inputs due at `now`, in the order they were pushed: at most
/// `max`, and the longest prefix within `max_bytes` that is not empty.
fn due(
    db: &Connection,
    run: &str,
    now: i64,
    max: i64,
    max_bytes: Option<NonZeroU64>,
) -> PortCall<Vec<NewInput>> {
    let mut query = db.prepare_cached(DUE).map_err(sql)?;
    let rows = query
        .query_map(params![run, now, max], |row| row.get::<_, String>(0))
        .map_err(sql)?;
    let (mut inputs, mut total) = (Vec::new(), 0_u64);
    for row in rows {
        let input: NewInput = serde_json::from_str(&row.map_err(sql)?)?;
        if let Some(most) = max_bytes {
            let bytes = u64::try_from(jcs_bytes(input.as_value())).unwrap_or(u64::MAX);
            total = total.saturating_add(bytes);
            if !inputs.is_empty() && total > most.get() {
                break;
            }
        }
        inputs.push(input);
    }
    Ok(inputs)
}

impl Database {
    /// The clock's time; one that names no instant is as 1970 begins.
    fn inbox_now(&self) -> i64 {
        instant_ms(&(self.clock)()).unwrap_or(0)
    }
}

#[async_trait]
impl Inbox for Database {
    async fn pull(&self, req: PullRequest) -> PortCall<Vec<NewInput>> {
        let wait = Duration::from_millis(req.wait_ms.unwrap_or(0));
        let deadline = Instant::now().checked_add(wait);
        let (max, max_bytes) = (count(req.max), req.max_bytes);
        loop {
            let (run, now) = (req.run_id.to_string(), self.inbox_now());
            let (inputs, shut) = self.read_db(move |db| {
                let inputs = due(db, &run, now, max, max_bytes)?;
                let shut = inputs.is_empty() && closed(db, &run)?;
                Ok((inputs, shut))
            })?;
            let at = Instant::now();
            if !inputs.is_empty() || shut || deadline.is_some_and(|deadline| deadline <= at) {
                return Ok(inputs);
            }
            tokio::time::sleep(
                deadline.map_or(POLL, |end| POLL.min(end.saturating_duration_since(at))),
            )
            .await;
        }
    }

    async fn ack(&self, req: AckRequest) -> PortCall<()> {
        let run = req.run_id.to_string();
        let ids = serde_json::to_string(&req.input_ids)?;
        self.write_db(move |tx| {
            tx.execute(ACKNOWLEDGE, params![run, ids]).map_err(sql)?;
            Ok(())
        })
    }
}

#[async_trait]
impl NodeInbox for Database {
    async fn push(
        &self,
        run_id: &Id,
        input: NewInput,
        not_before: Option<IsoTime>,
    ) -> PortCall<Result<(), Failure>> {
        let due = not_before
            .as_ref()
            .map_or_else(|| self.inbox_now(), |t| instant_ms(t).unwrap_or(i64::MAX));
        let run = run_id.to_string();
        let input_id = input.input_id().to_string();
        let json = serde_json::to_string(&input)?;
        self.write_db(move |tx| {
            let changes = tx
                .execute(INSERT, params![run, input_id, json, due, run])
                .map_err(sql)?;
            if changes == 0 && closed(tx, &run)? {
                return Ok(Err(RunClosed(run).failure()));
            }
            Ok(Ok(()))
        })
    }

    async fn waiting(&self, req: WaitingRequest) -> PortCall<Vec<Waiting>> {
        let now = self.inbox_now();
        let (limit, only) = (count(req.limit), req.run_id.map(|run| run.to_string()));
        self.read_db(move |db| {
            let read = |row: &rusqlite::Row<'_>| Ok((row.get::<_, String>(0)?, row.get(1)?));
            let rows: Vec<(String, i64)> = if let Some(run) = &only {
                let mut query = db.prepare_cached(WAITING_RUN).map_err(sql)?;
                let rows = query.query_map(params![now, run, now], read);
                rows.map_err(sql)?.collect::<Result<_, _>>().map_err(sql)?
            } else {
                let mut query = db.prepare_cached(WAITING).map_err(sql)?;
                let rows = query.query_map(params![now, now, limit], read);
                rows.map_err(sql)?.collect::<Result<_, _>>().map_err(sql)?
            };
            let waiting = rows.into_iter().map(|(run, waited_ms)| {
                let run_id = Id::new(run).map_err(sql)?;
                Ok(Waiting { run_id, waited_ms })
            });
            waiting.collect()
        })
    }

    fn listen(&self) -> Listening<'_> {
        crate::listen()
    }

    async fn delete(&self, run_id: &Id) -> PortCall<()> {
        let run = run_id.to_string();
        self.write_db(move |tx| {
            tx.execute(DROP, params![run]).map_err(sql)?;
            Ok(())
        })
    }

    async fn close(&self, run_id: &Id) -> PortCall<()> {
        let run = run_id.to_string();
        self.write_db(move |tx| {
            tx.execute(CLOSE, params![run]).map_err(sql)?;
            tx.execute(DROP, params![run]).map_err(sql)?;
            Ok(())
        })
    }
}
