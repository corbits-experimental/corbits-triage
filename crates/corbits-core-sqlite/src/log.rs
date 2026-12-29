//! Each run's log in `SQLite`, in the tables of the TypeScript log store:
//! `events`, `log_heads`, `log_runs` and `log_labels`.

use std::collections::HashMap;

use corbits_core::async_trait;
use corbits_core::event::{Decision, Event, Id, ParseError, Payload, parse_event};
use corbits_core::json::jcs_bytes;
use corbits_core::ports::log::{LogFacts, append_verdict, check_append};
use corbits_core::ports::{
    AppendRequest, AppendResult, ListRunsRequest, LogStore, NodeLog, PortCall, PortError,
    PortErrorKind, ReadRequest, RunsPage,
};
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OptionalExtension as _, params, params_from_iter};

use crate::{Database, sql};

const TABLES: [&str; 4] = ["events", "log_heads", "log_runs", "log_labels"];

/// A number as `SQLite` keeps one, or a refusal: no log holds one so large.
fn stored(n: u64) -> PortCall<i64> {
    i64::try_from(n).map_err(|error| {
        let message = format!("{n} is past what the store counts to");
        PortError::of(PortErrorKind::Refused, message).with_source(error)
    })
}

/// A number the store wrote, which is never negative.
fn counted(n: i64) -> PortCall<u64> {
    u64::try_from(n).map_err(sql)
}

fn head_in(db: &Connection, run_id: &Id) -> PortCall<u64> {
    let head = db
        .prepare_cached("SELECT COALESCE(MAX(seq), 0) FROM events WHERE run_id = ?")
        .map_err(sql)?
        .query_row([run_id.as_str()], |row| row.get::<_, i64>(0))
        .map_err(sql)?;
    counted(head)
}

/// The `seq` of each of the request's events that the log holds already.
fn placed_in(db: &Connection, req: &AppendRequest) -> PortCall<HashMap<String, u64>> {
    let ids: Vec<&str> = req.events.iter().map(|event| event.id.as_str()).collect();
    let ids = serde_json::to_string(&ids)?;
    let mut query = db
        .prepare_cached(
            "SELECT id, seq FROM events
             WHERE run_id = ? AND id IN (SELECT value FROM json_each(?))",
        )
        .map_err(sql)?;
    let rows = query
        .query_map(params![req.run_id.as_str(), ids], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })
        .map_err(sql)?;
    let mut placed = HashMap::new();
    for row in rows {
        let (id, seq) = row.map_err(sql)?;
        placed.insert(id, counted(seq)?);
    }
    Ok(placed)
}

fn append_in(db: &Connection, req: &AppendRequest) -> PortCall<AppendResult> {
    let run_id = req.run_id.as_str();
    let placed = placed_in(db, req)?;
    let head = head_in(db, &req.run_id)?;
    let current = db
        .prepare_cached("SELECT lease FROM log_heads WHERE run_id = ?")
        .map_err(sql)?
        .query_row([run_id], |row| row.get::<_, i64>(0))
        .optional()
        .map_err(sql)?;
    let facts = LogFacts {
        head,
        current: current.map(counted).transpose()?,
        placed: &|id| placed.get(id).copied(),
    };
    if let Some(answer) = append_verdict(&facts, req) {
        return Ok(answer);
    }
    let lease = stored(req.lease)?;
    let mut insert = db
        .prepare_cached("INSERT INTO events (run_id, seq, id, at, json) VALUES (?, ?, ?, ?, ?)")
        .map_err(sql)?;
    let mut seq = head;
    let mut ended = false;
    for event in &req.events {
        seq = seq.checked_add(1).ok_or_else(|| sql("the log is full"))?;
        let event = Event {
            seq,
            event: event.clone(),
        };
        // Only the first event of a log is the run's start.
        if seq == 1
            && let Payload::Decision(Decision::RunStarted(start)) = &event.payload
            && let Some(labels) = &start.labels
        {
            for (name, value) in labels {
                db.prepare_cached(
                    "INSERT OR IGNORE INTO log_labels (run_id, name, value) VALUES (?, ?, ?)",
                )
                .map_err(sql)?
                .execute(params![run_id, name.as_str(), value.as_str()])
                .map_err(sql)?;
            }
        }
        ended |= matches!(&event.payload, Payload::Decision(made) if made.is_terminal());
        let json = serde_json::to_string(&event)?;
        insert
            .execute(params![
                run_id,
                stored(seq)?,
                event.id.as_str(),
                event.at.as_str(),
                json
            ])
            .map_err(sql)?;
    }
    db.prepare_cached(
        "INSERT INTO log_heads (run_id, lease) VALUES (?, ?)
         ON CONFLICT (run_id) DO UPDATE SET lease = excluded.lease",
    )
    .map_err(sql)?
    .execute(params![run_id, lease])
    .map_err(sql)?;
    if !req.events.is_empty() {
        // Under the append's write lock, so revs are taken in commit order.
        db.prepare_cached(
            "INSERT INTO log_runs (run_id, rev, ended)
             VALUES (?, (SELECT COALESCE(MAX(rev), 0) + 1 FROM log_runs), ?)
             ON CONFLICT (run_id) DO UPDATE SET rev = excluded.rev,
             ended = MAX(ended, excluded.ended)",
        )
        .map_err(sql)?
        .execute(params![run_id, i64::from(ended)])
        .map_err(sql)?;
    }
    Ok(AppendResult::Ok {
        head: seq,
        owed: false,
    })
}

fn read_in(db: &Connection, req: &ReadRequest) -> PortCall<Vec<Event>> {
    // A place past what SQLite counts to is past any log, and SQLite reads
    // LIMIT -1 as no limit.
    let from = req
        .from_seq
        .map_or(1, |seq| i64::try_from(seq.get()).unwrap_or(i64::MAX));
    let limit = req
        .limit
        .map_or(-1, |limit| i64::try_from(limit).unwrap_or(-1));
    let mut query = db
        .prepare_cached(
            "SELECT json FROM events WHERE run_id = ? AND seq >= ? ORDER BY seq LIMIT ?",
        )
        .map_err(sql)?;
    let mut rows = query
        .query(params![req.run_id.as_str(), from, limit])
        .map_err(sql)?;
    let mut events = Vec::new();
    let mut total: u64 = 0;
    while let Some(row) = rows.next().map_err(sql)? {
        let json: String = row.get(0).map_err(sql)?;
        let event: serde_json::Value = serde_json::from_str(&json)?;
        // Never less than the first event, so a reader always makes progress.
        if let Some(max) = req.max_bytes {
            let bytes = u64::try_from(jcs_bytes(&event)).unwrap_or(u64::MAX);
            total = total.saturating_add(bytes);
            if !events.is_empty() && total > max.get() {
                break;
            }
        }
        let event = parse_event(event).map_err(|error| {
            let kind = match error {
                ParseError::UnsupportedFormat { .. } => PortErrorKind::UnsupportedFormat,
                _ => PortErrorKind::Failed,
            };
            PortError::of(kind, error.to_string()).with_source(error)
        })?;
        events.push(event);
    }
    Ok(events)
}

/// The page `req` asks for, in `rev` order from its cursor, which is the
/// `rev` of the last run it listed.
fn list_in(db: &Connection, req: &ListRunsRequest) -> PortCall<RunsPage> {
    let cursor = req.cursor.as_ref().map(|cursor| cursor.parse::<u64>());
    let cursor = cursor.transpose().map_err(|error| {
        let message = "the cursor is none of this store's";
        PortError::of(PortErrorKind::Refused, message).with_source(error)
    })?;
    let mut wheres = String::from("1 = 1");
    let mut values: Vec<SqlValue> = Vec::new();
    if let Some(cursor) = cursor {
        wheres.push_str(if req.newest {
            " AND r.rev < ?"
        } else {
            " AND r.rev > ?"
        });
        values.push(SqlValue::Integer(i64::try_from(cursor).unwrap_or(i64::MAX)));
    }
    if req.live {
        wheres.push_str(" AND r.ended = 0");
    }
    for (name, value) in req.labels.iter().flat_map(|labels| labels.iter()) {
        wheres.push_str(
            " AND r.run_id IN (SELECT run_id FROM log_labels WHERE name = ? AND value = ?)",
        );
        values.push(SqlValue::Text(name.as_str().to_owned()));
        values.push(SqlValue::Text(value.as_str().to_owned()));
    }
    let limit = req
        .limit
        .map_or(-1, |limit| i64::try_from(limit.get()).unwrap_or(-1));
    values.push(SqlValue::Integer(limit));
    let order = if req.newest { "DESC" } else { "ASC" };
    let text = format!(
        "SELECT r.run_id, r.rev FROM log_runs r WHERE {wheres} ORDER BY r.rev {order} LIMIT ?"
    );
    let mut query = db.prepare_cached(&text).map_err(sql)?;
    let rows = query
        .query_map(params_from_iter(values), |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })
        .map_err(sql)?;
    let mut page = RunsPage {
        run_ids: Vec::new(),
        cursor: None,
    };
    for row in rows {
        let (run_id, rev) = row.map_err(sql)?;
        page.run_ids.push(Id::new(run_id).map_err(sql)?);
        page.cursor = Some(rev.to_string());
    }
    Ok(page)
}

#[async_trait]
impl LogStore for Database {
    async fn append(&self, req: AppendRequest) -> PortCall<AppendResult> {
        check_append(&req).map_err(|issues| {
            let message = format!("not an append a store takes: {issues}");
            PortError::of(PortErrorKind::Refused, message)
        })?;
        // One immediate transaction, so judging and writing are one step.
        self.write_db(|tx| append_in(tx, &req))
    }

    async fn read(&self, req: ReadRequest) -> PortCall<Vec<Event>> {
        self.read_db(|db| read_in(db, &req))
    }
}

#[async_trait]
impl NodeLog for Database {
    async fn head(&self, run_id: &Id) -> PortCall<u64> {
        self.read_db(|db| head_in(db, run_id))
    }

    async fn list_runs(&self, req: ListRunsRequest) -> PortCall<RunsPage> {
        self.read_db(|db| list_in(db, &req))
    }

    async fn delete(&self, run_id: &Id) -> PortCall<()> {
        self.write_db(|tx| {
            for table in TABLES {
                tx.execute(
                    &format!("DELETE FROM {table} WHERE run_id = ?"),
                    [run_id.as_str()],
                )
                .map_err(sql)?;
            }
            Ok(())
        })
    }
}
