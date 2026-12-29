CREATE TABLE IF NOT EXISTS blobs (
  run_id TEXT NOT NULL, id TEXT NOT NULL, bytes BLOB NOT NULL,
  PRIMARY KEY (run_id, id));
CREATE TABLE IF NOT EXISTS blobs_closed (run_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS inbox (
  run_id TEXT NOT NULL, input_id TEXT NOT NULL, json TEXT NOT NULL,
  due INTEGER NOT NULL,
  PRIMARY KEY (run_id, input_id));
CREATE INDEX IF NOT EXISTS inbox_due ON inbox (due);
CREATE TABLE IF NOT EXISTS inbox_closed (run_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS leases (
  run_id TEXT PRIMARY KEY, lease INTEGER NOT NULL, executor_id TEXT,
  expires_at INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS leases_abandoned ON leases (expires_at)
  WHERE expires_at > 0;
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT NOT NULL, seq INTEGER NOT NULL, id TEXT NOT NULL,
  at TEXT NOT NULL, json TEXT NOT NULL,
  UNIQUE (run_id, seq), UNIQUE (run_id, id));
CREATE TABLE IF NOT EXISTS log_heads (
  run_id TEXT PRIMARY KEY, lease INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS log_runs (
  run_id TEXT PRIMARY KEY, rev INTEGER NOT NULL UNIQUE,
  ended INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS log_labels (
  run_id TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL,
  PRIMARY KEY (name, value, run_id));
