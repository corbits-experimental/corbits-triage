# Triage

Triage is a modular Rust code review pipeline and protocol. It structures pull-request review into six typed stages:

`Route -> Gather -> Analyze -> Synthesize -> Act -> Improve`

## Architecture

The workspace enforces a strict four-layer dependency hierarchy from core protocol down to the CLI host.

| Layer | Crate(s) | Responsibility |
| --- | --- | --- |
| L0 | `triage-proto` | Domain-neutral 6-stage engine, typed artifact store, hooks, policy snapshots, and isolation trait. |
| L1 | `triage-git`, `triage-llm` | Git diff and PR domain types, bounded git subprocess helpers, synchronous OpenAI-compatible HTTP client, and shell agent loop. |
| L2 | `plugin-git`, `plugin-docs`, `plugin-dep-delta`, `plugin-code-graph`, `plugin-review-pack`, `plugin-github` | Six single-purpose plugins covering git context, linked documents, dependency manifest deltas, tree-sitter code graphs, multi-lens review with skeptic verification, and GitHub routing and action planning. |
| L3 | `triage-cli` | Composition root, CLI runner, scripted offline mock mode, and macOS `sandbox-exec` isolation adapter. |

An integration test in `crates/triage-cli/tests/workspace_boundaries.rs` parses `cargo metadata` and rejects any cross-layer or non-allowlisted dependency.

The workspace uses a small synchronous dependency set: `serde`, `serde_json`, `sha2`, `thiserror`, `clap`, `toml`, `semver`, `ureq`, plus `tree-sitter` in `plugin-code-graph`. It uses zero `tokio` and zero `reqwest`.

## Quickstart

### Offline Mock Smoke Run

Run the full pipeline offline against the current repository with scripted responses and mock isolation:

```sh
cargo run -p triage-cli -- review --repo . --mock
```

Pass `--json` to emit a structured JSON report instead of Markdown.

### Live OpenAI-Compatible Run

Set an OpenAI-compatible endpoint and model, then run `triage-cli review`:

```sh
export TRIAGE_API_BASE_URL="https://api.openai.com/v1"
export TRIAGE_MODEL="gpt-4.1"
export TRIAGE_API_KEY="sk-..."

cargo run --release -p triage-cli -- review --repo /path/to/repo --base HEAD~1 --head HEAD
```

Supported environment variables:

- `TRIAGE_API_BASE_URL` (or `OPENAI_BASE_URL`): Base URL for `/v1/chat/completions`. Plain `http://` is restricted to `127.0.0.1` and `localhost`.
- `TRIAGE_MODEL` (or `OPENAI_MODEL`): Model identifier for analyzers, skeptic verifier, and brief synthesizer.
- `TRIAGE_API_KEY` (or `OPENAI_API_KEY`): Optional bearer token for the endpoint.
- `TRIAGE_CA_CERT`: Optional PEM CA certificate path for `https://` endpoints.
- `TRIAGE_REASONING_EFFORT`: Reasoning effort mode (`adaptive`, `low`, `medium`, `high`, `xhigh`, or `default`). Defaults to `adaptive`.
- `TRIAGE_MAX_TURNS`: Maximum shell agent turns per analyzer and verifier (`0` disables the limit). Defaults to `12` for analyzers and `8` for the verifier.
- `TRIAGE_TIMEOUT_SECS`: Per-request HTTP timeout in seconds. Defaults to `300`.

### Host Isolation Note

Live mode executes read-only analyzer and verifier shell commands inside macOS `/usr/bin/sandbox-exec` (Seatbelt). The profile enforces read-only repository access, denied network egress, denied `$HOME` reads, bounded output capture, and wall-clock timeouts. Non-macOS hosts fail closed with `IsolationError::Unavailable` in live mode; `--mock` mode runs offline on any host.

## Verification

Run formatting, lints, and tests across the entire workspace:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
