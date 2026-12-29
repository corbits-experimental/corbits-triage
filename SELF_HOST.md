# Self-Hosting Corbits Triage

This guide covers running Corbits Triage reviews locally or in CI against cloud or self-hosted models.

## Requirements

- Rust toolchain 1.91 or newer (`Cargo.toml` uses Rust edition 2024 and sets `rust-version = "1.91"`).
- Install Bubblewrap at `/usr/bin/bwrap` on Linux with user namespaces available. On macOS, use the built-in `/usr/bin/sandbox-exec`.
- Any operating system (macOS, Linux, or Windows) can compile the seven pure workspace crates to `wasm32-unknown-unknown`.

## Running against an OpenAI-compatible endpoint

Reviews talk to any OpenAI-compatible `/v1/chat/completions` API. `TRIAGE_API_BASE_URL` automatically appends `/v1/chat/completions` or `/chat/completions` when omitted.

Remote endpoints must use `https://`. Plain `http://` is restricted to `localhost` and `127.0.0.1`.

### Cloud API or HTTPS gateway

```sh
export TRIAGE_API_BASE_URL="https://api.openai.com/v1"
export TRIAGE_MODEL="gpt-4.1"
export TRIAGE_API_KEY="sk-..."

cargo run --release -p triage-cli -- review \
  --repo /path/to/repo \
  --base HEAD~1 \
  --head HEAD
```

### Self-hosted inference server (vLLM, LM Studio, or local Qwen)

For a local server on loopback without authentication, omit `TRIAGE_API_KEY`:

```sh
export TRIAGE_API_BASE_URL="http://127.0.0.1:8000/v1"
export TRIAGE_MODEL="Qwen/Qwen3-Coder-30B-A3B-Instruct"

cargo run --release -p triage-cli -- review \
  --repo /path/to/repo \
  --base origin/main \
  --head HEAD
```

For an internal `https://` cluster signed by a private CA, point `TRIAGE_CA_CERT` at a PEM certificate bundle (up to 1 MiB):

```sh
export TRIAGE_API_BASE_URL="https://llm.example.test/v1"
export TRIAGE_MODEL="Qwen/Qwen3-Coder-30B-A3B-Instruct"
export TRIAGE_CA_CERT="/etc/ssl/certs/internal-ca.pem"
```

`TRIAGE_CA_CERT` is rejected when paired with an `http://` endpoint.

`--head` must be checked out with no uncommitted changes to tracked files, because analyzers read the working tree.

## Choosing a sandbox backend

Linux selects `--sandbox bubblewrap`. macOS selects `--sandbox seatbelt`. Both backends allow Git history and read-only checkout access, clear the command environment and deny external network access. Linux gives each review a private scratch directory. Keep secrets out of the checkout.

If the selected backend cannot run, the review stops. On Linux, check that the host allows Bubblewrap to create user namespaces.

Use `--sandbox off` only for trusted reviews. Commands run with your account's file and network access. They can edit the checkout, read secrets and contact external services. Triage clears inherited environment variables before starting the shell.

## Review round caps, context inputs, and output formats

Use CLI flags to control review rounds, PR context, comment delivery, and report format:

- `--review-round <N>`: Current pull request review round (default `1`, minimum `1`).
- `--max-review-rounds <N>`: Maximum automatic review rounds before human handoff (default `2`; pass `0` for unlimited). When `--review-round` exceeds `--max-review-rounds`, Stage 1 skips automated analysis and emits a human handoff summary.
- `--max-turns <N>`, `--steer-turn <N>`, `--wrap-up-turn <N>`, `--verifier-max-turns <N>`: Configure the agent exploration and wrap-up turn budget (`25 / 45 / 50` default for every analyzer lens and `12 / 20 / 25` default for the skeptic verifier, capped to `--max-turns` when unset; pass `0` to disable a cap or milestone; `--wrap-up-turn` requires a bounded `--max-turns`).
- `--lenses <LIST>` and `--disable-lenses <LIST>`: Enable or skip comma-separated review lenses (`intent`, `architecture`, `logic`, `contracts`, `security`, `simplicity`, `busywork`, or full `triage.review.<lens>` IDs); overrides `TRIAGE_LENSES` and `TRIAGE_DISABLE_LENSES`.
- `--json`: Emit a structured JSON report instead of Markdown.
- `--delivery <MODE>`: Select comment delivery mode (`both`, `inline`, `summary`, or `none`; default `both`).
- `--docs-dir <DIR>`: Load `.md` and `.txt` specification files into Stage 2 (up to 64 files, 2 MiB per file, 8 MiB total, truncated to 128 KiB per prompt document; symlinks escaping `--docs-dir` and excess files/bytes are skipped or truncated with a stderr warning).
- `--pr-title <TITLE>` and `--pr-body-file <FILE>`: Pass pull request title and body text (up to 2 MiB) into Stage 2.
- `--allow-partial`: Exit `0` even if one or more analyzer lenses fail during the review (by default, partial lens failures exit `1`).

Run `cargo run -p triage-cli -- review --help` to inspect all flags, including `--reasoning-effort`, `--advisory-only`, `--auto-merge-on-clean`, `--all-findings`, `--allow-partial`, `--no-verifier`, `--no-dep-delta`, and `--no-code-graph`.

## Supported environment variables

| Variable | Fallback | Default | Description |
| --- | --- | --- | --- |
| `TRIAGE_API_BASE_URL` | `OPENAI_BASE_URL` | Required | Base URL for an OpenAI-compatible chat completions endpoint. Remote hosts require `https://`; `http://` is restricted to `localhost` and `127.0.0.1`. |
| `TRIAGE_MODEL` | `OPENAI_MODEL` | Required | Model identifier sent to analyzers, the verifier, and the brief synthesizer. |
| `TRIAGE_API_KEY` | `OPENAI_API_KEY` | None | Optional bearer token sent in the `Authorization` header. |
| `TRIAGE_CA_CERT` | None | None | Optional PEM CA certificate file path (up to 1 MiB) for private `https://` endpoints. |
| `TRIAGE_TIMEOUT_SECS` | None | `300` | Per-request HTTP timeout in seconds. |
| `TRIAGE_MAX_TURNS` | None | `50` | Maximum shell tool turns per analyzer run across all lenses (`0` disables the turn cap). Overridden by `--max-turns`. |
| `TRIAGE_STEER_TURN` | None | `25` (`max_turns / 2`) | Completed-turn milestone for the soft check-in prompt (`0` disables the check-in). Overridden by `--steer-turn`. |
| `TRIAGE_WRAP_UP_TURN` | None | `45` (`max_turns - 5`) | Completed-turn milestone for the remaining-turns wrap-up warning (`0` disables the warning; requires a bounded `max_turns`). Overridden by `--wrap-up-turn`. |
| `TRIAGE_VERIFIER_MAX_TURNS` | None | `25` (capped to `max_turns`) | Maximum shell tool turns for the skeptic verifier (default check-in `12`, wrap-up `20`; `0` disables the turn cap). Overridden by `--verifier-max-turns`. |
| `TRIAGE_REASONING_EFFORT` | None | `adaptive` | Reasoning effort mode (`adaptive`, `low`, `medium`, `high`, `xhigh`, or `default`). Overridden by `--reasoning-effort`. |
| `TRIAGE_LENSES` | None | All 7 lenses | Comma-separated review lenses to enable (`intent`, `architecture`, `logic`, `contracts`, `security`, `simplicity`, `busywork`). Overridden by `--lenses`. |
| `TRIAGE_DISABLE_LENSES` | None | None | Comma-separated review lenses to skip (`intent`, `architecture`, `logic`, `contracts`, `security`, `simplicity`, `busywork`). Overridden by `--disable-lenses`. |

## Verification

Run formatting, lints, workspace tests, and the seven-crate WebAssembly build check:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo clippy --target wasm32-unknown-unknown --no-default-features \
  -p triage-proto \
  -p triage-git \
  -p triage-llm \
  -p plugin-docs \
  -p plugin-dep-delta \
  -p plugin-github \
  -p plugin-review-pack \
  -- -D warnings
```
