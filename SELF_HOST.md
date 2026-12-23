# Self-Hosting Corbits Triage

This guide covers running Corbits Triage reviews locally or in CI against cloud or self-hosted models.

## Requirements

- Rust toolchain 1.91 or newer (`Cargo.toml` uses Rust edition 2024 and sets `rust-version = "1.91"`).
- Git and `/bin/sh` on Linux and macOS, or Git for Windows on `PATH` with its bundled POSIX shell.
- Optional macOS isolation backends
  - `plugin-isolation-seatbelt` (`--sandbox seatbelt`) requires `/usr/bin/sandbox-exec`.
  - `plugin-isolation-apple-container` (`--sandbox apple-container`) requires the Apple `container` CLI at `/opt/homebrew/bin/container` or `/usr/local/bin/container`.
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

Omitting `--sandbox` is equivalent to `--sandbox none`. Triage warns once on stderr and runs model-generated commands directly on the host. **Commands can write files and access the network with your permissions.** Use a dedicated VM or container for untrusted reviews.

Direct commands start in `--repo` with a scrubbed environment, a 30-second default timeout, and a 64 KiB combined stdout/stderr limit. Triage checks that the requested commit is checked out and tracked files are clean before and after direct reviews. This check does not undo changes or detect untracked files.

On Windows, Triage attempts to stop the command tree on timeout. Background processes can survive if their parent has already exited.

On macOS, choose either sandbox explicitly. If the selected backend is unavailable, the review fails without falling back to direct execution.

- `--sandbox seatbelt` (`plugin-isolation-seatbelt`): Uses macOS `/usr/bin/sandbox-exec`. The profile allows read-only access to the repository, denies network egress, denies `$HOME` reads, and clears the child environment to `PATH`, `LANG`, `LC_ALL`, `HOME=/tmp`, and `TMPDIR=/tmp`.
- `--sandbox apple-container` (`plugin-isolation-apple-container`): Launches one ephemeral Linux microVM per review with Apple's `container` CLI (`--network none`, `--read-only`, `--tmpfs /tmp`, and a read-only bind mount of the repository at `/workspace`). Pass `--container-image <IMAGE>` to override the default `debian:bookworm-slim` image. For full shell inspection, `--container-image` must provide `git` (and optionally `rg` and `python3`); bare `debian:bookworm-slim` does not pre-install `git`. The microVM is removed with `container rm -f` when the review exits.

```sh
cargo run --release -p triage-cli -- review \
  --repo /path/to/repo \
  --sandbox apple-container \
  --container-image debian:bookworm-slim
```

Both macOS sandboxes enforce the same defaults.

- Read-only repository access with zero writes to the workspace.
- Zero network egress from sandboxed commands.
- Zero host secrets or API keys exposed inside the sandbox environment.
- Bounded per-command execution (30-second default timeout and 64 KiB combined stdout/stderr capture limit).
- Fail-closed startup: unsupported operating systems or missing sandbox binaries return `IsolationError::Unavailable` instead of running commands unsandboxed.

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
