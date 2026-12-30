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

cargo build --locked --release -p triage-cli --bins
./target/release/triage-cli review \
  --repo /path/to/repo \
  --base HEAD~1 \
  --head HEAD
```

### Self-hosted inference server (vLLM, LM Studio, or local Qwen)

For a local server on loopback without authentication, omit `TRIAGE_API_KEY`:

```sh
export TRIAGE_API_BASE_URL="http://127.0.0.1:8000/v1"
export TRIAGE_MODEL="Qwen/Qwen3-Coder-30B-A3B-Instruct"

cargo build --locked --release -p triage-cli --bins
./target/release/triage-cli review \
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

Linux selects `--sandbox bubblewrap`. macOS selects `--sandbox seatbelt`. Both backends allow Git history and read-only checkout access, clear the command environment and deny external network access. Both give each review a private scratch directory. Use `$TMPDIR` on macOS and `/tmp` on Linux. Keep secrets out of the checkout.

If the selected backend cannot run, the review stops. On Linux, check that the host allows Bubblewrap to create user namespaces.

Use `--sandbox off` only for trusted reviews. Commands run with your account's file and network access. They can edit the checkout, read secrets and contact external services. Triage clears inherited environment variables before starting the shell.

## How agents submit work

Run `triage-cli review` on the host. Each agent gets one tool, a shell in the selected environment. Build both executables once and keep them together when installing. The host puts `triage` on the shell’s path. The agent can use it on the first call. Run `triage --help` there to see the current module’s commands.

An analyzer can inspect the mapped files and Git history, then submit findings individually. The verifier submits a decision for each candidate. The briefer submits its recommendation and any open questions. The CLI sends each command to the active module over a private Unix socket. A successful command prints a receipt. A rejection prints a correction to stderr and exits with a nonzero status, so `&&` stops the sequence. Resubmit a corrected finding or verdict directly when it identifies one rejected item. If the match is ambiguous, use the numbered `triage retry` command in the error. Finish with `--done` on the last submission or run `triage done` separately. A stage with unresolved rejections or missing verdicts cannot finish. An interrupted stage keeps accepted work and records the interruption.

A module implements [Commands](crates/triage-llm/src/agent_cli.rs) to define its help, validation and completion rules. See the [verifier](crates/plugin-review-pack/src/verifier.rs) for an example. The host can still print the finished review with `--json`.

### Evidence on a finding

File the issue and its evidence together. The analyzer checks every field before saving the finding. Omit both location flags for a review-wide finding.

```sh
triage finding --path src/unit.rs --line 12 --kind defect --severity high \
  --title 'Wait uses seconds' --impact 'The job waits 1000 times too long' \
  --evidence 'wait_ms is passed to from_secs'
```

The receipt gives this agent an ID such as `F1`. Use it to add evidence before finishing. The same evidence is added only once. An append cannot change the original fields or another agent’s finding.

```sh
triage finding --append F1 \
  --evidence-json timing '{"expected_ms":5,"observed_ms":5000}' \
  --evidence-file trace ./trace.bin --done
```

You can include all evidence flags in the first command. The review pack assigns the analyzer’s `finding` rule unless you supply a specific rule such as `--rule wrong-unit`. Supply `--confidence 95` for a 95% estimate. Omit it to record unknown (`null`). For otherwise equal findings, an explicit estimate ranks ahead of an unknown one, even at zero.

The GitHub planner includes only the first observation when it is plain text labeled `text`. Keep sensitive details out of public fields such as the title, impact and primary observation. The verifier receives text and JSON. It sees only filenames for binary attachments.

The local JSON report stores `findings[].evidence` as a list of `{kind, data}` entries. The agent CLI reads a file inside its shell. Core stores the bytes once per review. Stage results and local JSON contain the filename and a Core reference with the blob ID, media type and size. Use the reference from the current run when reading a fork. Keep local reports private. Use `--evidence recommendation 'Use milliseconds'` for advice. Evidence never authorizes a GitHub code suggestion.

## Saved reviews

Every `triage-cli review` starts a new run, even if you repeat the same command. The CLI prints a review ID when the workflow starts and includes it in the report. Set `review_id` to the printed ID before using either follow-up command.

```sh
triage-cli review --repo ./project --base main
triage-cli resume "$review_id"
triage-cli show "$review_id" --json
```

- Use `resume` after a process interruption. Keep the original checkout, PR inputs, executable and model settings available. The CLI loads the saved options and checks the inputs before resuming the workflow. A completed stage stays complete. If a tool was running when the process stopped, Core reports the interruption because that tool may already have acted.
- `show` exits successfully when it reads a finished report, including a partial one. This works without the checkout, model credentials or agent CLI. No agents run. In JSON, `findings[].verification_reason` explains why the verifier kept an issue. A missing decision leaves the reason null. Dismissals appear under `ruled_out`.
- Use `review --ephemeral` to keep the run in memory. Once the process exits, you cannot resume it or read it back.

The CLI totals model usage across the saved review. `duration_ms` spans the first to last workflow event, including time paused. `llm_calls` counts successful model responses. `llm_retries` counts requests following a failed inference, so a successful retry contributes to both. `executed_commands` counts agent shell commands. The Git preflight is separate in `host_commands_this_invocation` and is zero for `show`. If `metrics.incomplete` is true, some measurements were unavailable and the totals are partial.

Keep the state directory private. It contains source material, prompts, commands, findings and attachments. Each review has its own SQLite database under `<directory>/<review-id>/reviews.sqlite3`. Multiple reviews can run at once. Only one process can own a given review.

By default the directory is `$XDG_STATE_HOME/triage/reviews` when that variable specifies an absolute path. Otherwise it is `~/.local/state/triage/reviews` on Linux or `~/Library/Application Support/triage/reviews` on macOS. To override it, pass the same `--checkpoint-dir <directory>` outside the checkout to each command. If storage fails, Triage reports the error.

For a verification experiment, open the saved Core run and fork immediately before its verification signal. Register the revised verifier and call `triage_runtime::finish` on the branch. The original findings and brief remain available. See [the integration test](crates/triage-runtime/tests/stress_test.rs).

## Review settings

Use CLI flags to control review rounds, PR context, comment delivery, and report format:

- `--review-round <N>`: Current pull request review round (default `1`, minimum `1`).
- `--max-review-rounds <N>` hands the review to a person after the specified round. The default permits any number of rounds.
- `--max-turns <N>` and `--verifier-max-turns <N>` set optional turn limits. Use `--steer-turn` and `--wrap-up-turn` to schedule reminders.
- Reviews run `logic` for correctness, `contracts` for regressions and `intent` for product and design drift. Only `intent` receives linked documents by default.
- `--lenses <LIST>` replaces that selection. For example, `--lenses intent,logic,contracts,architecture` adds a dedicated architecture review. To run the previous seven, use `--lenses intent,architecture,logic,contracts,security,simplicity,busywork`.
- `--disable-lenses <LIST>` removes lenses from the selected set. Both flags accept short names or full plugin IDs and override their corresponding environment variables.
- `--json`: Emit a structured JSON report instead of Markdown.
- `--delivery <MODE>`: Select comment delivery mode (`both`, `inline`, `summary`, or `none`; default `both`).
- `--docs-dir <DIR>` includes local Markdown and text documents as evidence. Links must resolve inside that directory.
- `--pr-title <TITLE>` and `--pr-body-file <FILE>`: Pass pull request title and body text (up to 2 MiB) into Stage 2.
- `--allow-partial` lets `review` and `resume` exit successfully even when analysis, verification or briefing was incomplete. The report still records missing coverage.

Run `cargo run -p triage-cli -- review --help` to inspect all flags, including `--reasoning-effort`, `--advisory-only`, `--auto-merge-on-clean`, `--all-findings`, `--allow-partial`, `--no-verifier`, `--no-dep-delta`, and `--no-code-graph`.

## Supported environment variables

| Variable | Fallback | Default | Description |
| --- | --- | --- | --- |
| `TRIAGE_API_BASE_URL` | `OPENAI_BASE_URL` | Required | Base URL for an OpenAI-compatible chat completions endpoint. Remote hosts require `https://`; `http://` is restricted to `localhost` and `127.0.0.1`. |
| `TRIAGE_MODEL` | `OPENAI_MODEL` | Required | Model identifier sent to analyzers, the verifier, and the brief synthesizer. |
| `TRIAGE_API_KEY` | `OPENAI_API_KEY` | None | Optional bearer token sent in the `Authorization` header. |
| `TRIAGE_CA_CERT` | None | None | Optional PEM CA certificate file path (up to 1 MiB) for private `https://` endpoints. |
| `TRIAGE_TIMEOUT_SECS` | None | `300` | Per-request HTTP timeout in seconds. |
| `TRIAGE_MAX_TURNS` | None | Unlimited | Optional analyzer turn limit. |
| `TRIAGE_STEER_TURN` | None | Derived from an explicit limit | Check-in after this many turns. |
| `TRIAGE_WRAP_UP_TURN` | None | Derived from an explicit limit | Reminder to finish the review. |
| `TRIAGE_VERIFIER_MAX_TURNS` | None | Inherits the analyzer setting | Optional verifier turn limit. |
| `TRIAGE_REASONING_EFFORT` | None | `adaptive` | Reasoning effort mode (`adaptive`, `low`, `medium`, `high`, `xhigh`, or `default`). Overridden by `--reasoning-effort`. |
| `TRIAGE_LENSES` | None | `intent,logic,contracts` | Comma-separated review lenses to enable (`intent`, `architecture`, `logic`, `contracts`, `security`, `simplicity`, `busywork`). Overridden by `--lenses`. |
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

### Check native isolation

Run the following command on Linux and macOS from the repository root. It checks Git access, checkout writes, loopback networking, explicit host execution and the full agent filing path. It uses a disposable checkout and fixed replies.

```sh
cargo test --locked -p triage-cli --test cli_integration native_shell -- --ignored
```
