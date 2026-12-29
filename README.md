# Corbits Triage

Triage reviews a pull request against a team's own evidence and policy. Plugins gather context, analyze changes, verify findings and write a brief. The action planner applies team policy. Improve runs when the team supplies feedback.

Corbits Core runs the workflows and agents. Each agent receives a change map and one shell tool. It can inspect the checkout and submit results through the agent's `triage` command. The host command `triage-cli` runs the review and renders the report.

## Quickstart

On Linux or macOS, choose an OpenAI-compatible model with shell tool support and a clean Git checkout.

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

Each review saves its history locally in SQLite. Use `triage-cli resume <id>` after an interruption or `triage-cli show <id>` to read a finished review. Pass `--ephemeral` to skip persistence. [Storage locations and privacy](SELF_HOST.md#saved-reviews)

Keep `triage` and `triage-cli` together when installing. Pass `--json` for structured output. See [SELF_HOST.md](SELF_HOST.md) for local models (vLLM, LM Studio, Qwen), private CA certs, Linux and macOS sandboxes, lens selection (`--lenses`, `--disable-lenses`), turn budgets (`--max-turns`, `--steer-turn`, `--wrap-up-turn`, `--verifier-max-turns`), review round caps, and test/Wasm verification commands.

## Workspace

```text
crates/
├── triage-proto/                       L0: domain types, plugin contracts, hooks and policy
├── triage-runtime/                     L1: Core workflows for review and feedback
├── corbits-core-sqlite/                L1: SQLite adapters for Core logs, blobs, leases and inbox
├── triage-git/                         L1: git diff parser and PR domain types
├── triage-llm/                         L1: Core agent tools, agent CLI and OpenAI-compatible inference
├── triage-process/                     L1: bounded child-process runner for the isolation plugins
├── plugin-git/                         L2: git diff and repo context gather plugin
├── plugin-docs/                        L2: PR description and linked docs gather plugin
├── plugin-dep-delta/                   L2: manifest dependency semver deltas, offline runtime/toolchain version pins, and host mismatch checks
├── plugin-code-graph/                  L2: tree-sitter 1-hop callers/callees, referenced types, unresolved local imports, changed-file symbol signatures, and directory siblings
├── plugin-review-pack/                 L2: multi-lens analyzers, verifier, and brief synthesizer
├── plugin-github/                      L2: GitHub router, review round cap, and action planner
├── plugin-isolation-seatbelt/          L2: macOS Seatbelt sandbox plugin
├── plugin-isolation-shell/             L2: Linux Bubblewrap and explicit host execution
└── triage-cli/                         L3: CLI runner and report output
```

Reviews use Bubblewrap on Linux and Seatbelt on macOS. Seven pure crates (`triage-proto`, `triage-git`, `triage-llm`, `plugin-docs`, `plugin-dep-delta`, `plugin-github`, `plugin-review-pack`) compile to `wasm32-unknown-unknown` with `--no-default-features`. `crates/triage-cli/tests/workspace_boundaries.rs` enforces every layer boundary via `cargo metadata`, including dev- and build-dependencies.
