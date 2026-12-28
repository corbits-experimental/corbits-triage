# Corbits Triage

The ability to determine what should or should not ship is not something a product can define for a team. Triage is a modular Rust code review pipeline built around six stages (`Route -> Gather -> Analyze -> Brief -> Action Gate -> Improve`) so teams can set their own bar for what ships without fighting the tool.

This repo is the Rust prototype built to test the pipeline, shared prompt caching, sandbox isolation, and review quality ahead of Corbits Core integration. On Martian's 50-PR offline benchmark, it scored 55.0% F1 and 69.7% High/Critical bug recall running Qwen4-35B-A3B with no codebase index and no Stage 6 improvement loop yet.

## Quickstart

Export any OpenAI-compatible endpoint and model, then run `triage-cli` against a local git repo:

```sh
export TRIAGE_API_BASE_URL="https://api.openai.com/v1"
export TRIAGE_MODEL="gpt-4.1"
export TRIAGE_API_KEY="sk-..."

cargo run --release -p triage-cli -- review \
  --repo /path/to/repo \
  --base HEAD~1 \
  --head HEAD
```

Pass `--json` for structured output. See [SELF_HOST.md](SELF_HOST.md) for local models (vLLM, LM Studio, Qwen), private CA certs, Apple `container` microVMs (`--sandbox apple-container`), lens selection (`--lenses`, `--disable-lenses`), turn budgets (`--max-turns`, `--steer-turn`, `--wrap-up-turn`, `--verifier-max-turns`), review round caps, and test/Wasm verification commands.

## Improve rules from human feedback

Save the output of `triage-cli review --json`. In the saved file, add a `feedback` field to each finding you checked. Use `accepted`, `fixed` or `false_positive`. Leave unchecked findings unlabelled.

```sh
triage-cli improve review-1.json review-2.json --min-samples 5 --false-positive-bps 8000
```

This example proposes moving a rule to shadow mode if at least five findings have labels and at least 80 percent are false positives. Choose both settings for your team. Only combine reports that use the same rule definitions. The command rejects repeated labels for the same finding, subject and revision. It never changes your policy.

## Workspace

```text
crates/
├── triage-proto/                       L0: 6-stage engine, ReviewSession, IsolationPolicy, Access
├── triage-git/                         L1: git diff parser and PR domain types
├── triage-llm/                         L1: synchronous OpenAI-compatible client and ShellAgentSession
├── triage-process/                     L1: bounded child-process runner for the isolation plugins
├── plugin-git/                         L2: git diff and repo context gather plugin
├── plugin-docs/                        L2: PR description and linked docs gather plugin
├── plugin-dep-delta/                   L2: manifest dependency semver deltas, offline runtime/toolchain version pins, and host mismatch checks
├── plugin-code-graph/                  L2: tree-sitter 1-hop callers/callees, referenced types, unresolved local imports, changed-file symbol signatures, and directory siblings
├── plugin-review-pack/                 L2: multi-lens analyzers, verifier, and brief synthesizer
├── plugin-github/                      L2: GitHub router, review round cap, and action planner
├── plugin-isolation-seatbelt/          L2: macOS Seatbelt sandbox plugin
├── plugin-isolation-apple-container/   L2: Apple container Linux microVM plugin
└── triage-cli/                         L3: CLI runner and report output
```

Reviews isolate analyzer shell commands with macOS Seatbelt by default or Apple `container` Linux microVMs (`--sandbox apple-container`). Seven pure crates (`triage-proto`, `triage-git`, `triage-llm`, `plugin-docs`, `plugin-dep-delta`, `plugin-github`, `plugin-review-pack`) compile to `wasm32-unknown-unknown` with `--no-default-features`. `crates/triage-cli/tests/workspace_boundaries.rs` enforces every layer boundary via `cargo metadata`, including dev- and build-dependencies.
