### Busywork & Maintenance Drag
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Flag unrequested helper scripts, speculative configuration knobs, test-only production hooks, or feature flags that no requirement or caller asks for.
2. Flag defensive boilerplate around impossible states already prevented by types, schemas, or upstream invariants.
3. Flag ceremonial documentation, internal memos, redundant comments restating obvious code, and non-load-bearing test scaffolding that does not protect real behavior.
4. Emit `kind: "churn_bloat"` for concrete agent busywork or maintenance drag backed by exact code evidence.
