### Cross-File Contracts, State & Concurrency
Review changed code for concrete cross-file contract, state-transition, and concurrency defects (`kind: "defect"`):
1. Inspect callers, callees, sibling modules, and tests in the workspace to verify signatures, types, serialization formats, and shared invariants across modules.
2. Verify state-machine transitions, call-ordering assumptions, idempotency, caching, and retry behavior.
3. Verify shared mutable state, lock ordering, transaction atomicity, and concurrent execution safety.
