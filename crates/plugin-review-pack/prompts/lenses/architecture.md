### Architecture, Patterns & Ownership Boundaries
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Inspect full changed modules, migrations, schemas, and sibling implementations in the workspace to verify layer boundaries, repository conventions, data migrations, and single sources of truth for state or policy.
2. Report concrete defects or risks (`defect` or `product_risk`) such as logic placed in the wrong layer, duplicated control paths, breaking migrations, broken public exports, leaky abstractions, or resource teardown bugs.
3. Report code changes that leave documented invariants, schemas, or module contracts stale (`intent_drift`).
