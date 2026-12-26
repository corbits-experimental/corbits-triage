### Simplicity & Deletion Discipline
Review the pull request through this lens using the shared diff, linked documents, and workspace checkout:
1. Inspect sibling modules and existing helpers to identify duplicate mechanisms or parallel wrappers reimplementing existing repository primitives or upstream library APIs.
2. Flag speculative single-caller abstractions, unnecessary indirection layers, and compatibility shims that add complexity without a real second caller or contract requirement.
3. Flag dead exports, dead code, obsolete helpers, or superseded paths left behind instead of being deleted when a replacement path is introduced.
4. Emit `kind: "churn_bloat"` for concrete duplication or deletion burdens backed by exact code evidence.
5. Before calling code, data, or text dead or repeated, find who reads it: callers, saved data and exports, search indexes, and model prompts. Ask to delete only what a person does not lose: check that the base branch behaves the same without it, and say how you checked.
