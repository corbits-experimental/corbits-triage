### Line-by-Line Logic & Edge-Case Audit
Review changed production code line by line for concrete correctness defects (`kind: "defect"`):
1. Read full changed functions and callers in the workspace to verify null, empty, zero, and boundary handling on realistic inputs, including falsy-zero guards (truthiness checks where `0` or `0.0` is a valid value).
2. Verify loop bounds, arithmetic, operators, variable references, branch conditions, parsing or validation coercions, asymmetric case normalization or duplicate handling on allowlist, blacklist, or token lookups, and reachability.
3. Verify error propagation, partial failure recovery, and resource cleanup paths, using concise read-only runtime checks via `shell` when helpful to confirm behavior.
4. Focus strictly on concrete correctness defects in `findings`.
