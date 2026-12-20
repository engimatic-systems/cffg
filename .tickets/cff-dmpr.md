---
id: cff-dmpr
status: closed
deps: [cff-0qi8]
links: []
created: 2026-12-20T03:07:30Z
type: bug
priority: 1
assignee: coopwilliams
external-ref: gh-330
---
# Isolate dashboard cache overrides from child processes and unrelated JAX stores

A shell cache override lets child interpreters bypass both directory checks and the database budget. Keep it private to the managed pytest store without imposing that budget on native JAX stores.

## Design

Tooling verification path in tooling-and-studio.md. No engine change-path row. Align dashboard environment, pytest controller, xdist workers and non-pytest children. Host/JIT kernels, scheduling, checkpoints and numerical rules are unchanged.

## Acceptance Criteria

Check safe, unsafe, relative, undersized and zero-size configurations, including direct opt-in, restoration on cleanup and child processes. Preserve the native size setting in unrelated directories. Verify strict cold/warm reuse and run the complete dashboard.


## Notes

**2026-12-20T03:12:16Z**

Verified that children inherited the public cache path and that the native JAX fallback required filelock at the previous head. Dashboard and opt-in pytest now pass the path through CFFG_SUITE_CACHE_DIR. A rejected store disables persistence in descendants and cleanup restores the environment. The SQLite limit stays local to the managed store. All 58 focused cache, runner and selection tests passed. With a directory override and strict cache errors, four xdist workers passed all 69 focused tests including Kalman. Only the database and rollback journal appeared in the override, with integrity_check ok. Dashboard validation follows.

**2026-12-20T03:24:12Z**

Fixed in 6e524a47. The default dashboard recorded all 3,877 passing in 331.692 s with pytest exit zero. The first wrapper lost the dashboard exit code after completion. A direct dashboard run with JAX_COMPILATION_CACHE_DIR and JAX_RAISE_PERSISTENT_CACHE_ERRORS=true exited zero with 3,877 passes in 335.089 s. Only a 467,107,840-byte database and empty rollback journal were present. No device settings changed. PR #330 is ready for re-review.
