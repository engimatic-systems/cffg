---
id: cff-dpif
status: closed
deps: [cff-0qi8]
links: []
created: 2026-12-20T03:07:30Z
type: bug
priority: 1
assignee: coopwilliams
external-ref: gh-330
---
# Preserve cache hits at SQLite capacity and check cross-process eviction

A recency index split can exhaust the database page budget after a successful executable read. Keep the hit usable even with strict JAX cache errors.

## Design

Tooling verification path in tooling-and-studio.md. No engine change-path row. Cover shared SQLite storage across pytest and xdist processes. Host/JIT kernels, schedules, serialization and numerical rules are unchanged.

## Acceptance Criteria

Fill a multi-page recency index with hundreds of entries and no free pages. Hits still return their bytes within the size limit. Surface unrelated SQLite errors. Exercise contended eviction in separate processes, check integrity and run the complete dashboard.


## Notes

**2026-12-20T03:08:46Z**

Reproduced SQLITE_FULL during UPDATE with 1,000 entries and zero free pages. A full recency index now leaves the old timestamp in place and returns the bytes. A query-only connection still raised SQLITE_READONLY. All nine tests in uv run pytest -q tests/test_suite_cache.py passed, including four spawned processes writing against one cap and a final integrity check. Full dashboard validation follows the related settings change.

**2026-12-20T03:24:12Z**

Fixed in 58183a73. The capacity and four-process tests also passed three repeat runs. At 6e524a47 the complete four-worker dashboard recorded 3,877 passes in 331.692 s. A second run with an explicit directory override and strict cache errors exited zero with 3,877 passes in 335.089 s. At capacity a hit may retain its previous timestamp until space is available. Ready for review on PR #330.
