---
id: cwp-f7sb
status: closed
deps: []
links: [cff-r864]
created: 2026-12-26T07:57:06Z
type: task
priority: 1
assignee: coopwilliams
tags: [hygiene, tools, firewall]
---
# Prune unreferenced historical scripts in tools/ and enforce tools/ hygiene

## Why / Capability

`tools/` holds ~38.2k lines across 176 files, yet only 8 files (~2.2k lines)
are active developer, CI, or Studio tooling (`dashboard.py`, `check_docs.py`,
`render_doc_diagrams.py`, `suite_cache.py`, `suite_selection.py`,
`install_studio.py`, `check_studio_help.py`, `check_studio_tour_motion.py`).
Over 33k lines are unreferenced historical pilot and benchmark scripts that
add cognitive drag without backing live tests or docs.

## Acceptance Criteria

- Audit every file under `tools/` for imports or references across `src/`,
  `tests/`, `docs/`, `examples/`, and active CI/Studio scripts. Keep all
  8 active tools plus any helper still imported by live tests or active
  derivation anchors.
- Delete unreferenced historical harnesses (`tools/pcgym_timing/`,
  `tools/extraction/`, `tools/navigation/`, `tools/continuous_goals/`, unused
  `tools/hierarchy/` scripts, and unreferenced root `tools/*.py` benchmark
  scripts); leave `tools/axiom/` coordinated with `cff-r864`. Git history
  preserves every prior benchmark receipt revision.
- Document the active-tools allowlist table in sanctioned
  `docs/architecture/tooling-and-studio.md` and enforce it in
  `tests/test_hygiene.py` so unindexed one-off experiment scripts cannot
  re-accumulate under `tools/`.
- Pass `uv run python tools/check_docs.py`,
  `uv run pytest tests/test_hygiene.py tests/test_readme.py`, and
  `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Pure subtraction and tooling hygiene; zero changes to `src/cffg/` runtime
  behavior. Report net deleted LOC separately from any moved helpers.
- Change-path row: `N/A` (isolated tooling cleanup; run the full short suite
  if any test-imported helper moves). Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-27T06:36:38Z**

Pre-code design check — Isolated tooling, change-path and all runtime surfaces N/A. No IR, Arena or Engine change. Audit of 200 tracked tools via Python AST imports, dynamic filename and path references, followed by transitive dependencies from source, tests, docs, examples, developer and Studio entry points. Preserve all eight active tools, the test history, live derivation anchors, Studio build inputs, and the local AXIOM/benchmark paths retained by cff-r864. Delete only 112 unreferenced files (24,461 lines). Use a single explicit table in tooling-and-studio.md as the allowlist for the existing hygiene suite. Verify checkout plus new unindexed files, with no new tool or second registry.

**2026-12-27T06:43:27Z**

In d822198d, deleted 112 historical tool files (24,461 lines), no moved helpers or runtime changes. Checked the remaining 88 against the active tools table, including untracked files. A temporary unindexed script failed as expected. Documentation checks caught two historical links. Pinned the receipts and old commands to bc4868af with their matching imports. uv run python tools/check_docs.py, uv run pytest tests/test_hygiene.py tests/test_readme.py (11 passed), tk dep cycle, git diff --check and uv run python tools/dashboard.py --run-suite (3944 passed, 326s) passed. Next cwp-wath should rewrite imports in all retained helpers alongside the library.
