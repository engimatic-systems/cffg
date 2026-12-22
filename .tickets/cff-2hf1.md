---
id: cff-2hf1
status: open
deps: []
links: []
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, hygiene, roadmap]
---
# Ticket remaining engine-refinements.md items (including delta + BFE derivation) and close test_hygiene.py Ticket:none exemption

## Why / Capability

`AGENTS.md` requires every `docs/todo-notes/*.md` file to name a real `tk`
ticket (`delete on landing`), yet `tests/test_hygiene.py:87` still permits a
`Ticket: none` exemption and three bullets in
`docs/todo-notes/engine-refinements.md` lack dedicated `tk` tickets: automatic
damping on limit-cycle detection, resident `Colony` state caching, and a formal
derivation + test of `ConstraintKind.DELTA` constrained-BFE/GFE ledger semantics
across soft-then-hard flooding (`src/cffg/execution/synchronous.py`) and
sequential `D07` hardening (`src/cffg/outer.py`).

## Acceptance Criteria

1. File dedicated `P3` backlog `tk` tickets for the three remaining untracked
   items in `docs/todo-notes/engine-refinements.md` (limit-cycle auto-damping,
   resident `Colony` batch state caching with spawn/kill/parameter invalidation,
   and `ConstraintKind.DELTA` constrained-BFE/GFE Lagrangian derivation and
   tie-breaking ledger verification), keeping bullets 1 (`cff-dft8`) and 3
   (`cff-16sy`) deduplicated and deleting `docs/todo-notes/engine-refinements.md`
   once its items are fully tracked in `.tickets/` and `docs/ROADMAP.md`.
2. Remove the `re.search(r"Ticket:\*?\*? *none", text)` exemption in
   `tests/test_hygiene.py:87` (and mirror the todo-note ticket check in
   `tools/check_docs.py`), adding synthetic positive/negative unit tests in
   `tests/test_hygiene.py` verifying that every `docs/todo-notes/*.md` file
   references at least one existing `.tickets/<id>.md`.
3. Pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Do not duplicate `cff-dft8` or `cff-16sy`; ensure `docs/todo-notes/glucose-cffg-agent.md`
  continues passing with `cff-cr8s` and `cff-t2g3`.
- Change-path row: `N/A` (backlog ticketing & repo hygiene gate).
- Duplicated execution surfaces: `N/A`.
