---
id: cff-tdpg
status: closed
deps: [cff-dw1s, cff-tkdc]
links: []
created: 2026-12-18T17:12:00Z
type: chore
priority: 1
assignee: coopwilliams
tags: [docs, tickets, hygiene]
---
# Enforce deleted monolithic doc-path guard across open tickets in check_docs.py

## Why / Capability

Once `cff-dw1s` (`#327`) and `cff-tkdc` (`#328`) land, zero active (`open` /
`in_progress`) tickets reference the deleted pre-`#306` monolithic paths
(`docs/ARCHITECTURE.md`, `docs/DERIVATIONS.md`). Enforcing that invariant in
`tools/check_docs.py` and `tests/test_hygiene.py` prevents newly filed or edited
tickets from reintroducing dead doc paths.

## Acceptance Criteria

1. Add `check_open_ticket_doc_paths(repo)` to `tools/check_docs.py` (invoked by
   `run_all_checks`) rejecting `ARCHITECTURE.md` / `DERIVATIONS.md` references in the
   active specification body of `status: open` and `status: in_progress` `.tickets/*.md`
   files while ignoring `status: closed` historical tickets and `## Notes` / `## Handoff`
   logs.
2. Add repository and synthetic fixture tests in `tests/test_hygiene.py`.

## Design & Guardrails

- Change-path row: isolated documentation/ticket hygiene tooling (`tools/check_docs.py`,
  `tests/test_hygiene.py`); no `src/cffg/` runtime, compiler, solver, or serialization
  behavior changes.
- Duplicated execution surfaces: `N/A`.

## Handoff

- **2026-12-18 (`docs/ticket-doc-path-gate`):**
  - Added `check_open_ticket_doc_paths` to `tools/check_docs.py` and `test_open_tickets_do_not_reference_deleted_docs` to `tests/test_hygiene.py`.
  - **Isolated validation rationale & results:** Isolated doc-hygiene check over `.tickets/*.md` markdown text only (no `src/cffg/` or test-runner behavior touched). Verified `tools/check_docs.py` (0 errors across the combined `#324` + `#327` + `#326` + `#328` ticket set), `pytest tests/test_hygiene.py tests/test_readme.py` (7 passed), `tk dep cycle` (no cycles), and `git diff --check`.
