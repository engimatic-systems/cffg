---
id: cff-tkdc
status: closed
deps: [cff-dcx7]
links: [cff-dw1s]
created: 2026-12-18T17:05:00Z
type: chore
priority: 1
assignee: coopwilliams
tags: [tickets, docs, hygiene]
---
# Remove legacy boilerplate doc-update bullets and dead doc paths across open tickets

## Why / Capability

Open tickets written prior to the `#306` documentation overhaul (`cff-dcx7`) still
instruct implementing agents to *"Update `README.md`, `docs/ARCHITECTURE.md` and
`docs/LIMITATIONS.md`"* or cite deleted monolithic paths (`docs/ARCHITECTURE.md`,
`docs/DERIVATIONS.md`) and retired `LIMITATIONS.md` `S1–S7` section codes. Removing
boilerplate doc-writing bullets lets `AGENTS.md`, `tools/check_docs.py`, and live context
govern documentation updates without pressuring implementers to tack per-ticket notes onto
`README.md`.

## Acceptance Criteria

1. Remove generic boilerplate doc-update bullets and file-dump parentheticals across open
   tickets while preserving substantive mathematical derivation deliverables and `.todo-notes`
   deletion requirements.
2. Update remaining references to deleted `docs/ARCHITECTURE.md` and `docs/DERIVATIONS.md`
   (e.g., Change-Path Index rows $\to$ `docs/architecture/README.md` and derivation targets
   $\to$ `docs/derivations/...`), strip retired `S1–S7` section codes, and close `cff-dcx7`
   (`#306`).

## Design & Guardrails

- Change-path row: ticket hygiene only (no `src/cffg/` or production documentation changes).
- Duplicated execution surfaces: `N/A`.

## Handoff

- **2026-12-18 (`docs/open-ticket-cleanup`, stacked on `#326` `roadmap/mathematical-derivations`):**
  - Removed generic boilerplate doc-update bullets (*"Update `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`"* and file-dump parentheticals) across 37 open tickets while preserving mathematical derivation deliverables (`docs/derivations/...`) and `.todo-notes` deletion checks.
  - Updated all Change-Path Index citations from deleted `docs/ARCHITECTURE.md` to `docs/architecture/README.md`, updated `docs/DERIVATIONS.md` derivation targets to `docs/derivations/`, stripped retired `S1–S7` section codes, and closed `cff-dcx7` (`#306`).
  - Left `cff-m3xj` and `cff-nnzx` to PR `#327` (stacked on `#324`) and left the 14 already-merged/closing Wave 0/1 tickets untouched so PR `#327` and this PR merge with zero conflicts.
  - **Isolated validation rationale & results:** Ticket metadata/body edits only (zero `src/cffg/` or canonical `docs/` edits). Verified `tools/check_docs.py` (0 errors), `pytest tests/test_hygiene.py tests/test_readme.py` (6 passed), `tk dep cycle` (no cycles), and `git diff --check`.
