---
id: cff-sy1m
status: closed
deps: []
links: []
created: 2026-12-21T22:25:00Z
type: chore
priority: 2
assignee: coopwilliams
tags: [docs, roadmap]
---
# Sync ROADMAP.md, CAPABILITIES.md, LIMITATIONS.md, and engine-refinements.md with extant open tickets

## Why / Capability

Several open tickets landed on `main` and `roadmap/koudahl-red-tickets` without
corresponding entries in `docs/ROADMAP.md`, `docs/CAPABILITIES.md`,
`docs/LIMITATIONS.md`, or `docs/todo-notes/engine-refinements.md`—including the
six CFFG/LAIF review P1 tickets (`cff-31nw`, `cff-2eif`, `cff-p233`, `cff-5xmr`,
`cff-va5z`, `cff-r864`), standalone VMP support diagnostics (`cpr-k1ou`), the
post-Wave-3 Symbiont and game qualification track (`cff-831g`, `cff-vwy9`,
`cff-wu6k`, `cff-qmx7`, `cff-16sy`, `cff-cupz`, `cff-464o`, `cff-7i74`,
`cff-y8xx`, `cff-ur3s`, `cff-yzap`, `cff-3fjn`, `cff-uerz`, `cff-4ya5`,
`cff-gftu`, `cff-ons0`), and backlog/research tickets (`cff-1xig`, `cmw34-mxyy`,
`cff-26gs`, `chgr-jy7r`, `chgr-vm5m`, `cff-21ta`). Synchronizing the canonical
overview tables restores one complete, scannable map ahead of Wave 2.

## Acceptance Criteria

1. Index all extant open tickets in `docs/ROADMAP.md` with accurate ready/blocked
   status while keeping `docs/ROADMAP.md` well within its 250-line budget.
2. Add active `🚧` ticket references in `docs/CAPABILITIES.md`,
   `docs/LIMITATIONS.md`, and `docs/todo-notes/engine-refinements.md` without
   preempting open ticket deliverables (`cff-31nw`, `cff-2eif`, `cff-p233`).
3. Pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Ticket- and documentation-only change; no runtime or serialization edits.
- Change-path row: `N/A` (documentation & roadmap synchronization).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-21T22:26:00Z**

Synchronized `docs/ROADMAP.md`, `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`,
and `docs/todo-notes/engine-refinements.md` across all 49 extant open tickets
and verified doc budgets, link targets, active `🚧` ticket badges, and dependency
cycle checks.
