---
id: cff-637f
status: closed
deps: []
links: []
created: 2026-12-12T03:52:52Z
type: chore
priority: 1
assignee: coopwilliams
tags: [tooling, docs]
---
# Remove intelligible-ticket tooling and adopt concise human-reviewable ticket standard

## Why / Capability

The `intelligible-ticket` workflow and its wiggle-word lexical audit machinery (`tools/wiggle_words/`, `tools/ticket_rewrite_scheduler.py`) inflated tickets into 200-to-260-line legal checklists with 40–65 micro-clauses, 50-entry textbook glossaries, and word-sense disambiguation scans. That bloat prevented fast human review and incentivized coding agents to satisfy edge-case matrices by shrinking supported inputs to toy stumps.

Retiring the `intelligible-ticket` mandate and tooling in favor of a concise (~30–60 line), end-to-end human-reviewable ticket standard in `AGENTS.md` keeps specifications readable in under a minute and focuses acceptance criteria on real graph workflows.

## Acceptance Criteria

1. Zero references to `intelligible-ticket`, `ticket_rewrite_scheduler`, or `wiggle_words` remain in `AGENTS.md`, `tools/`, `tests/`, `.gitignore`, or canonical documentation.
2. `AGENTS.md` defines the concise (~30–60 line) human-reviewable ticket standard (real workflow unlocked, the end-to-end behavioral/invariant gates, explicit generality/anti-shortcut boundaries, and `docs/ARCHITECTURE.md` change-path check).
3. Closed tickets in `.tickets/` are scrubbed of boilerplate `## Definitions` glossaries and wiggle-word lexical disambiguation dumps while preserving YAML metadata, design context, dependency trees, and engineering/validation notes.
4. `tools/dashboard.py` `EPIC_FILES` and suite-selection checks remain consistent after removing `tests/test_ticket_rewrite_scheduler.py`.

## Design & Guardrails

- Architecture change-path row: isolated developer-tooling and contributor-rule cleanup (`AGENTS.md`, `tools/dashboard.py`, `.gitignore`, and removal of `tools/ticket_rewrite_scheduler.py`, `tests/test_ticket_rewrite_scheduler.py`, and `tools/wiggle_words/`).
- Duplicated execution surfaces (`host/JIT`, `flooding/scheduled`, `single-instance/vmap`, `current/legacy checkpoint`): all `N/A` (`src/cffg/` runtime, compiler, model, and serialization code are untouched).

## Notes

**2026-12-12T03:53:30Z**

Isolated-tooling validation rationale and results: changes touch only `AGENTS.md`, `.gitignore`, `tools/dashboard.py` (`EPIC_FILES` entry removal for the deleted scheduler test), and deletion of offline ticket-rewrite tooling (`tools/ticket_rewrite_scheduler.py`, `tests/test_ticket_rewrite_scheduler.py`, `tools/wiggle_words/`). Zero engine, compiler, numerical, serialization, or active test-execution semantics changed.
- `uv run --frozen --no-sync pytest -q tests/test_hygiene.py tests/test_dashboard.py tests/test_suite_selection.py` -> `46 passed in 1.90s`
- `tk dep cycle` -> `No dependency cycles found`
- `git diff --check` -> clean
