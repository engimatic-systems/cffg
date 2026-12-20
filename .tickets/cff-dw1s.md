---
id: cff-dw1s
status: closed
deps: [cff-dcx7]
links: []
created: 2026-12-18T16:50:00Z
type: chore
priority: 1
assignee: coopwilliams
tags: [docs, hygiene]
---
# Sweep post-overhaul Wave 0/1 documentation additions and enforce README Quickstart policy

## Why / Capability

Tickets authored before the `#306` documentation overhaul (`cff-dcx7`) carried legacy
acceptance bullets (*"Update `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`"*),
causing Wave 0/1 implementations (`#307–#341`) to append niche edge-case notes to
`README.md`'s 60-Second Quickstart, place unindexed sections at the top of
`docs/architecture/factor-kernels.md` or bottom of `tooling-and-studio.md`, and leave
`D15a` and `D21` without the standard derivation summary header.

## Acceptance Criteria

1. Add Scannability Rule 5 under `AGENTS.md` *Document policy & style budgets* forbidding
   per-ticket changelog additions in `README.md` (especially Quickstart), and switch
   `tools/check_docs.py` from a static 16-file `EXAMPLES` set to dynamic `examples/*.py`
   discovery (19 examples).
2. Restore `README.md` Quickstart to clean onboarding, mark Waves 0 and 1 complete in
   *Roadmap at a Glance*, update factor/example/derivation counts (`29` factors, `19`
   examples, `D1–D21`), and relocate evicted Wave 0/1 operational details into
   `docs/guides/01..05-*.md`.
3. Reorganize `docs/architecture/factor-kernels.md`, `arenas-and-hybrid.md`,
   `rules-and-learning.md`, `runtime-and-agents.md`, and `tooling-and-studio.md` (moving
   linear-mixture backward subspace rules + `Engine.plan` dispatch to `arenas-and-hybrid.md`
   §2, interval EP sites into `factor-kernels.md` §2, discrete assignment scoring cleanly
   inside §3, `GaussianDecision` checkpoint v7 into `rules-and-learning.md` §4, and
   `Studio hybrid planning` under `Studio Model Workstation`), and align facade export counts
   and scannability caps in `docs/CAPABILITIES.md` and `docs/LIMITATIONS.md`.
4. Bring `docs/derivations/D15a-gaussian-interval-ep.md` and `D21-tree-map.md` (plus
   `docs/derivations/README.md`, `D03`, `D20`) to uniform derivation-header and prose
   standards while preserving all equations, tolerances, and numerical tables, and strip the
   remaining legacy doc bullet from `cff-m3xj`.

## Design & Guardrails

- Change-path row: documentation & isolated hygiene tooling (`docs/architecture/README.md`);
  no `src/cffg/` runtime, compiler, solver, or serialization behavior changes.
- Duplicated execution surfaces: `N/A` (documentation, ticket metadata, and `check_docs.py`
  example discovery only).

## Handoff

- **2026-12-20 (`docs/wave0-wave1-doc-sweep`, stacked on `#341` `wave0/10-interval-qualification`):**
  - Re-applied `#327` onto the completed Wave 0 `#341` chain tip while preserving all `#311–#341` technical additions (pivoted-QR/`dropped_linear_term` mixture subspace guards, coupled `Engine.interval_command` certification, D19 `DiscreteBinding.assignment` linear-space scoring, `Engine.plan` / `PlanResult` / checkpoint v7, `D21` forest MAP traceback & `map_certificate`, H15 `interval-ep.md` benchmark, and `Dashboard compilation cache`) and resolving the `#337–#341` doc review items.
  - **Isolated validation rationale & results:** No `src/cffg/` runtime, compiler, solver, or serialization code changed (`tools/check_docs.py` changes only documentation example discovery). Verified `tools/check_docs.py` (0 errors), `pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`, and `git diff --check`.
