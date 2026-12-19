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
causing Wave 0/1 implementations (`#307–#324`) to append niche edge-case notes to
`README.md`'s 60-Second Quickstart, place unindexed sections at the top of
`docs/architecture/factor-kernels.md`, and leave `D15a` without the standard derivation
summary header or shipped-index placement.

## Acceptance Criteria

1. Add an explicit rule under `AGENTS.md` *Document policy & style budgets* forbidding
   per-ticket changelog additions in `README.md` (especially Quickstart), and switch
   `tools/check_docs.py` from a static 16-file `EXAMPLES` set to dynamic `examples/*.py`
   discovery (19 examples).
2. Restore `README.md` Quickstart to clean onboarding, update factor/example counts
   (`29` factors, `19` examples), and relocate evicted Wave 0/1 operational details into
   `docs/guides/01..05-*.md`.
3. Reorganize `docs/architecture/factor-kernels.md` and `arenas-and-hybrid.md` (moving
   linear-mixture backward subspace rules to `arenas-and-hybrid.md` §2, interval EP sites
   into `factor-kernels.md` §2, and discrete assignment scoring cleanly inside §3), clear
   stale D03 lower-bound claims, and tighten Wave 1 prose across `docs/architecture/*.md`,
   `docs/CAPABILITIES.md`, and `docs/LIMITATIONS.md`.
4. Bring `docs/derivations/D15a-gaussian-interval-ep.md` (and `docs/derivations/README.md`,
   `D03`, `D20`) to uniform derivation-header and prose standards while preserving all
   equations, tolerances, and numerical tables, and strip legacy doc bullets from `#324`'s
   modified open tickets (`cff-m3xj`, `cff-nnzx`).

## Design & Guardrails

- Change-path row: documentation & isolated hygiene tooling (`docs/architecture/README.md`);
  no `src/cffg/` runtime, compiler, solver, or serialization behavior changes.
- Duplicated execution surfaces: `N/A` (documentation, ticket metadata, and `check_docs.py`
  example discovery only).

## Handoff

- **2026-12-18 (`docs/wave1-doc-sweep`, stacked on `#324` `roadmap/mixture-ledger-and-dispatch`):**
  - Added Scannability Rule 5 in `AGENTS.md` forbidding per-ticket changelog additions in `README.md` (especially Quickstart), and replaced the static 16-file `EXAMPLES` list in `tools/check_docs.py` with dynamic `discover_examples(repo)` (covering all 19 `examples/*.py` scripts).
  - Cleaned `README.md` Quickstart and overview table (`29` built-in factors, `19` runnable examples), relocating Wave 0/1 operational guidance into `docs/guides/01..05-*.md` and indexing all 19 scripts plus `cffg.core` `(43)` in `docs/CAPABILITIES.md`.
  - Relocated linear-mixture backward subspace rules out of the top of `docs/architecture/factor-kernels.md` into `arenas-and-hybrid.md` §2, moved interval EP sites (`D15a`) into `factor-kernels.md` §2, placed `Engine.score_assignment` cleanly inside `factor-kernels.md` §3, cleared stale D03 lower-bound claims across indexes/guides, and polished Wave 1 prose across `docs/architecture/*.md` and `docs/LIMITATIONS.md`.
  - Added the standard derivation index link and 4-row summary table to `docs/derivations/D15a-gaussian-interval-ep.md`, promoted `D15a` to *Shipped Engine Rules & Planners* in `docs/derivations/README.md`, polished `D03`/`D20` Wave 1 paragraphs without altering equations or benchmarks, and removed boilerplate doc bullets from `#324`'s open tickets (`cff-m3xj`, `cff-nnzx`).
  - **Isolated validation rationale & results:** No `src/cffg/` runtime, compiler, solver, or serialization code changed (`tools/check_docs.py` changes only documentation example discovery). Verified `tools/check_docs.py` (0 errors), `pytest tests/test_hygiene.py tests/test_readme.py` (6 passed in 0.29s), `tk dep cycle` (no cycles), and `git diff --check`.
