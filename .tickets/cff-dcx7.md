---
id: cff-dcx7
status: closed
deps: []
links: []
created: 2026-12-15T05:20:00Z
type: task
priority: 1
assignee: coopwilliams
tags: [docs, hygiene, viz, architecture, roadmap]
---
# Reorganize repository documentation, visuals, roadmap and AGENTS.md protocols

## Why / Capability

Over 12,400 lines of prose accumulated across five monolithic markdown files under
the old "six canonical documents" policy, burying installation and quickstart,
scattering cross-consumer capability contracts, mixing historical benchmark
receipts into `LIMITATIONS.md`, and leaving the North Star and Wave 0-3 roadmap
outside the repository. Reorganizing the docs into bounded, visual, table-driven
modules unlocks <60s newcomer onboarding, at-a-glance cross-surface honesty, and
maintainable agent documentation hygiene.

## Acceptance Criteria

1. Create a blank `docs/NORTH_STAR.md` for Cooper, plus `docs/ROADMAP.md`
   mapping Waves 0-3 and the Deferred Cordon to live `tk` tickets.
2. Replace monolithic prose in `README.md` (<=200 lines), `docs/CAPABILITIES.md`
   (<=250 lines), and `docs/LIMITATIONS.md` (<=250 lines) with scannable tables,
   cross-consumer matrices (`Engine`, `RollingAgent`, `Learnables`, `Goals`,
   `Colony`, `Studio`), Mermaid diagrams, and `cffg.viz` SVGs.
3. Organize user workflows into `docs/guides/01..07-*.md` (<=400 lines each),
   retaining runnable examples, facade inventories, and Studio instructions.
4. Split `docs/DERIVATIONS.md` into `docs/derivations/README.md` + `D01..D20`
   files and `docs/ARCHITECTURE.md` into `docs/architecture/README.md` + topic
   files with zero loss of mathematical or architectural contracts; move
   historical benchmark receipts to `notes/benchmarks/`.
5. Add `tools/render_doc_diagrams.py` (deterministic `docs/assets/*.svg` via
   `cffg.viz`) and `tools/check_docs.py` + updated `tests/test_hygiene.py` and
   `tests/test_readme.py` enforcing line budgets, link/anchor resolution,
   vocabulary/facade parity, and open-ticket status freshness.
6. Rewrite `AGENTS.md` document policy and style/budget guardrails to prevent
   future monolith regression.

## Design & Guardrails

- Change-path rows: documentation policy (`AGENTS.md`) and contributor index
  (`docs/architecture/README.md`); runtime behavior is unchanged.
- Duplicated execution surfaces: `host/JIT`, `flooding/scheduled`,
  `single/vmap`, and `current/legacy checkpoint` are `N/A` (documentation and
  isolated doc-hygiene tooling only).

## Handoff Notes

- **2026-12-15 (worktree `/Users/ravd/projects/cffg-docs-overhaul`, branch `docs/repo-overhaul`):**
  - Rendered 6 deterministic `cffg.viz` diagrams (`docs/assets/*.svg`) via `tools/render_doc_diagrams.py`.
  - Split `docs/DERIVATIONS.md` into `docs/derivations/{README,D01..D20}.md` and `docs/ARCHITECTURE.md` into `docs/architecture/{README,ir-and-compiler,arenas-and-hybrid,factor-kernels,rules-and-learning,runtime-and-agents,tooling-and-studio}.md`; archived historical benchmark studies in `notes/benchmarks/`.
  - Authored `docs/ROADMAP.md`, `docs/CAPABILITIES.md`, table-driven `docs/LIMITATIONS.md`, 7 user guides (`docs/guides/01..07-*.md`), concise `README.md`, and updated `AGENTS.md` + `tools/check_docs.py` + `tests/test_hygiene.py` + `tests/test_readme.py`.
  - Created `docs/NORTH_STAR.md` blank for Cooper to author directly.
  - **Isolated validation rationale & results:** No `src/cffg/` runtime, compiler, solver, or serialization code changed. Verified `tools/check_docs.py` (0 errors), `pytest tests/test_hygiene.py tests/test_readme.py` (6 passed in 0.28s), executable `README.md` quickstart run, `tk dep cycle`, and `git diff --check`.
  - **Next:** Cooper writes `docs/NORTH_STAR.md` (<=220 lines per `ROOT_BUDGETS`), re-run `uv run python tools/check_docs.py`, then close `cff-dcx7` and merge PR.
- **2026-12-15 (clarity & de-bloating rewrite pass):**
  - Rewrote all 7 `docs/architecture/*.md` files (3,130 -> 1,052 lines), all 24 `docs/derivations/*.md` files (5,315 -> 2,169 lines in clean LaTeX + tables, fixing a historical merge splice in `D13`), `notes/benchmarks/*.md`, and polished `README.md`, `CAPABILITIES.md`, `LIMITATIONS.md`, and `docs/guides/*` to remove defensive hedging while preserving 100% of equations, symbols, and test anchors. `docs/NORTH_STAR.md` left untouched for Cooper.
- **2026-12-18 (closing note):** Cooper authored `docs/NORTH_STAR.md` and merged PR `#306` (`84a8f90e`). Follow-up Wave 0/1 sweep and open-ticket cleanup tracked in `cff-dw1s` and `cff-tkdc`.
