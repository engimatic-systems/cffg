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
# Consolidated P3 documentation and hygiene gate sweep

## Why / Capability

Consolidates five small P3 documentation and hygiene chores (`cff-2hf1`,
`cff-bq1r`, `cff-13a3`, `cff-4n9s`, `cff-wnp0`) into one clean pass so
stale citations, guide receivers, dependency tables, and `test_hygiene.py`
exemptions are resolved together without five micro-PRs.

## Acceptance Criteria

1. **Todo-notes & `Ticket: none` gate (`cff-2hf1`):** File dedicated `P3`
   tickets for the three untracked items in `docs/todo-notes/engine-refinements.md`
   (limit-cycle auto-damping, resident `Colony` state caching, `DELTA`
   constrained-BFE/GFE derivation), delete `engine-refinements.md`, and close
   the `Ticket: none` exemption in `tests/test_hygiene.py:87` (mirroring it in
   `tools/check_docs.py` with positive/negative tests).
2. **`DELETED_DOC_RE` sweep (`cff-bq1r`):** Fix stale doc paths in
   `docs/READING.md:6` (`D05`), `docs/todo-notes/glucose-cffg-agent.md:45`,
   and the twelve `src/cffg/` module docstrings; extend `DELETED_DOC_RE` in
   `tools/check_docs.py` across `docs/`, `docs/todo-notes/`, and `src/cffg/`.
3. **Guide 04 receivers (`cff-13a3`):** Qualify `MeanTrainer` / `NeuralTrainer`
   online methods in `docs/guides/04-learning-and-bundles.md` and state that
   `step_online` returns `TrainingStep` whose `.state` is carried (including
   all-masked ticks).
4. **Dependency extras & citations (`cff-4n9s`, `cff-wnp0`):** Add `studio`
   and `dev` (`pytest-xdist`, `pyyaml`) extras to `tooling-and-studio.md`
   (keeping `## Dependency and Interchange Policy` free of `###` children),
   cite `Part II §7.1 Figs. 8–9` in `tooling-and-studio.md` and `LIMITATIONS.md`,
   and label `D05` Proposition 6 as an *Analytical Extension (Unshipped)*.
5. Pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `uv run python tools/dashboard.py --run-suite` (for `src/` docstring edits).

## Design & Guardrails

- Documentation, comment, and hygiene-checker sweep only; zero runtime
  behavior or numerical changes.
- Change-path row and duplicated execution surfaces: `N/A`.
