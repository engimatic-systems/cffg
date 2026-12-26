---
id: cff-o3uo
status: closed
deps: []
links: [cff-ljbz]
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, architecture]
---
# Sync ir-and-compiler.md lazy facade prose with 44-symbol cffg.__all__ and CAPABILITIES.md

## Why / Capability

`docs/architecture/ir-and-compiler.md` (§1, lines 13–16) still enumerates an
early 9-symbol top-level `cffg` export list (`CorridorEnv`, `Engine`,
`RollingAgent`, `RunStatus`, `build_gridworld`, `compile_template`,
`load_bundle`, `save_bundle`, `set_params`), whereas `src/cffg/__init__.py` now
lazily resolves `_EXPORTS` (currently 44 symbols) and `_SUBPACKAGES`. Summarizing
the lazy-loading mechanism and pointing to CI-checked `docs/CAPABILITIES.md` §5
eliminates stale prose and prevents future list drift across `cff-r864` and
`cff-ljbz`.

## Acceptance Criteria

1. Update `docs/architecture/ir-and-compiler.md` (§1) so it accurately describes
   lazy `__getattr__` resolution of `_EXPORTS` and `_SUBPACKAGES` in
   `src/cffg/__init__.py` and links to `docs/CAPABILITIES.md` §5 as the single
   CI-enforced export inventory instead of hardcoding an outdated 9-symbol list.
2. Keep `docs/architecture/ir-and-compiler.md` within its `<= 750`-line budget
   and section-hierarchy rules.
3. Pass `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`,
   and `git diff --check`.

## Design & Guardrails

- Documentation-only cleanup; no changes to `src/cffg/__init__.py` exports.
- Change-path row: `N/A` (architecture doc accuracy).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Absorbed into cwp-wath (layered subpackage organization and slimmed modeler facade).
