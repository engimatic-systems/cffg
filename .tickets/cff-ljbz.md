---
id: cff-ljbz
status: closed
deps: []
links: [cff-ycpt, cff-o3uo]
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, facade, hygiene]
---
# Add cffg.goals to CAPABILITIES.md facade inventory and include viz in cffg._SUBPACKAGES

## Why / Capability

`docs/CAPABILITIES.md` §5 and `tools/check_docs.py:249` (`expected_facades`)
enforce exact export inventories for `cffg`, `cffg.core`, `cffg.models`, and
`cffg.viz`, yet omit `cffg.goals` (`9` exports in `src/cffg/goals/__init__.py`,
used across `README.md` and Guides 02–03 via `from cffg import goals as g`).
Conversely, `src/cffg/__init__.py:6` sets `_SUBPACKAGES = {"core", "goals",
"models"}`, so `from cffg import viz` raises `AttributeError` despite `cffg.viz`
being documented as one of the primary subpackage facades.

## Acceptance Criteria

1. Add a `<details><summary><code>cffg.goals</code> — ... (9)</summary>` block
   with `<!-- facade-goals:start -->` / `<!-- facade-goals:end -->` markers to
   `docs/CAPABILITIES.md` §5, and add `"facade-goals": ("cffg.goals",
   cffg.goals.__all__)` to `expected_facades` in `tools/check_docs.py`.
2. Add `"viz"` to `_SUBPACKAGES` in `src/cffg/__init__.py:6` so
   `from cffg import viz` and `cffg.viz` lazy resolution match `core`, `goals`,
   and `models` while keeping `import cffg`, `import cffg.goals`, and
   `import cffg.viz` JAX-free (`"jax" not in sys.modules`).
3. Add lazy-subpackage and JAX-isolation tests in `tests/test_core_imports.py`
   plus facade-count mismatch tests in `tests/test_hygiene.py`, and pass
   `uv run python tools/check_docs.py` and
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Keep `cffg`, `cffg.core`, `cffg.goals`, and `cffg.viz` top-level imports free
  of JAX/Equinox initialization.
- Change-path row: `N/A` (public package facade & doc-checker parity in
  `src/cffg/__init__.py`, `docs/CAPABILITIES.md`, `tools/check_docs.py`).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Absorbed into cwp-wath (layered subpackage organization and slimmed modeler facade).
