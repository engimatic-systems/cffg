---
id: cff-ycpt
status: closed
deps: []
links: [cff-ljbz]
created: 2026-12-21T22:34:00Z
type: chore
priority: 3
assignee: coopwilliams
tags: [docs, readme, hygiene]
---
# Qualify submodule entry points vs factor-type IDs in README domain table

## Why / Capability

`README.md` ("What Can You Build?", lines 51–63) mixes top-level `cffg` exports
(`RollingAgent`, `MeanTrainer`, `FactorKernel`, `neural_mean`, `save_bundle`),
unqualified submodule symbols (`PlateSpec`, `fan_out`, `lint` in `cffg.core`;
`build_rollout`, `build_tmaze`, `lgssm`, `rslds`, `fit_rslds` in `cffg.models`;
`Learnables` in `cffg.learn`; `Hierarchy` in `cffg.hierarchy`;
`BoundedChainRegion` in `cffg.bounded_chain`; `search_round` in
`cffg.structure_search`; `Colony` in `cffg.colony`; `estimate` in
`cffg.estimate`), and string factor-type IDs (`gaussian_affine`, `alldifferent`,
etc.), causing `ImportError` when newcomers copy unqualified symbols assuming
top-level `from cffg import ...`.

## Acceptance Criteria

1. Qualify every Python callable/class/module in `README.md` ("What Can You
   Build?") that is not in `cffg.__all__` with its importable module prefix
   (e.g. `cffg.learn.Learnables`, `cffg.colony.Colony`, `cffg.models.rslds`),
   and visually distinguish string factor-type IDs (`"gaussian_affine"`,
   `"alldifferent"`, etc.) and keyword syntax (`semiring="max"`) from Python
   imports.
2. Extend `tools/check_docs.py` (with unit tests in `tests/test_hygiene.py`) to
   parse the `README.md` Entry Points column and verify that each code token
   either resolves on its qualified module (`cffg` when unqualified) or matches
   `cffg.core.FACTOR_TYPES` when formatted as a quoted factor-type string.
3. Keep `README.md` within its `<= 200`-line budget and pass
   `uv run python tools/check_docs.py`,
   `uv run pytest tests/test_hygiene.py tests/test_readme.py`, and
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Coordinate with `cff-r864` / `cff-ljbz` if facade exports change concurrently;
  never add `README.md` changelog prose (`AGENTS.md` Scannability Rule 5).
- Change-path row: `N/A` (documentation & `tools/check_docs.py` hygiene).
- Duplicated execution surfaces: `N/A`.

## Notes

**2026-12-26T07:57:32Z**

Absorbed into cwp-wath (layered subpackage organization and slimmed modeler facade).
