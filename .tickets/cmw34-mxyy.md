---
id: cmw34-mxyy
status: open
deps: []
links: [cmw34-tpsa]
created: 2026-11-29T05:18:56Z
type: feature
priority: 3
assignee: coopwilliams
tags: [studio, interval]
---
# Support interval observations and resource profiling in Studio

## Why / Capability

The native interval engine solves piecewise-constant interval forests, binds cell/interval observations, and reports interval marginals and signed free-energy terms. Studio already supports importing, previewing, editing, exporting, and sizing interval models, but its interactive worker currently returns HTTP 422 because it assumes a single flat message array rather than the interval engine's message tuple. Supporting interactive runs, observation binding, and resource profiling in Studio makes interval forests first-class in the browser workstation.

## Acceptance Criteria

1. Studio's HTTP API and isolated worker accept and document interval observation bindings—including valid interval/cell evidence, explicitly missing (`None`) observations, and contradictory/empty-support regions—preserving the last saved model revision and returning actionable validation errors on malformed inputs.
2. Interactive run and trace requests on saved multi-variable, multi-factor interval forests match native interval `Engine` marginals, signed free energy, and `RunStatus` (including `INFEASIBLE` on empty support) in both `float32` and `float64`.
3. Studio's resource inspector reports true persistent state bytes and available compiled executable metrics across all tuple buffers of an interval state, labeling backend-unavailable fields explicitly rather than treating the message tuple as one array or silently omitting buffers.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Dispatch through the interval engine's public state/readout/resource contracts across general acyclic interval forests (arbitrary coordinate counts and cell partitions)—do not hardcode to a single 1D wave fixture.
- Architecture change-path rows: **Studio model editing & experiments** and **Runtime numerical or status invariant** (`src/cffg/studio/worker.py`, `src/cffg/studio/server.py`, `src/cffg/vm/estimate.py` / `src/cffg/vm/resource_analysis.py`, `tests/test_studio.py`, `tests/test_interval_forest.py`).
- Duplicated execution surfaces: `host/JIT` parity between direct Python `IntervalEngine` calls and Studio's isolated worker subprocess; `flooding/scheduled`, `single-instance/vmap`, and `current/legacy checkpoint` are `N/A` (bundle import/export is already qualified).

## Notes

**2026-11-29T05:21:55Z**

Import, preview, edit, native export, and interval state byte counts landed with HTTP 422 fallback on worker run requests; this ticket owns interactive worker execution, interval observation binding, and executable resource profiling.
