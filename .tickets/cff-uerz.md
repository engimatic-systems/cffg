---
id: cff-uerz
status: open
deps: [cff-6lri, cgir-a7rb, cff-3fjn]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ons0
tags: [gamer-roadmap, yomi-hustle, simulator, colony]
---
# Bind simulator-populated dynamic bimatrix payoff tensors into zero-recompilation turn solves

## Why / Capability

Targets FGBench `fgb-za4q`. YOMI Hustle legally exposes its exact deterministic
forward physics engine (the Ghost Prediction System) during turn selection,
whereas smooth positive-noise `gaussian_nonlinear` surrogates (`S1`, `H8`) blur
discontinuous 1-pixel hitbox clashes and parries; binding simulator-evaluated
candidate grids as dynamic runtime `state.params` blobs honors `H8` with zero
XLA recompilation.

## Acceptance Criteria

1. Provide a fixed-capacity `bimatrix_outcome` factor and
   `SimulatorPayoffBinder` helper: given pruned ego and opponent candidate sets
   (up to `A_max x B_max`, e.g. `32 x 32` discrete move + `cgir-a7rb` continuous
   DI interval-bin pairs) with active-action masks, write exact
   simulator-evaluated utility and next-regime transition tables via
   `set_params` into a pre-compiled `Engine` / `Colony` state.
2. Ensure padded inactive candidate slots (`mask == False`) carry exact `NEG`
   support so active equilibrium (`cff-3fjn`) and posterior readouts match a
   freshly compiled exact-size `(A_live x B_live)` graph bit-for-bit across
   varying turn legal-move counts with **zero post-warmup XLA retraces**.
3. Qualify on a discontinuous 2D hitbox/clash/DI micro-physics simulator where a
   1-degree DI shift flips hitstun into combo-escape: prove the
   sandbox-populated bimatrix factor recovers the exact escape angle while a
   Taylor `gaussian_nonlinear` surrogate misses the discontinuity.
4. Hostile inputs: test turns with only 1 legal action (hitstun lock / `Wait`),
   all-clash zero-sum ties, non-finite simulator error traps (loud rejection
   before mutating `EngineState`), and float32/float64 precision.

## Design & Guardrails

- Target FGBench tickets: `fgb-za4q`.
- Change-path rows: **New factor or rule family** and **Runtime numerical or
  status invariant** (`discrete_kernels.py`, `set_params` packing,
  `game_equilibria.py`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (`Colony`), and `.cffgz` bundle reload of the
  fixed-capacity template.
