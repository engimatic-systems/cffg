---
id: cff-vwy9
status: open
deps: [cff-1710, ctmr-wqr8, cff-94mg]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, arc-agi-3, plates, csp, stencils]
---
# Compile relative-offset spatial plate stencils and implicit-DP discrete algebraic factors

## Why / Capability

Targets FGBench `fgb-pq43` and `fgb-bkh0`. Grid video games (64x64 ARC-AGI-3
cellular, push, ray and symmetry rules) couple `cell[i, j]` to `cell[i+di,
j+dj]` and use discrete counters/multiplexers; today compact `Plate`s require
`expand_plates` for relative neighbor bonds (`S7`) and discrete arithmetic
requires exponential `K^n` tables (`H4`).

## Acceptance Criteria

1. Extend compact `Plate` lowering (`cff-6s31`, `cff-1710`) with declarative
   relative stencil neighbor addressing (`ShiftOffset(axis, delta,
   boundary='clamp'|'wrap'|'pad_const')`) compiling directly into arena index
   tables without Python copy materialization.
2. Register three exact implicit-DP discrete factor families (`FactorKernel`
   sum-product + `semiring='max'` + exact Bethe node energy + `ctmr-yxun`
   conditional traceback): `mux_select` (`out = x_{sel}`, `O(n K)`),
   `linear_mod_k` (`sum_i a_i x_i == c (mod K)` via `O(n K^2)` cyclic
   convolution/DP), and `dihedral_symmetry` (2D reflection/rotation indicator
   over plated tiles).
3. Verify exact marginal, BFE = -log Z, and tree MAP parity against dense
   `table` enumeration on small graphs, then compile and step a 64x64 2-level
   stencil grid (4,096 cells) in <50 ms warm sweep time without `expand_plates`.
4. Hostile inputs: test out-of-bounds stencil borders, contradictory modulo/mux
   `NEG` clamps (`INFEASIBLE` with factor attribution per `ctmr-tlet`), vacuous
   messages, and float32/float64 stability.

## Design & Guardrails

- Target FGBench tickets: `fgb-pq43`, `fgb-bkh0`.
- Change-path rows: **New IR field** (`core/plates.py`, compiler slot indexing)
  and **New factor or rule family** (`discrete_kernels.py`, `csp.py`,
  `ledger.py`, `plate_storage.py`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`
  (including colored stencil sweeps) / `two_pass`, `single-instance/vmap`
  (`Colony`), and `current/legacy checkpoint` `.cffgz` serialization.
