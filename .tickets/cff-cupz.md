---
id: cff-cupz
status: open
deps: [ctmr-wqr8, cff-94mg]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, nethack, csp, alldifferent, scale]
---
# Scale alldifferent and bipartite matching past n, K <= 10 via Bethe permanent and max-product BP

## Why / Capability

Targets FGBench `fgb-siyn` (BOSS 2: NetHack 26-potion / 20-scroll / 18-wand /
14-ring randomized item-ID bijections) and >10 CSP puzzles. `src/cffg/csp.py`
currently hard-caps `alldifferent` at `n, K <= 10` at compile time (`S1f`) due
to `O(n 2^K)` exact bitmask-permanent DP.

## Acceptance Criteria

1. Derive (in `docs/DERIVATIONS.md`) and register scalable `bipartite_matching`
   / `alldifferent(approx='bethe_permanent')` execution for `10 < n <= K <= 64`:
   use polynomial-time doubly-stochastic / Bethe permanent message passing
   (Huang & Jebara 2009) in sum-product mode and `O(n K)` max-product / auction
   bipartite updates (Bayati, Shah & Sharma 2008) in `semiring='max'`, while
   preserving exact bitmask DP by default for `n, K <= 10`.
2. Label the sum-mode Bethe-permanent node energy explicitly in
   `engine.objective_contract` (`Bounded` approximation, never claiming exact
   `-log Z` past `K=10`), and preserve exact `+inf` assignment rejection on
   duplicate labels in `ctmr-tlet` / `Engine.objective`.
3. Qualify accuracy, calibration and runtime on `K=8` (against exact bitmask DP)
   and `K=26` NetHack potion-ID fixtures combining shop-price intervals, altar
   BUC readings, and quaff/throw observations under both sum-product and
   `decimate` (`cff-94mg`).
4. Hostile inputs: verify Hall's marriage infeasibility detection (e.g. 3
   potions restricted to the same 2 true IDs -> `INFEASIBLE` with factor
   attribution), sparse exact-zero (`NEG`) rows/columns, vacuous uniform priors,
   float32/float64 dtype-scaled Sinkhorn/damping guards, and `K=64` scaling.

## Design & Guardrails

- Target FGBench tickets: `fgb-siyn` (and 16x16 extensions of `fgb-he5c`).
- Change-path rows: **New factor or rule family** and **Runtime numerical or
  status invariant** (`csp.py`, `discrete_kernels.py`, `ledger.py`,
  `objective_contract`, `DERIVATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (`Colony`), and `current/legacy checkpoint` bundle
  reload.
