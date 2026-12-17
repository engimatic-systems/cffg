---
id: cff-cupz
status: open
deps: [ctmr-wqr8, cff-94mg, cdr-x1ei]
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

1. Derive (in `docs/derivations/`) and register scalable `bipartite_matching`
   / `alldifferent(approx='bethe_permanent')` execution for dense or wide-support
   `10 < n <= K <= 64`: route bounded-width sparse supports (`w <= w_max`) to
   `cdr-x1ei`'s exact frontier-occupancy minor DP (reusing `cdr-x1ei`'s
   polynomial Hopcroft–Karp `runtime_checks.py` feasibility check), use
   doubly-stochastic / Bethe permanent message passing (Huang & Jebara 2009) in
   sum-product mode and `O(n K)` max-product / auction updates (Bayati, Shah &
   Sharma 2008) in `semiring='max'` above `w_max`, preserve exact bitmask DP for
   `n, K <= 10`, and never compute outgoing cavity messages by dividing posterior
   marginals by incoming weight $A_{ij}$ (since $A_{ij} = \text{NEG}$ can still
   have strictly positive cofactor minor support).
2. Distinguish the auxiliary bipartite-graph matching Bethe permanent from exact
   CFFG factor minors in `docs/derivations/`, label sum-mode `bethe_permanent`
   in `ObjectiveLedger.contract` / `metadata` (`approximate=True`,
   `evidence_bound=None`, never claiming exact `-log Z` or a one-sided global BFE
   bound when both pseudomarginals and $-\log Z_a$ are approximated), expose the
   universal $(n/2)\log 2$ and reported Dong & Jain (`arXiv:2609.02017`)
   girth-sensitive $(2n/g)\log 2$ log-permanent gap brackets as diagnostic
   metadata when feasible, and preserve exact `+inf` duplicate-label rejection in
   `ctmr-tlet` / `Engine.objective`.
3. Qualify accuracy, calibration and runtime on `K=8` (against exact bitmask DP),
   sparse zero-entry minor cases (against `cdr-x1ei`), and `K=26` NetHack
   potion-ID fixtures combining shop-price intervals, altar BUC readings, and
   quaff/throw observations under both sum-product and `decimate` (`cff-94mg`).
4. Hostile inputs: verify Hall's marriage infeasibility detection (e.g. 3
   potions restricted to the same 2 true IDs -> `INFEASIBLE` with factor
   attribution), zero-incoming (`NEG`) entries whose deleted minor remains
   feasible, vacuous uniform priors, float32/float64 dtype-scaled
   Sinkhorn/damping guards, and `K=64` scaling.

## Design & Guardrails

- Target FGBench tickets: `fgb-siyn` (and 16x16 extensions of `fgb-he5c`).
- Change-path rows: **New factor or rule family** and **Runtime numerical or
  status invariant** (`csp.py`, `specialized/constraints.py`,
  `runtime_checks.py`, `discrete_kernels.py`, `ledger.py`,
  `docs/derivations/`, `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (`Colony`), and `current/legacy checkpoint` bundle
  reload.
