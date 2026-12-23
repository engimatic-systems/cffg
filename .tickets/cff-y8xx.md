---
id: cff-y8xx
status: open
deps: [cff-6lri, cff-m3xj, cff-wgf9]
links: [cff-ozgl]
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, symbiont, colony, counterfactual, scoring]
---
# Expose batched counterfactual what_if clamping and hypothesis arbitration across Colony

## Why / Capability

Targets FGBench `fgb-z107`, `fgb-pq43`, `fgb-70ii`, `fgb-bkh0` and `fgb-za4q`.
Forking a live belief state, clamping hypothetical action/event branches without
leaking stale `g_mask` bits, and scoring competing hypotheses via
causal prequential evidence (`cff-m3xj`) currently requires fragile
per-experiment host glue.

## Acceptance Criteria

1. Expose `engine.what_if(state, branches, n_iters, ...)` dispatching N forked,
   partial-DATA/action-clamped branches through vectorized `Colony` (`cff-6lri`)
   without mutating the source `EngineState`, `Learnables` counts or PRNG
   cursor, returning per-branch `RunStatus`, requested marginals, predictive
   log-likelihoods and FE deltas.
2. Expose `arbitrate_hypotheses(candidates, observations, prior_log_odds=...)`
   wrapping `cff-m3xj` causal sequential prequential scoring and `cff-wgf9`
   calibrated action/observation predictive likelihoods—enforcing North Star
   Decision 2 (rejecting raw cross-topology BFE comparison when conditioned
   domains or normalizers differ).
3. Hostile inputs: exercise branches with contradictory `NEG` clamps (isolating
   `INFEASIBLE` branches while valid sibling branches converge in the same
   `vmap` batch), mask flips from observed to missing, float32/float64
   precision, and 128-branch counterfactual bursts with zero post-warmup XLA
   retraces.

4. Check observed → missing → changed masks from cold starts. cff-ozgl
   is optional acceleration. If used, require cold parity on supported
   reference cases and keep rejected hints isolated. Aelfrice supplies
   hypotheses and decides when to request arbitration.

## Design & Guardrails

- Target FGBench tickets: `fgb-z107`, `fgb-pq43`, `fgb-70ii`, `fgb-bkh0`,
  `fgb-za4q`.
- Change-path row: **Runtime numerical or status invariant** (`colony.py`,
  `structure_scoring.py`, `lifecycle.py`, public facade exports).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` /
  `two_pass` / `mixed`, and `single-instance/vmap` (`what_if` batch vs.
  sequential `Engine` clones); `current/legacy checkpoint` is `N/A` for
  transient counterfactual forks.
