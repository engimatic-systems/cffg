---
id: cff-7i74
status: open
deps: [cff-03s5, cap-t93p]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, nethack, hierarchy, options]
---
# Gate two-level Hierarchy slow rollovers on event-triggered option termination variables

## Why / Capability

Targets FGBench `fgb-siyn`, `fgb-lukq` and `fgb-4jg7`. `Hierarchy`
(`cff-03s5`, D16) starts with a fixed period. cap-t93p adds action-dependent
holds. Both need a single rule for early termination, since game options ('walk to upstairs', 'fight ogre until dead or
HP < 25%') take variable state-triggered durations, causing fixed-clock slow
regimes to phase-drift.

## Acceptance Criteria

1. Extend `docs/derivations/D16-two-timescale-filtering.md` and `Hierarchy` (`cff-03s5`) with an
   explicit binary termination gate `b_t in {0, 1}` emitted by a declared
   fast-level port or deterministic/probabilistic child predicate
   (`probabilistic-options-termination`, Daniel et al. 2016): while `b_t == 0`,
   carry the joint `(regime, fast_state)` boundary and accumulate prior-free
   extrinsic fast evidence without firing the slow transition matrix; when `b_t
   == 1` (or a safety max-duration cap fires), commit slow `Learnables`
   statistics and roll over `P(r_{k+1} | r_k)`.
2. Qualify against an explicitly unrolled single-clock product-state `(r_t, b_t,
   x_t)` factor-graph oracle across variable-length 1-to-17 tick subgoal
   episodes, proving zero slow-prior double-counting across arbitrary hold
   durations and immediate child-goal switching upon termination.
3. Hostile inputs: exercise `b_t` probabilities in `(0, 1)` (soft mixture
   rollover vs. hard observed termination), exact-zero (`NEG`) forbidden regime
   transitions, all-missing sensor ticks during a 50-tick option hold,
   float32/float64 precision, and mid-option `Hierarchy.save_bundle` /
   `load_bundle` parity.

4. Cover an event on the planned expiry tick and a failed final commit.
   One option ending produces one disposition, even after restart. Distinguish
   interruption from completion in the declared model. Aelfrice supplies
   domain predicates and actions. Preserve the soft gate when unobserved.

## Design & Guardrails

- Target FGBench tickets: `fgb-siyn`, `fgb-lukq`, `fgb-4jg7`.
- Change-path rows: **Runtime numerical or status invariant** and **Learnable or
  checkpoint feature** (`hierarchy.py`, `hierarchy_kernel.py`,
  `hierarchy_io.py`, `docs/derivations/D16-two-timescale-filtering.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`
  (against unrolled product-graph oracle), and `current/legacy checkpoint`
  (`Hierarchy` archive schema bump/rejection); `single-instance/vmap` is `N/A`
  for `Hierarchy`.
