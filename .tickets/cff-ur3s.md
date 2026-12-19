---
id: cff-ur3s
status: open
deps: [cff-wgf9, cpi-wew1, cff-m3xj]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, arc-agi-3, eig, colony, contingent]
---
# Score action-conditioned model-disambiguating EIG across heterogeneous candidate Templates

## Why / Capability

Targets FGBench `fgb-z107` (Gate C unlock!), `fgb-cn8u`, `fgb-pq43` and
`fgb-bkh0`. `Colony` batches homogeneous `_batch_signature` graphs while
`Engine.eig` (`H1`) scores only one acyclic categorical sensor; zero-instruction
discovery agents need to select the action sequence `u_{t:t+H}` whose predicted
observations maximally disambiguate M competing world-model `Template`s of
differing topologies.

## Acceptance Criteria

1. Derive (in `docs/derivations/`) and implement an active
   model-disambiguation scorer computing the prior-weighted **Jensen-Shannon
   divergence** `I(M; O_{t+1:t+H} | u_{t:t+H}) = H[sum_m w_m P_m(O | u)] - sum_m
   w_m H[P_m(O | u)]` over shared observable output ports across multi-bucket
   heterogeneous `Colony` ensembles.
2. Compose directly with `cpi-wew1` reachability-pruned factored contingent
   search so multi-step experimental probes enforce strict causal action
   non-anticipativity (no hindsight clairvoyance as to which model `m` is true
   before `O` arrives) and optionally trade off pragmatic goal utility
   (`cff-toie`) against model-disambiguation gain.
3. Verify exact agreement with brute-force Bayesian belief-tree enumeration on a
   4-topology hidden-mechanic grid fixture (proving an informative 0-reward
   probe beats an uninformative move and halves hypothesis entropy in 1 step,
   and identical-prediction topologies yield exact 0.0 bits of EIG regardless of
   internal BFE differences).
4. Hostile inputs: handle candidate models assigning exact zero (`NEG`) support
   to an observation branch (finite JS divergence `<= log M`, zero `0 * (-inf)`
   NaNs), missing/partial sensor subsets, float32/float64, and 32 heterogeneous
   candidate graphs across 4 `Colony` signature buckets.

## Design & Guardrails

- Target FGBench tickets: `fgb-z107`, `fgb-cn8u`, `fgb-pq43`, `fgb-bkh0`,
  `fgb-70ii`.
- Change-path row: **Runtime numerical or status invariant** (`colony.py`,
  `contingent_search.py`, `eig.py`, `docs/derivations/`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` /
  `two_pass` / `mixed` across buckets, and `single-instance/vmap` (`Colony`
  bucket dispatch vs. sequential `Engine` oracle); `current/legacy checkpoint`
  is `N/A` for stateless query scoring.
