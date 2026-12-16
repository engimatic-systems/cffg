---
id: chgr-m5hj
status: closed
deps: []
links: []
created: 2026-12-13T04:35:46Z
type: feature
priority: 1
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, planning, learning, goals]
---
# Plan hybrid chains with live learned dynamics and native Gaussian preferences

## Why / Capability

Audit 3.2. A nine-path controller in tests/hybrid_planning_fixture.py plans
from Gaussian DATA. Adding a component_mniw owner tied across dyn1 and dyn2
trips the learn_plans guard. Giving goal2 half the sensor variance and
lowering a Gaussian BFE preference with the other half trips the one-root
guard. Both models can express the same planning problem (cpgh-81gw).

## Acceptance Criteria

1. Engine.plan_hybrid consumes current Learnables.write point parameters,
   including a source-free planning mirror and tied learned dynamics.
   Demonstrate changed forecasts after write, rebind and CFFGZ reload.
   Planning leaves statistics, learner identity and input state unchanged.
2. Compare equivalent DATA and goals.lower BFE encodings on the same
   forecast, including nonzero offsets, a partial projection, masked DATA
   and multiple goals on different stages. Match exact action probabilities
   and absolute free energy to independent enumeration, including constant
   likelihood terms. Check paired parity between encodings separately.
3. Preserve exact zeros, count live paths and recheck A and Q after every
   write. Compare exact, auto and paired modes, including a 10× longer
   shared-dynamics chain. Preserve explicit cap and exhaustion diagnostics.
4. Cover float32/64, empty support, improper root/noise and unbound readings.
   Reject malformed or ambiguous factors before solving. Preserve all valid
   DATA cases and every factor exactly once. Never reinterpret GFE as BFE.
5. Update README, ARCHITECTURE and LIMITATIONS S1d. Derive preference
   equivalence in DERIVATIONS D3.4 with plain language and test anchors.

## Design & Guardrails

- docs/ARCHITECTURE.md **Learnable or checkpoint feature** and **New IR field**
  for existing semantics. Follow hybrid_goal_chain.py, goals/native_gaussian.py,
  hybrid_goal_planning.py, JSON/hash and bundle reconstruction. Distinguish
  the state root from terminal preferences by connectivity and ownership.
- For a normalized observation and independent Gaussian preference on its
  output, sum covariances in observation coordinates and retain the affine
  map. Extend tests/test_hybrid_goal_planning.py and
  tests/test_goal_numeric_lowering.py.
- Both engine schedules call the same host planner. JIT, vmap, incoming BP
  messages and legacy checkpoints are N/A. Retain D3.6 convergence checks.

## Notes

**2026-12-16T07:53:04Z**

Engine.plan_hybrid now accepts source-free and tied learned point parameters. Connectivity identifies the state prior and integrates terminal affine noise into normalized Gaussian BFE goals. No learner or message writes. Nine paths, reload, masks, both precision modes and twenty-stage paired equivalence passed. 74 related tests, then 41 after cleanup. Docs, cycles and diff checks clean. Combined dashboard follows with chgr-6xdy. GFE and ambiguous priors stay outside this host planner.
