---
id: ct1r-9qqy
status: closed
deps: []
links: []
created: 2026-12-12T21:12:49Z
type: bug
priority: 1
assignee: coopwilliams
tags: [colony, runtime]
---
# Leave every Colony member unchanged when a heterogeneous request is rejected

## Why / Capability

Tier 1 audit 5.3. A rejected `Colony.run` must be safe to retry regardless of
spawn order. Today each successful group writes state and `last_results`
before later groups check whether the request is supported.

Spawn a binary categorical prior [0.1, 0.9], then deterministic GFE
(`tests/test_mu3.py`, `_model(parameter_message=False)` and `_arrays()`).
`run(3, tol=1e-5, damp=0.5)` raises after changing the first member's
messages and recording a result. An adaptive Gaussian from
`tests/nonlinear_fixture.py` with `outer_solver="compiled_trust_region"`
does the same. Reversing spawn order leaves both populations untouched.

## Acceptance Criteria

1. Both requests reject in either order with an actionable reason. Compare
   every member's full state, bindings, mu3 particles and key cursor, and all
   `last_results` entries before and after, including empty and populated results.
2. A valid retry agrees with an untouched control on state, FE, status and
   iterations. Include multiple same-structure members, the existing
   functional mu3 rejection before mutation (cff-rqqc), and a reusable
   multi-group case pairing a successful mu3 member, a low-ESS/budget-exhausted
   mu3 member and an invalid request in a later group under reversed group
   order and permuted intra-group member order (with keys bound to member
   identity): the rejected call must leave every cursor, cached result and
   particle unchanged, and fixing only the invalid request must match untouched
   standalone `tests/test_colony_mu3.py:47–74` runs on ESS, status, failure
   reason when available and next PRNG key without neighbor interference.
3. An accepted call still publishes independent results for healthy and
   infeasible or exhausted members (cff-sj1w, cff-wbhu). Preserve exact-zero
   contradictions, float32 and float64 behavior and batching at 10× population.

## Design & Guardrails

- **Runtime numerical or status invariant** in `docs/ARCHITECTURE.md`.
  Check all groups before mutation or stage results until the request succeeds.
  Cover `colony.py` dispatch to exact, interval, ordinary, adaptive and GFE
  paths, including host/JIT trust controllers, flooding/scheduled and
  single/vmap. Current/legacy checkpoints and solver math are N/A.
- Extend `tests/test_colony_failures.py` and `tests/test_colony_mu3.py`.
  Specify rejection and retry in ARCHITECTURE §5b and README. Clarify the
  remaining mixed-population solver restrictions in LIMITATIONS.

## Notes

**2026-12-16T05:05:12Z**

Colony now stages group results until the whole request succeeds. Both ordinary-first reproducers failed before the fix. Focused Colony, failure, mu3 and interval forest tests passed (41). Explicit slow mixed-request and converged/low-ESS/impossible-goal permutation cases passed (6), including retry, cached results and key cursors. Doc, diff and cycle checks passed. Full validation follows on the stack.
