---
id: ctmr-rrvx
status: closed
deps: [ctmr-tlet, ctmr-yxun]
links: []
created: 2026-12-13T05:01:32Z
type: feature
priority: 1
assignee: coopwilliams
parent: ctmr-wqr8
tags: [map, inference, diagnostics]
---
# Verify tree MAP optimality independently of convergence across execution paths

## Why / Capability

Audit 5.1. A stationary max-product run with a finite decoded energy can
still be wrong by log(9) nats on two binary variables. Callers need evidence
that the returned joint assignment attains the tree optimum (cff-wbhu).

## Acceptance Criteria

1. Compute the best attainable log score from inward max-sum reductions.
   Restore normalization offsets exactly once per subtree and sum component
   optima. Independently rescore the traced tuple against every live factor,
   support constraint and DATA clamp. Publish comparable energies and the gap.
2. Require a valid certificate for a successful exact tree result. Inject
   both a feasible inferior tuple and a forbidden tuple after a correct pass.
   Neither may pass require_converged() or count as proof of infeasibility.
   Verify truly empty support separately. Keep decode and objective consistent.
3. Test equal and near ties in float32/64. Justify error bounds by dtype,
   reduction size and scale. Refine ambiguous comparisons or report unresolved
   precision. Never accept a known inferior tuple via solver tolerance.
   Require atomic public-boundary rejection of `damp=1` once the `0 <= damp < 1`
   guard lands; exercise the admitted iterative path at `damp=0.999999` on
   stale messages (verifying small damped movement cannot certify a large
   undamped residual); and independently inject a supported runner-up after a
   correct exact pass to demand a nonzero optimality score gap. Distinguish
   budget exhaustion from divergence. Nonfinite deltas or arithmetic must fail.
4. Match enumeration and long-chain references at 10× scale. Cover vacuous
   and contradictory evidence, independent batched members, restored models
   and the reduced max tree in ContingentPlanner. Check tied commitments
   against joint policy enumeration, retaining sum-mode branch probabilities.
5. Separate fixed-point status from optimality in public results and metadata.
   Loops and heuristic DELTA hardening earn no global certificate from
   stationarity alone.

## Design & Guardrails

- `docs/architecture/README.md` **Runtime numerical or status invariant**. Check
  exact_strategy.py, iteration.py, compiled_iteration.py, run_results.py,
  Engine and ledger.py. Cover conditioned forests, two_pass, mixed, flood,
  host/JIT and single/vmap. Validate current inputs after every rebind.
  Keep max-mode assignment energy distinct from Bethe free energy.
- Extend tests/test_iteration_checks.py and tests/test_contingent_policy.py.
  Check Colony.spawn and Studio worker sum-product defaults for regressions.
  Preserve the distinction wherever a MAP claim is exposed. New execution
  modes, legacy checkpoint decoding and GFE outer solvers are N/A.

## Notes

**2026-12-20T04:43:34Z**

Can incoming normalization erase a gap? The D21 unnormalized reduction avoids offsets. Independent ledger entries are summed as dyadic rationals and checked against the inward optimum. Sources tree_map.py, ledger.py and D17 for contingent conditioning. High confidence. Thirty focused cases passed plus six checks after stale-message and rebind coverage. Colony keeps its sum-product contract.

**2026-12-20T05:03:02Z**

The integrated dashboard caught a missing MAP certificate on a divergent vmapped Colony member. Route batched iteration results through the same Engine finalizer as scalar and exact runs. All four terminal failure checks passed in both precisions, followed by 29 Colony checks.

**2026-12-20T16:48:45Z**

PR #340 review asks for shared scalar and batched recovery of stale inferred support after rebinding, truthful zero-sweep status and tied policy enumeration. Check a feasible flip alongside an unchanged member and truly empty support in float32 and float64. A zero budget must leave messages untouched and reject require_converged even with an optimal witness. No new numerical rule or factor expansion.

**2026-12-20T16:51:59Z**

Reproduced both failures in float32 and float64. Scalar and vmapped runs now share per-member support preparation. With no sweeps a feasible rebound retains its state and reports iteration_budget. A later collapse of message support reports empty_message_support without discrediting an optimal assignment. Truly contradictory evidence stays infeasible.

**2026-12-20T16:51:59Z**

Enumerated eight policies with two tied optima and a different most probable root action. Float32 and float64 checks cover the chosen policy, both energies, reach and conditional response distributions. All 92 selected iteration, policy, Colony, failure and constraint cases plus six hygiene and README tests passed. The dashboard gate runs on the dependent stack tip.
