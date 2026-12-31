---
id: cwp-v9kp
status: in_progress
deps: []
links: [cwp-wgcm, cwp-mm2t]
created: 2026-12-26T06:02:08Z
type: task
priority: 2
assignee: coopwilliams
tags: [wave2, ledger, derivation]
---
# Verify signed free energy across cuts, dormant branches and exact recovery

## Why / Capability

Prove a stored region still pays for surprising evidence. Give modelers
a small reference for the conditions under which a summary is exact.

## Acceptance Criteria

- Turn docs/derivations/D25-region-accounting.md into executable identities on
  fixed models. Compare direct enumeration, full Engine trees and reduced
  representations. Reconstruct each signed node, cut correction and scale,
  then check the total across replace, rebind, return and repeated swaps.
- Match log(16/3), zero support and the identity leaf with changed cut belief.
  Move a high-surprise constant likelihood between representations. It cannot
  vanish or be charged twice. Change a learned parameter and verify the scale
  derivative and conditional counts against enumeration.
- Check unequal branch sizes, normalized dormant states, observed versus
  imposed stops, informative silence and the conditional selector KL.
  Splitting one dormant state must preserve the posterior. Show an
  unnormalized branch breaks it.
- Preserve the correlated two-bit separator, outgoing cavities, costs and next
  choice. Exhibit the P-substitution counterexample. Require the full boundary
  response or expansion. Show why equal beliefs alone cannot certify Bethe/GFE
  or learning on constrained graphs.
- Specify a serializable joint separator with support and scale (D25 §6).
  Check an all-NEG likelihood before normalization. It is impossible.
  Reject cuts splitting a fused GFE term or tied goal or mu3 group.
  Invalidate parked likelihoods on an exterior parameter update. Verify
  change-hazard credit by ordered replay without posterior subtraction.
- Test invalidation, infeasible, sparse and vacuous inputs, f32/f64,
  10–100× scale, dtype-aware residuals, budget exhaustion and divergence.
  A stationary cached score cannot establish convergence.

## Design & Guardrails

- Derived component coordinate and Runtime numerical or status invariant.
  Compare host/JIT, flooding/scheduled and single/vmap for supported
  references. Current/legacy N/A for algebra. No persistence or runtime
  feature here.

## Notes

**2026-12-26T06:10:16Z**

When is a compact score exact? An ordinary calibrated tree preserves the
boundary likelihood and its log scale. A predictive channel can depend
nonlinearly on the cut belief. See D25 §§2–5, `kernels/rules.py`
(`gfe_energy_stats`), and `vm/ledger.py`. High confidence within those
assumptions. No generic loop claim. Stays independent (`deps: []`) and
separable as test-only D25 algebra even if Wave 2D is parked.

**2026-12-31T02:07:19Z**

Pre-code design check — Derived component coordinate and Runtime numerical or status invariant. No runtime, cache, persistence or new IR. Build fixed test-only references with ordinary Engine trees, fe_breakdown, real compiled ownership plans, Colony and Learnables. Compare signed full and reduced owners to direct finite sums. Carry ordered joint support, normalized likelihood and scale, evidence identity, parameter version and reconstructible owners in a JSON round trip. Exercise rebind, return, tied changes and ordered hazard replay. Independently test selector normalization, elapsed evidence, joint cavities and the action, and prove by three beliefs why the substituted boundary needs a functional. Reuse sensor builders, ledger checks and real tied plans rather than a new runtime. Compare host/JIT, flooding/scheduled and single/vmap where supported. Current/legacy N/A for algebra. Check true zero support before subtracting scales, vacuous inputs, float32 and float64, 10–100×, fresh residuals, infeasibility, exhaustion and divergence. No new iterations or globalization. Exactness limited to declared finite ordinary trees at calibration.

**2026-12-31T02:07:19Z**

Side research — What must a boundary preserve? D25 §§4–6 with tests/test_ledger.py, tests/test_gfe.py and tests/test_separator.py gives opposite restore probabilities 23/40 and 7/40 from two reports with identical unaries. A fixed identity channel with substitution gives q proportional to sqrt(d) and a nonlinear contribution log 2 − H(q). Resolve fused endpoints on gfe_x_edges and complete rows from goal_parameter_plans and mu3_groups, including ties across cardinalities (compiler/compiled.py, tests/test_shared_goals.py and tests/test_mu3.py). For hazard 1/2 and uniform binary Dirichlet, observing 0 then 1 gives (6/5, 9/5) in the active column while replaying only 1 gives (1,2), from moment projection (tests/test_transition_change_derivation.py and vm/learn.py). High confidence, to be checked on actual engine plans.
