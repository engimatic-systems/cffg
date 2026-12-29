---
id: cwp-v9kp
status: open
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
