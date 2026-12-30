---
id: cff-cupz
status: open
deps: [ctmr-wqr8, cff-94mg, cdr-x1ei]
links: [cff-gftu]
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, nethack, csp, alldifferent, scale]
---
# Qualify wide matching with consistent approximate beliefs and certified assignment checks

## Why / Capability

An observation can change beliefs about every other identity in a large
one-to-one assignment. Expose an honest scalable solution when exact subset or
narrow-frontier computation exceeds budget.

## Acceptance Criteria

- Keep exact DP through 10 and cdr-x1ei on verified narrow frontiers. Prove
  feasibility separately with Hall matching. For dense 10 < n ≤ K ≤ 64 derive
  a consistent variational objective, outgoing cavities, pseudomarginals and
  ledger. Distinguish square matchings and rectangular injections.
- Compute a zero-incoming cavity by exclusion, never division. On
  [[2,1],[1,2]] exact permanent 5 gives diagonal probability .8, optimized
  Bethe permanent 4 gives 1. Mixing exact cofactors with the latter entropy
  must fail. Keep duplicate assignments at infinite cost.
- Label approximate sum mode and evidence_bound=None globally. For local
  square certificates state hypotheses, optimization error and any padding
  correction. Report the universal K/2 log 2 diagnostic only under its
  assumptions. A value bound does not bound the marginals.
- Qualify max mode, ties, traceback and decimation with an independent
  primal/dual assignment check. Test Hall violations, vacuity, near ties,
  sparse and dense K=8,26,64 and f32/f64. Use dtype-aware globalization and
  residuals with divergence and exhaustion. Measure accuracy, calibration and
  runtime.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family and Runtime numerical or status invariant.
  Exercise constraint validation, kernels, DATA masks, ledger, host/JIT,
  flooding/scheduled, single/vmap and current/legacy bundle reconstruction.
- Qualify synthetic assignments here. cwp-rvvz adds active choice.

## Notes

**2026-12-23T20:57:12Z**

What can be certified? Optimized square Bethe permanents and assignment witnesses have different guarantees. See Vontobel §§III–IV (https://arxiv.org/abs/1107.4196), Dong–Jain (https://arxiv.org/abs/2609.02017) and Bayati et al. (https://arxiv.org/abs/cs/0508101). High confidence in the 2×2 counterexample. Unit-row padding requires subtracting log((K−n)!) from the exact padded log count. Re-derive the bound with padding and girth before reuse.
