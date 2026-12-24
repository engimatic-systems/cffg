---
id: cwp-b6s3
status: open
deps: [cwp-029k]
links: []
created: 2026-12-24T18:47:21Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave2, hybrid, exact]
---
# Condition publicly on a bounded discrete separator shared by Gaussian factors

## Why / Capability

An observation may identify a common cause of several continuous movements.
Keep that cause and its conditional states together through scoring. Reuse the
same mechanism for any bounded separator that leaves proper Gaussian trees.

## Acceptance Criteria

- Qualify a public sum-product path on a Template with a categorical cause
  shared by equality across multiple transitions. Admit repeated use of the
  same cause once, including DATA on an interior state and a missing final
  reading. Check more than two modes, multiple causes, and partial
  measurement. Require a preflight cost and explicit budget outcome before
  enumerating beyond the cap.
- For each supported assignment s compute its discrete weight p_s and
  conditional Gaussian evidence Z_s. Normalize q_s ∝ p_s Z_s in log space.
  Check −log Σ p_s Z_s = Σ q_s (−log Z_s) + KL(q || p) for a normalized prior.
  Retain between-mode covariance, conditional cross moments, zero masses and a
  signed account of each owner. Distinguish this exact result from the
  original loopy Bethe score.
- Reproduce cwp-029k for all readings, including .26672662 at 1.85. Check two
  fixed interventions and a change in the preferred choice. Verify the
  likelihood normalization separately from action priors and preferences.
  Compare with independent elimination and quadrature.
- Test deterministic, impossible and vacuous evidence, improper conditionals,
  f32/f64, permutation, 10–100× steps at fixed separator and a budget
  overflow. Rebind live parameters and verify cold rebuild parity. Never
  replace an exact request by projection silently.
- Reuse batched exact Gaussian trees where compatible. Report
  BUDGET_EXHAUSTED before expanding an oversized cutset, separately
  from unsupported structure. Keep allocation and execution unchanged
  for unrelated models. Verify this against the current path.

## Design & Guardrails

- Derived component coordinate and Runtime numerical or status invariant.
  Reuse Engine, lowering and conditional tree solves. Check host/JIT and
  single/vmap. Compare flooding/scheduled on admitted reference trees. Rebuild
  current and legacy bundles or refuse incompatible fields.
- No loop of weighted engines in a caller. Distinguish bounded conditioning
  from both bank compression and P-substituted planning.

## Notes

**2026-12-24T18:47:31Z**

Why implement this now? At bc4868af, on the four-step cwp-029k graph with y=1.85, Engine.plan_hybrid rejects the equality selector in auto and exact modes in f32 and f64. Verified directly against Aelfrice probes/shared_regime.py and hybrid_goal_chain._priors. High confidence for this admission gap. The exact model corrects ordinary evidence. It does not make a substituted preference an observation.
