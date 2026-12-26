---
id: cwp-b6s3
status: open
deps: []
links: [cap-hn8q]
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
- As AC #1 (absorbing `cwp-029k`), reproduce the four-step shared-binary-regime
  `gaussian_mixture_linear` case (`P(s=1)=0.2`, `x0~N(0,0.05)`, variance `0.02`,
  drift `[1,0.25][s]*[1,1,1,0.3]`, `x3` observed variance `0.04`) across
  `y in {0.85, 1.50, 1.85, 2.20}`, matching `0.26672662` at `y=1.85` (vs.
  projected `~0.465420`), sweeping across a decision reversal, and checking
  independent Gaussian elimination and quadrature.
- Test deterministic, impossible and vacuous evidence, improper conditionals,
  singular observation maps, `f32`/`f64`, permutation, 10–100× steps at fixed
  separator and budget overflow (`BUDGET_EXHAUSTED` before exponential
  expansion). Rebind live parameters and verify cold rebuild parity. Never
  replace an exact request by projection silently.
- Reuse batched exact Gaussian trees where compatible, keeping allocation and
  execution unchanged for unrelated models.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Derived component coordinate and Runtime numerical or status invariant.
  Reuse Engine, lowering and conditional tree solves. Check host/JIT,
  single/vmap, flooding/scheduled reference trees, and current/legacy bundles.
  No loop of weighted engines in a caller; keep bounded conditioning distinct
  from bank compression and P-substituted planning.

## Notes

**2026-12-24T18:47:31Z**

Why implement this now? At bc4868af, on the four-step cwp-029k graph with y=1.85, Engine.plan_hybrid rejects the equality selector in auto and exact modes in f32 and f64. Verified directly against Aelfrice probes/shared_regime.py and hybrid_goal_chain._priors. High confidence for this admission gap. The exact model corrects ordinary evidence. It does not make a substituted preference an observation.
