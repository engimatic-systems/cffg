---
id: cff-toie
status: open
deps: [cff-czln, cff-94mg, ct1r-ul0i, cwp-tw3w]
links: [cdr-d5zu, cwp-dd3u]
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, gfe, goals, hybrid]
---
# Define and qualify interior P-substitution beyond facing pairs

## Why / Capability

Allow downstream factors beyond the categorical facing pair while preserving
the meaning of P-substitution. Distinguish an admitted factorization from
ordinary conditioning on a sensor.

## Acceptance Criteria

- Extend D05 for matrix_cat, gaussian_mixture and gaussian_mixture_linear.
  Specify the admissible downstream region and consistency constraints. Charge
  its potential and the interior +H[q(y)] correction once. Verify directional
  derivatives, incoming feedback, marginal consistency and signed FE against
  independent optimization under the same factorization.
- With y marginal r, explicit sensor and factorized preference each
  include −H(r). The edge adds +H(r), leaving −H(r) overall. Never add
  this correction again to an absorbed composite. With a coupled preference
  the downstream −H(y,w) leaves −H(w|y) after cancellation. Use consistent
  entropy approximations in all three terms.
- Prove explicit and absorbed terminal parity **within each entropy
  approximation** for an equal `N(±2,1)` probe versus `N(0,1)` idle with
  `N(0,2/.66)` preference: retain both collapsed MI (rounded `0.80471896`,
  with `[0.52157084, 0.69314718]` rounded diagnostics) and the `cdr-d5zu`
  shared-covariance reference (`0.632720193736867` full / `0.63272019`
  rounded, required on the Wave 2B tip once `cdr-d5zu` lands). Keep exact,
  bounded, and surrogate rankings distinct.
- Test live Gaussian feedback with y predictive mean .5 and variance 1.75, w ~
  N(0,1), C=N(y|w,1). The factorized update gives w ~ N(.25,.5). Also vary a
  coupled parent, check selector odds and action by independent elimination
  where exact.
- Only divide on positive support. Recompute an excluded message where both
  terms vanish. Resolve conflicts by feasible restriction or a justified
  failure. Exercise vacuous, signed and rank-deficient cavities with proper
  combined integrals, improper combinations, f32/f64 and 10× dimensions.
- Require pure JAX, dtype-aware guarded solves, gauge projection,
  globalization, finite FE and undamped residual status. Reject incompatible
  factorizations before committing state.
- When composed with cff-6lri, exercise a permuted homogeneous bucket
  and verify batched execution without a per-member serial fallback.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence). No new goal type (`cwp-dd3u`: learned sensors; `cwp-rvqi`:
  shared context).
- New factor or rule family (`AGENTS.md` standing surfaces; `current/legacy`
  schema change N/A; rebuild existing bundles).
