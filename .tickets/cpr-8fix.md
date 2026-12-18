---
id: cpr-8fix
status: closed
deps: [chgr-blty]
links: []
created: 2026-12-18T06:14:57Z
type: bug
priority: 1
assignee: coopwilliams
parent: chgr-tnds
tags: [hybrid, inference]
---
# Preserve selector odds for observed mixtures with strongly scaled input coordinates

The selector permutation case on PR #317 also loses the thin direction of the predictive covariance in float32 and float64. Its inverse placeholder gives finite but incorrect branch odds. A decision needs the same probability after changing labels, with the absolute likelihood verified independently.

## Design

Runtime numerical or status invariant. Use the posterior mode and Gaussian log determinants in input coordinates for point DATA. Exercise observed_mixture on Engine, both schedules, Colony, batched messages, statistics and energy. Ordinary unobserved updates and checkpoint formats are unchanged.

## Acceptance Criteria

Match analytic branch densities and selector probabilities when a common channel dominates the independent observation noise by 10 or more orders of magnitude. Check both selector orders, f32/f64, missing readings, zero support and vacuous Jacobians, plus 10x components. Preserve explicit failure for invalid live precision, with no artificial floor.


## Notes

**2026-12-18T06:16:31Z**

The reported float32 example gave log evidence -29.468899 instead of -16.369360. The analytic determinant is 3s²+2. Both precision cases now match it, including responsibilities and marginal odds. Seven focused tests passed. Verify both orders and Colony with the common-subspace change.

**2026-12-18T06:44:45Z**

536688ab evaluates the posterior-mode integral. Both selector orders now converge with identical continuous posteriors and energy. The smaller probability at scale 1e6 is 3.41157e-6 in float32. Direct evidence, responsibilities, the flooding Colony batch, missing readings, exact log zeros, 20 branches and vacuous-input Jacobians passed. The combined dashboard passed at 1e50875c. No further work here.
