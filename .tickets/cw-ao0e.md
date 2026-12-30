---
id: cw-ao0e
status: closed
deps: [cwp-ga0j]
links: []
created: 2026-12-30T21:47:26Z
type: bug
priority: 1
assignee: coopwilliams
---
# Retain resolvable curvature on small finite trust-region residuals

A unit rotation at sqrt(eps)/4 admits an exact interior Newton step. The current CG curvature and Cauchy guards compare O(eps/16) to eps, discard both steps and return a negative prediction. A public learned Gaussian plan halted at tick 49 despite remaining budget.

## Design

Pre-code design check — Runtime numerical or status invariant. Use relative roundoff for the matrix-free dot product and the nonnegative Cauchy norm. Keep outer stopping, actual merit, globalization, and failure signals. One JIT kernel shared by adaptive, compiled, vmap and single paths. Scheduling, support and checkpoints unchanged.

## Acceptance Criteria

On both dtypes recover the interior rotation step even with no Krylov budget, compare active/padded single and mapped, keep zero and nonfinite guards, and test the learned rolling replay at the original tolerance.


## Notes

**2026-12-30T21:49:49Z**

Before repair the rotation returned negative predictions in both dtypes. A relative dot-product bound and a nonnegative Cauchy quadratic preserve resolvable curvature. Skip the degenerate boundary intersection for a zero gradient. No changes to solver tolerance, acceptance or status rules. Added CG/Cauchy, active/100× padded, f32/f64 and single/mapped tests. All 78 focused outer, adaptive and mixed tests passed. Restoring the original failure at tick 49 now gives root residuals of 1.20e-5 and 2.14e-5 below the original 3e-5. Core net −2 raw lines.
