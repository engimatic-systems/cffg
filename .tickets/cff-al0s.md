---
id: cff-al0s
status: closed
deps: []
links: []
created: 2026-12-16T09:03:40Z
type: bug
priority: 1
assignee: coopwilliams
parent: cff-ic9i
---
# Exclude conditioned mixture terminals from adaptive Gaussian whitening per live mask

A bound Gaussian mixture output deliberately emits zero information into its DATA slot. The outer solver demanded a positive-definite density there even after the remaining graph converged, so an interval-constrained plan exhausted every startup budget.

## Design

Runtime numerical or status invariant. Resolve each member mask before chart construction. Cover scheduled and flooding, host/JIT, mixed-mask members. Checkpoint N/A.

## Acceptance Criteria

Observed outputs have no latent coordinates. Missing rows retain predictive densities. Prove both mask choices with a real adaptive plan in float32/64. Preserve all support, energy and residual checks on free edges regardless of dimension.


## Notes

**2026-12-16T09:08:46Z**

A present mixture output has no latent coordinates. The outer strategy now selects its Gaussian chart per member from the bound observation mask and retains the predictive density on missing rows. All six observed/missing hybrid cases passed, including an adaptive three-member mask permutation in float32 auto and float64 flooding. The robot now exits startup.
