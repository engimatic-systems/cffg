---
id: cff-y4dd
status: closed
deps: []
links: []
created: 2026-12-16T09:02:18Z
type: bug
priority: 1
assignee: coopwilliams
parent: cff-ic9i
---
# Preserve affine support and finite derivatives under repeated rank-one position evidence

The two-step bounded plant diverges at motion0 during startup. Backward position evidence on the next state gives a rank-one likelihood. A tiny positive eigenvalue falls below the affine rank cutoff but its roundoff-sized linear tilt survives.

## Design

Runtime numerical or status invariant. Check host/JIT, scheduled and flooding Gaussian message and derivative paths. vmap applies to the same batched rule. Checkpoint N/A.

## Acceptance Criteria

Resolve a rank-one rotated likelihood without changing support, inventing noise, clipping or weakening certificates. Preserve resolvable null tilts and vacuous messages. Compare dense updates and derivative behavior in float32/64 and scale the input. Exercise the bounded robot startup and final certified solve.


## Notes

**2026-12-16T09:07:25Z**

Added direct output-space elimination for proper parents, with innovation I + P C and a determinant-lemma BFE term. A flat likelihood needs no pseudoinverse. Retained rank-aware QR for free parents and explicit null tilts. Both derivative cases and 21 related tests including slow cases passed. The coupled two-step robot reached residual 1.17e-10 in float64 with the companion chart fix.
