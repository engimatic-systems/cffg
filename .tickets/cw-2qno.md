---
id: cw-2qno
status: closed
deps: [cw-aqlj]
links: []
created: 2026-12-30T18:03:31Z
type: bug
priority: 2
assignee: coopwilliams
---
# Use one partial affine prediction for rectangular and batched ordinary factors

An ordinary gaussian_linear factor loses an unbounded direction when a broad but proper source is combined with a free one. In f32, adding a singular sibling to the same batch changes the bounded precision of [[1,1e7],[0,1]] from .5 to 1.0. The unit scalar sum with diag(0,1e-14) spuriously returns 2.5e-15. This is the same defect as the mixture projection but in the alternate raw-message path.

## Design

Pre-code check — Message rule, energy and sufficient statistic. Reuse the free-image projection and fixed-rank derivative from cw-aqlj and remove the ordinary joint-rank and whole-batch determinant switches. Keep the full-rank covariance QR and existing ordinary invalid-input contract. Shared kernel covers JIT, eager, vmap, flood and schedule. No checkpoint, solver, model or agent changes.

## Acceptance Criteria

Vacuous rank and weak proper components survive rectangular maps, singular siblings and extreme gain/prior/noise ratios. Test single and batched ordinary messages and fixed-rank derivatives in f32/f64. Re-run Gaussian, mixture, switched, bank and dashboard gates.


## Notes

**2026-12-30T18:09:18Z**

Both singular-neighbor regressions failed before. Shared kernels/gaussian_projection.py now owns the free subspace, projected QR and its fixed-rank derivative. Removed the batch determinant switch, joint design and separate pseudoinverse JVP. Source delta from this extraction and repair is −44 lines including the moved functions, without an API change. All 184 targeted Gaussian, nonlinear, mixture and affine checks including slow cases passed after unification. Gradients were finite for all five arguments over 32-member mixed batches and five rectangular or square shapes per dtype. D03.1 and the hybrid architecture index describe the common rule.
