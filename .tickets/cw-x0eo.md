---
id: cw-x0eo
status: closed
deps: [cff-4ejb]
links: []
created: 2026-12-31T00:44:53Z
type: bug
priority: 1
assignee: coopwilliams
---
# Use one whitened residual scale throughout adaptive trust solves

A well-posed adaptive Gaussian with a narrow scalar interval facing a two-component prior stalls at the initial iterate in float32. The trust phase rescales only the largest whitened residuals again after discovery. This suppresses the useful direction below the predicted-decrease gate. An ordinary pre-existing interval reproduced the failure independently of box events.

## Design

Pre-code design check — Runtime numerical or status invariant. Unify the two frozen scale choices in vm/outer.py. Keep D7 block RMS scaling on ordinary charts and unit scale in whitened adaptive charts. Delete redundant initialization. Preserve trust acceptance, support, stationary energy, and undamped certification. No new proposals, persistence, factor dispatch or tolerances. Compare mixed/flood, fixed and reserved, f32/f64, sharp and broad inputs, singular rejection and existing large adaptive solves. Both host and compiled controllers receive the scale, with no new vmap behavior.

## Acceptance Criteria

A narrow live interval sends action evidence through a Gaussian mixture in both dtypes under the existing trust budget. The observed posterior matches direct Gaussian interval probabilities. Verify ordinary controller, active padding and adaptive startup regressions.


## Notes

**2026-12-31T00:46:14Z**

A 0.02-wide interval facing a two-regime prior stalled at a residual above 37,000 for 30 f32 iterations under both schedules. Candidate discovery used unit weights but the trust handoff divided the whitened site by that residual again. One scale owner now preserves unit weights for adaptive charts and D7 block RMS for ordinary charts. Removed redundant initial radius-ceiling and shadow setup. No new solver, no acceptance changes. Both precisions and schedules converged in three iterations in the probe and recovered action probability 0.5742745. Focused reserved and unpadded public cases passed 2/2 including the slow flood replay. Adjacent adaptive, nonlinear, coupled, controller and outer failure suite passed 93/93. Full dashboard follows in cwp-0t4k.
