---
id: cw-2uau
status: closed
deps: [cff-831g]
links: []
created: 2026-12-30T17:25:29Z
type: bug
priority: 2
assignee: coopwilliams
---
# Advance a changing regime once on an eligible zero-score reading

D01a advances every column at a committed observation boundary. A reading can change source odds with no destination credit. Skipping the entire table fold treats it as a dropout and loses a reset step after earlier learning.

## Design

Pre-code check — Learnable or checkpoint feature. Reuse the ordinary projected Dirichlet fold with an all-zero increment on observed, nonexcluded events. Keep missing feedback and mere forecasts read-only. Host stage only. Existing dtype, support, JIT and solver contracts and persisted parameter schema remain unchanged.

## Acceptance Criteria

Separate an informative reading, dropout, repeated forecasts and an observed zero-score reading. Compare to exactly one predictive advance and show no extra counts. Preserve stationary zero support and both execution precisions.


## Notes

**2026-12-30T17:27:09Z**

A zero-score observation previously left the learned table unchanged after the first informative observation. The same test failed in both f32 and f64. Reusing the zero-count fold gives exactly one predictive advance with positive hazard. Dropout, repeated forecasts and eligible zero-score reads now have separate checks. All 34 focused transition, regime and derivation cases passed including slow cases.
