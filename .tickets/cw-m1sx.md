---
id: cw-m1sx
status: closed
deps: [cap-d9ci]
links: []
created: 2026-12-30T23:27:09Z
type: bug
priority: 2
assignee: coopwilliams
---
# Make absent learned-sensor readings vacuous

A two-state uniform prediction with an omitted DATA sensor reading moved to [0.426, 0.574] and acquired 0.14653 nats solely from a precision difference between Dirichlet columns. exp(E log A) is subnormalized. Count exclusion alone does not remove the bias.

## Design

Pre-code — Learnable or checkpoint feature + Runtime numerical or status invariant. On a missing terminal matrix_cat DATA leaf only, integrate its normalized Dirichlet predictive before scoring. Extend the existing parameter write path for both RollingAgent and Engine.run_tick. Keep observed and tied neighbors on expected log and planning on its own declared target. Use log domain and exact structural zeros, no new solver or durable fields.

## Acceptance Criteria

Explicit missing DATA has unit likelihood, unbiased state and unchanged counts. Compare actual readings on a tied sibling, dtype and reservation parity, no support widening, later observed read returns to expected log.


## Notes

**2026-12-30T23:28:05Z**

With missing_ports supplied at write time, each absent direct matrix_cat DATA leaf gets log E[A] so summing its outcomes contributes log 1. Observed readers still get E log A. RollingAgent and Engine.run_tick pass explicit None ports. The reproducer now keeps [0.5, 0.5] with FE −4.4e−16. Two dual-dtype clock regressions pass with switched live/absent tied recipients, no padding effect. No serialized changes. Full integration gate under cwp-dd3u.
