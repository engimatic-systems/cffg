---
id: cw-7j4c
status: closed
deps: [cwp-tw3w]
links: []
created: 2026-12-30T23:24:38Z
type: bug
priority: 2
assignee: coopwilliams
---
# Detect empty predictive support against hard categorical preferences

A proper learned observation matrix predicts every outcome. A fixed categorical preference with a hard zero makes the P-substituted FE infinite even when ordinary evidence is possible. A probe returned CONVERGED at 5e29 in f32.

## Design

Pre-code design — Runtime numerical or status invariant. Extend shared host/device GFE support checks. Distinguish empty substitution from disjoint model support using the existing collapse classification and signed ledger. Preserve BFE, positive C, partial compatible support, both schedules, reserved padding and exact log zero.

## Acceptance Criteria

The full-support sensor conflicts with a hard preference under P-substitution and returns variational_collapse with infinite FE. BFE on the same support can converge. Verify each dtype, single/permute and host/JIT.


## Notes

**2026-12-30T23:25:33Z**

An analytic Dirichlet observation has full support in every column. Shared host/device predicates require a positive fixed C everywhere for finite substituted FE, and any allowed C for ordinary model support. The reproducer now returns VARIATIONAL_COLLAPSE and +∞. Two focused tests pass on single + three mixed Colony members, both dtypes, reserved and unreserved. BFE with the hard preference remains finite. No new solver or kernel. Full suite under cwp-dd3u.
