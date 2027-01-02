---
id: cw-q75k
status: closed
deps: []
links: [cdr-x1ei]
created: 2026-12-30T22:45:41Z
type: bug
priority: 1
assignee: coopwilliams
---
# Invalidate stale alldifferent cofactors when bound DATA labels swap

After a feasible assignment is solved, swapping two bound labels leaves valid DATA facing incompatible old cofactors. A fresh valid permutation is classified as INFEASIBLE before its first sweep. Reproduced with 3 and 15 rows.

## Design

Pre-code design check — Runtime numerical or status invariant. Extend the same frontier invalidation to changed DATA, including small cardinalities. Invalidate only inferred factor outputs, preserving explicit clamps, unrelated slots and input state. No change to clock, template or checkpoint.

## Acceptance Criteria

After a simultaneous swap, certify the valid permutation in ordinary and mapped runs. A repeated label must still fail. Releasing all masks must recheck live width. Verify sum/max and small and wide cardinalities.


## Notes

**2026-12-30T22:48:00Z**

Reproduced a false INFEASIBLE after a valid simultaneous permutation at 3 and 15 labels. The common lifecycle now compares incoming exact support across the whole bind and invalidates affected outgoing rows while preserving clamps, the source state and unchanged instances. Verified sum and max swaps, true conflicts and one changed Colony member. 116 focused tests passed across assignment, CSP, iteration, Colony, bundle and failure diagnostics.
