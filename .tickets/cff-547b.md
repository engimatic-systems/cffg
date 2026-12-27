---
id: cff-547b
status: open
deps: [cwp-ga0j]
links: []
created: 2026-12-27T07:42:49Z
type: task
priority: 2
assignee: coopwilliams
tags: [runtime, parity]
---
# Probe whether reserved storage changes reachable Anderson history rank

A two-dimensional three-point history gives a different acceleration direction
after zero padding to 128 rows. Both host and device currently scale the rank
threshold with storage. Public reachability and the effect on accepted steps
remain open.

## Design

Runtime numerical or status invariant. Compare vm/outer.py least squares with
vm/outer_fixed.py _anderson on identical active history. For coordinates y and
residuals r take the last three rows y=(0,0),(0,0),(0,1) and
r=(0,0),(1,0),(1,8 eps), scale one. With f32 and f64 the second component
changes from -1 to 8 eps on padding. Keep gauge, FE and acceptance safeguards.
No checkpoint change.

## Acceptance Criteria

Exhibit a reachable public history or establish why the boundary cannot occur.
Compare proposal, handoff, work, certificate and beliefs on host and JIT,
single and permuted vmap, flood and scheduled. Cover both dtypes, sparse
faces, rank deficiency, malformed input and 10–100x reserve. Only adjust the
rank policy if a demonstrated discrepancy warrants it.
