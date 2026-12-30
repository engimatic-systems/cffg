---
id: cpr-k1ou
status: closed
deps: [cff-94mg]
links: [cwp-a33l]
created: 2026-12-17T19:10:01Z
type: bug
priority: 1
assignee: coopwilliams
tags: [vmp, support, numerics]
---
# Distinguish empty mean-field support from impossible model evidence in Engine.run

## Why / Capability

Two anti-diagonal MEAN_FIELD matrix_cat factors with binary priors
[0.9, 0.1] admit finite assignments. VMP can still lose every category
through fractional averages of log zeros. The ordinary controller then
reports INFEASIBLE for that variational trajectory. Decimation already
checks contradictions separately. Standalone inference needs the same
distinction in its status and diagnostics.

## Design & Guardrails

- Runtime numerical or status invariant and New factor or rule family.
  Compare host/JIT, flooding/scheduled, single/vmap, support checks,
  energy and failure attribution. Checkpoint changes are N/A.
- Keep the decimation proof independent of variational support. cwp-a33l
  traces contradictions in exact trees and forests.

## Acceptance Criteria

- Use the satisfiable graph in tests/test_csp.py and a true contradiction
  under bound evidence. Distinguish a failed variational family or trajectory
  from exact empty support. Only a proven contradiction can support a
  global infeasibility claim.
- Preserve literal and sentinel log zeros, vacuous messages, sparse
  positive mass and nonfinite failure precedence. Exercise improper inputs,
  f32/f64, 10–100× larger domains and isolated members in a permuted Colony.
  Include registered discrete potentials.

## Notes

**2026-12-27T07:13:33Z**

Pre-code design check — Runtime numerical or status invariant / New factor or rule family. Move decimation's fresh evidence reconstruction into StateLifecycle. On VMP empty support only, recheck live parameters, DATA and explicit commitments in the shared Engine finalizer. Report variational collapse unless that independent check proves contradiction. Keep +inf, phase and local causes. No second solver, IR, checkpoint or kernel contract change.
Probe — Which evidence and paths are safe? The existing exact tuple predicate handles registered potentials and structured constraints, while inferred zeros can outlive DATA. Host/JIT, flood/scheduled, single/vmap Colony, trust results, batched estimates and the ledger need the same distinction (vm/{csp,schedule_program,engine,estimate}.py, agents/colony.py, high confidence). Exact MAP keeps its certificate. Test both dtypes, sparse positives and zeros, vacuity, invalid input and larger domains.

**2026-12-27T07:23:01Z**

Implemented VARIATIONAL_COLLAPSE, preserving +inf and the source of an empty belief across runs, Colony and calibration. Indirect contradictions may need decimation. Regression reproduced before the fix, 207 focused and 3,964 dashboard tests passed (322 s). Next in the stack is cff-sq28.
