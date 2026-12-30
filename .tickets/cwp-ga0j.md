---
id: cwp-ga0j
status: open
deps: []
links: [cff-6lri, cap-sflr]
created: 2026-12-23T21:09:25Z
type: task
priority: 1
assignee: coopwilliams
tags: [runtime, parity]
---
# Check padded trust-region stopping against active-coordinate solves

## Why / Capability

A padded batch must not declare a stationary nonroot or abandon a step because
an unrelated neighbor needed more storage. Establish whether the two gradient
tests can differ on reachable public graphs.

## Acceptance Criteria

- Compare the active dimension in outer.py with the capacity in
  outer_fixed.py. Trace which chart actually reaches each controller,
  including fixed-to-host handoff. Test tightly packed and padded cases with
  identical active coordinates and the same residual.
- Construct a public mixed-GFE or adaptive model and vary reserve and member
  order. Include a scaled gradient between the two candidate floors. Compare
  acceptance, handoff, objective sequence, undamped residual, status and total
  work. If an invariant forbids this case, prove it with an executable
  assertion.
- When semantics agree, use one decision rule. Keep gauge projection,
  globalized steps, finite FE checks and exhaustion distinct from divergence.
  Test sparse/vacuous faces, nonfinite proposals, f32/f64 and 10–100× spare
  capacity.
- Require parity of returned beliefs, action, failure category and key
  consumption. Compare dispatch and wall cost separately. Do not loosen
  stopping criteria to obtain agreement.

## Design & Guardrails

- Runtime numerical or status invariant. Verify host/JIT, flooding/scheduled
  when admitted and single/vmap. Current/legacy N/A to the stateless decision.
  Recheck on a restored model.
- Limit the change to demonstrated discrepancies. No solver rewrite based on
  similar code alone.

## Notes

**2026-12-23T21:09:25Z**

Does capacity enter the stopping test? At bc4868af outer_chart.py defines distinct size and active_size. outer.py around 784 scales by active_size, outer_fixed.py around 160 by size. Verified by inspection with Neon. High confidence in the source difference. A reachable behavioral discrepancy is unverified.
