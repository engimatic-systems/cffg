---
id: cwp-ga0j
status: closed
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

**2026-12-27T07:39:10Z**

Pre-code design check — Runtime numerical or status invariant. Trace and probe the existing D7 host and compiled phases, including their handoff. Only if the probe separates them, share the host active-coordinate floor with the fixed controller using the existing dynamic chart mask. Keep the solver, IR, chart storage and tolerances. Check single/vmap, flood/scheduled and a restored bundle. Current/legacy agent checkpoints N/A. Both dtypes, sparse/vacuous faces, nonfinite failures and 10–100× reserve.
Probe — Can capacity reach the decision? Yes, OuterStructure forwards arena.reservation, vm/outer_coordinates.py preserves the active mask in CoordinateTables, vm/outer_fixed.py uses size and vm/outer.py uses active_size. Only host can declare terminal stationarity, so compare work too. High confidence by inspection. A scaled scalar residual can place its gradient between floors.

**2026-12-27T07:43:11Z**

Reproduced on the binary sensor from tests/test_gfe.py. A warm log ratio of −1/(16 eps) yields normalized merit gradient 16 eps, between 3–4 active and 128 reserved units. The old compiled phase handed off before trials in both dtypes, consuming 18 maps and two linear iterations versus 15 and one. After the shared floor both use 15 maps, eight trials and one linear iteration. Seven warm single-member flood runs (median ms, tight/padded) gave f32 host 9.32/11.27, compiled 3.02/3.82 and f64 host 10.09/11.20, compiled 3.19/3.72. The timings describe this local run. cff-547b tracks a separate history rank probe.

**2026-12-27T07:51:02Z**

Shared active gradient floor with exact parity of beliefs, FE trace, work, action and RNG in the public regression. 66 focused, two slow controller tests and all 3,970 dashboard tests passed (328 s, exit 0). Teardown emitted a JAX garbage-collection callback warning after all tests completed. The next distinct probe is cff-547b.
