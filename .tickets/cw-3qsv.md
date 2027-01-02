---
id: cw-3qsv
status: closed
deps: [cwp-wdcz]
links: []
created: 2026-12-30T15:09:06Z
type: bug
priority: 2
assignee: coopwilliams
---
# Do not credit a disconnected hidden learner for another component’s execution

A single new local reading in a two-copy filter at three ticks raised a tied prior from 41 to 47 instead of 42. A remote action lets predicted hidden assignments through even when the component has no data.

## Design

Pre-code — Runtime numerical or status invariant and Learnable or checkpoint feature. Move the existing component walk to shared host timing logic and filter contributions by actual DATA ownership before staging deferred statistics. Preserve the applied control component, ordinary explicit accumulate and no-execution exclusions. No change to IR, solver, JIT or checkpoint shape.

## Acceptance Criteria

Shared and private sources accumulate once on the measured copy only. Compare run_tick, RollingAgent and grouped/ungrouped predictive scores with missing data, a remote action, f32/f64, scheduled and flood, compact and expanded owners. Preserve parameter cadence and resume.


## Notes

**2026-12-30T15:11:11Z**

The scheduled learner now intersects per-source eligibility with the components touched by the current observation or explicit control. The prequential scorer and rolling windows share the same cached connectivity walk. Public direct accumulate still takes explicit exclusions. Passed 54 related cases including opt-in tests. All eight qualifying configurations recovered 42 rather than 47 or 74 counts after one more measurement. No schema changes.
