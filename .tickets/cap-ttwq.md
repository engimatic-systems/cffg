---
id: cap-ttwq
status: open
deps: [cff-03s5]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [time, wave15]
---
# Schedule declared components independently on a shared tick grid

## Why / Capability

Model authors should be able to declare the schedule of each compatible
component, including siblings that share a rate, without editing the engine
or selecting an inference kernel.

## Acceptance Criteria

- Bind named components to clock phases. Allow distinct sensing, inference,
  command renewal and learning cadences. Specify which inputs are retained,
  consumed or absent. Keep one-rate defaults and fixed-ratio Hierarchy valid.
- Prove two rates and more than two components. Use a fast sensor and
  controller plus two independent slow consumers. Hold one output while
  evidence still changes beliefs. Change declaration order without changing
  results. Repeat with a shared parameter and one identifiable observation.
- Compare with explicit unrolling for phase offsets, co-firing, new evidence
  arriving during a hold and interrupted/retried execution. A sensor event
  may inform several variables but its likelihood and counts enter once.
- Check exact zeros, vacuous inputs, float32/64, 10× components and
  100× ticks. Track peak carry, compilation and per-tick work. Reject
  inconsistent causal orders before the first action. Restore mid-phase
  without changing keys, FE owner totals, learned counts or next action.

## Design & Guardrails

- Reuse cap-toqt and the coupled two-rate proof. Schedule model components,
  never arbitrary Python functions inside a compiled graph. Aelfrice chooses
  the actual rate policy. cap-a2pw tests additional distinct clocks.
- Architecture rows New IR field and Runtime numerical or status invariant.
  Verify host/JIT, single/vmap when batched, current/legacy checkpoints and
  both flooding/scheduled reference runs. Document unsupported consumers.
