---
id: cwp-vsda
status: open
deps: [cap-d9ci, cff-831g, cwp-h6o0, cwp-rvqi, cwp-f4cu, cwp-4tox]
links: []
created: 2026-12-24T18:47:21Z
type: epic
priority: 2
assignee: coopwilliams
tags: [wave2, hybrid, qualification]
---
# Qualify closed-loop two-rate control with a learned switched plant and live goals

## Why / Capability

A slow commitment can stay in force when a fast measurement changes control
authority. Establish that the public combination works with learning and
restart. Qualifying each operation alone cannot demonstrate this.

## Acceptance Criteria

- From one serialized model couple a slow context to both preference and
  continuous dynamics. Hold a decision for 24 ticks. Include bounded fast
  controls, an optional informative sensor, a revealing on-time cue at tick
  eight, an override and a restart mid-hold. Require one public rolling path
  with no external inference or score correction.
- Use cwp-rvqi on the fixed-context control. With switching enabled, check
  small windows by independently enumerating switching paths and conditioning
  Gaussian states. Compare actions, posterior moments, pending and committed
  Dirichlet and MNIW credit, signed terms and status. Distinguish projected
  estimates, exact conditionals and the planning objective.
- Verify a kept and a revised commitment, restored keys, actual input, missing
  and duplicate readings, impossible and vacuous support, f32/f64, 100× ticks,
  failure rollback and bounded memory. Compare one-rate and shared-gain
  controls. Export and replay without a simulator.
- State separately whether delayed packets can be assimilated. A refusal must
  be atomic. A delayed replay claim also requires the cwp-9w2u trace on this
  model.
- Use four independent tool entrants for any scored control experiment.
  Keep the switched model identity and replay tests runnable alone.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Verify host/JIT, flooding/scheduled on eligible references, single/vmap
  where batched and current/legacy restoration.
- No task-specific policy, environment or downstream success condition. Keep
  the categorical proof and baseline consumer trials independent.
