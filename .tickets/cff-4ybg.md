---
id: cff-4ybg
status: in_progress
deps: []
links: []
created: 2026-12-09T17:11:32Z
type: task
priority: 2
assignee: coopwilliams
parent: cff-qj57
tags: [compiler, schedule, performance]
---
# Select categorical hub schedules from actual DATA clamps

## Background
A high-fan-out categorical observation can leave a cyclic graph of equality factors in the schedule even after the external port fixes the common label. The same Engine may later receive a missing reading.

## Outcomes
Meet cff-qj57 criteria 1.3, 2.4, the DATA control in 2.5, and 3.1.2. On a high-fan-out observed hub, show the shorter conditioned schedule and check energies, support and posteriors against an unclamped reference schedule. Observe, clear to None, and rebind; two simultaneous states from one Engine and Colony members with different masks must select sound schedules.

## Method
Architecture change path ‘Runtime numerical or status invariant.’ Preserve source templates, layouts, and public results. For the observed schedule account for both the clamped equality constraint and likelihood messages sent back to it. Compare host/JIT, scheduled/flooding and single/batched calls. Learning checkpoints are N/A. Test contradictory support, a vacuous input, float32/float64 and a wide hub. Never infer a new observation from an internal posterior.

## Definitions
A DATA clamp is an external observation fixing one label. Equality factors copy a state into its neighboring conditionals. A cut removes conditional dependencies from the schedule while preserving their probability and energy terms.


## Notes

**2026-12-09T17:11:44Z**

Which Wren port segments are authoritative? arena.data_slots and StateLifecycle.bind_data set only the external message, with exact NEG outside one label for observations and a uniform message for None. On the 51-block perception fixture move and probe have 2 and 46 equality nodes; conditioned removal of those equality dependencies makes the remaining 303-factor graph a forest. Source: lifecycle.StateLifecycle, registered.lowering._conditioning, schedule._island_nodes_and_links and the synthetic fixture. High confidence for this topology; require parity against ordinary BP for contradictory evidence and missing observations.

**2026-12-09T17:18:05Z**

Implemented exact observed forests, external-port dispatch and Colony selection. Four focused tests passed in 6.34 s, including positive, sparse, contradictory, vacuous and float32 inputs. On the small two-reading example, observing 0 gives -log(0.36); observing 1 gives -log(0.26). Rebinding after an inferred zero now agrees with a fresh solve. The wide 51-block comparison is running before choosing stage fusion.
