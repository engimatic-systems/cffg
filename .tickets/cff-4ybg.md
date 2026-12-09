---
id: cff-4ybg
status: closed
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

**2026-12-09T17:23:25Z**

The 51-block wide perception model converged with identical energy 81.23005135407297 in nine colored sweeps or one conditioned pass. Fusing all 260 conditioned stages into one executable cost 135.36 s cold versus 9.96 s for colored; warm medians were 10.79 ms and 24.32 ms. Replaced whole-graph fusion on wide forests with reusable local categorical updates and independently compiled support, flooding certificate and the existing free-energy callable. The 5-row padded-stage regression preserves all active and unwritten coordinates. All five focused tests pass. Final cold timings for the separated kernels follow.

**2026-12-09T17:34:58Z**

Seven warm samples in separate, idle CPU processes: the public colored baseline was 10.388 s cold/25.73 ms warm, and the wide per-factor conditioned implementation was 15.947 s/19.18 ms. Peak process RSS decreased from 1,454,587,904 to 1,405,468,672 bytes. A combined packed traversal + packed ledger prototype was 6.787 s/37.28 ms. It also converged in one pass and differed in BFE by 8e-14 nats. The per-factor and packed paths favor different workloads. Cooper has been asked which default to qualify; the isolated cold/warm measurements are in PR #291.

**2026-12-09T17:41:54Z**

Cooper set the release condition: enable DATA cuts only if reusable kernels beat the 9.96 s original cold result (or a shorter gated schedule wins both cold and warm), otherwise remove them. The combined prototype reached 6.79 s with matching energy. Integrated the shared packed tuple traversal, independent flooding certificate, complete support predicate and reused ledger on the public path. Removed the 15.95 s per-factor implementation. A parameter replacement that opens a new state reindexes its support and round-trips a previous State. Final standalone timing and gate follow.

**2026-12-09T17:47:40Z**

Cooper set a 9.96 s cold cutoff for the default. Clean-process 51-block public perception: 1.722998 s cold, 21.6501 ms median of seven warm runs, one certified pass, physical BFE 81.230051354073. The same-host unconditioned reference took 10.388 s / 25.73 ms / nine sweeps. The qualifying packed DATA schedule is enabled by default. Final full suite next.

**2026-12-09T17:50:32Z**

Numerical review found two exact-support edge cases. A float32 factor in a float64 state must retain its native normalization precision, and positive logits within a few ulps of the finite NEG sentinel can make an omitted tuple distinguishable from zero. Admission now checks live dtypes and one-sixteenth of the sentinel spacing. Every stage verifies its output bound and replays the same unpadded conditioned schedule if it crosses that margin. Six focused cases pass. Source: rules.bp_categorical, runtime_checks._np_log_support, IEEE-754 spacing. A fresh suite will certify this final head.

**2026-12-09T18:16:52Z**

Final head with the dtype and sentinel guards repeated the 51-block benchmark at 1.697578 s cold, 22.3181 ms warm (7 samples), 1 certified sweep and BFE 81.230051354073. The default clears Cooper’s 9.96 s gate. Final dashboard completed 3,598 tests with zero failures in 759.488 s. The observed-hub cases accounted for 7.216 worker-seconds. The suite time is above the 600 s project target; coverage was retained.
