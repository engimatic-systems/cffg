---
id: cff-grun
status: closed
deps: []
links: [cff-o339]
created: 2026-12-19T04:28:58Z
type: task
priority: 2
assignee: coopwilliams
---
# Qualify JAX persistent compilation caching on the default suite

Determine whether a private local JAX cache can recover the ten-minute default gate on the M2 Max while preserving numerical coverage. Distinguish the cost of enabling it on a new checkout from repeated runs and reuse after changes.

## Design

Measurement only. The architecture index has no runner row. Use the tooling verification suite and compare the dashboard, pytest selection witness, worker outcomes and runtime receipts. Host/JIT, scheduled/flooding and single/batched paths keep all existing tests. No changes to engine rules, dependencies, CI, serialization, agent policy or slow markers.

## Acceptance Criteria

Time complete four-worker uncached, empty and warm runs in separate processes, with repetitions and explicit resource costs. Compare actual collected IDs, skips and outcomes, check changed inputs and a fresh worktree, and test precision and mask isolation. Report cold and warm headroom, disk growth, validity limits and a recommendation. Never relax the gate or infer a full result from a subset.


## Notes

**2026-12-19T09:12:29Z**

Can local disk caching meet ten minutes? Yes on repeat runs and across the tested change, with high confidence on this host. At 69de1517 the median fell from 770.133 to 322.032 s with a 10 ms cutoff. Both runs after upgrading from 05d32111 passed under 464 s. Both empty caches exceeded 680 s. All 28 successful reports matched their revision and had zero skips. See notes/benchmarks/jax-persistent-cache.md and ~/agent-share/cffg-jax-study-69de1517/runs.csv.

Does the interrupt warning disqualify a run? No missing worker, failed case or interrupted exit was observed. Three of 28 logs recorded a KeyboardInterrupt inside the JAX GC callback at 100%. xdist 3.8.0 sends workerfinished before final cleanup (remote.py 142–149). execnet 2.1.2 can send SIGINT during termination (gateway_base.py 1235–1248). Moderate confidence in a teardown explanation, exact sender unknown. The warnings remain annotated.

Reverse-order precision, mask and restart checks passed, including three targeted slow tests. Flipping the Gaussian entropy sign in an isolated copy failed the Kalman oracle identically warm and uncached. Restoring the sign passed. Keep one private directory at a stable path. Moving it missed even with matching sources. No runner, policy or dependency changes. The parent retains adoption and cold-start work.
