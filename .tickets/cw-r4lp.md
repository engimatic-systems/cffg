---
id: cw-r4lp
status: closed
deps: [cff-toie]
links: []
created: 2026-12-30T21:22:50Z
type: bug
priority: 2
assignee: coopwilliams
---
# Separate Gaussian chart warmup from categorical support changes

The globalized hybrid solver aborts a proper two-step shared-context Gaussian model after three outer maps with support_restart_exhausted. A zero-information Gaussian cavity can need more propagation than the number of free categorical coordinates, including when a forest already eliminated most edges.

## Design

Pre-code design check — Runtime numerical or status invariant. Inspect chart packing, startup and outer phases. Reuse the existing propagation map and account for transient Gaussian startup without weakening support-change limits or certifying an improper reference. Keep all host, JIT, scheduled/flood, single/vmap and compiled paths consistent. No schema change.

## Acceptance Criteria

A finite proper shifted/partial Gaussian preference converges under the default globalized solver for short and extended paths. An unresolved reference has a bounded, explicit failed status. No changes to logarithmic support, precision floors, accepted-state certification or current/legacy restores. Check f32 and f64, sparse and singular references.


## Notes

**2026-12-30T21:28:43Z**

Measured active rank at the conditional solve. The final projected edge remained singular on the third chart and became proper on the fourth. At K=20 the proper prefix grew by one edge per pass. Separate the discovery limit for fixed-face precision propagation by the active Gaussian directed slots. Categorical face changes keep the existing limit and adaptive startup is unchanged. Discovery remains in outer_map_evaluations. Unidentified edges still diverge without a ledger. 75 focused outer-failure, live-preference and shared-context tests passed including slow f32/f64 and K=20. No fallback.
