---
id: cff-czln
status: closed
deps: []
links: []
created: 2026-12-14T21:50:53Z
type: bug
priority: 1
assignee: coopwilliams
parent: cff-ic9i
tags: [validation, agent, hierarchy, studio, particles]
---
# Repair rolling boundary declarations, goal rollover lookup, zero-move particle history, hierarchy cost drift and parent permutations

## Why / Capability

Audit 1.1, 1.7, 2.8, 4.1 and 6.1 expose five independent contract defects on
shipped features: separate rolling `JOINT` bindings silently drop cross-block
correlation (`1.1`), categorical goal rollover hardcodes parameter `"Cc"`
(`1.7`), `static_parameter_particles` retains every historical reading even when
`move_steps=0` (`2.8`), two-clock `Hierarchy` accumulates $O(T^2\epsilon)$
canceling-cost drift and rejects its own checkpoints (`4.1`), and Studio parent
permutations omit consumer input slices (`6.1`). Fixing these early unblocks
downstream boundary, structure and Studio work without waiting on new math.

## Acceptance Criteria

1. `1.1a`: Reject multiple coupled rolling boundary bindings unless `AgentSpec`
   declares `BoundaryFactorization.MEAN_FIELD` with matching `Template`
   constraints (`core/ir.py:191–218`), naming the affected blocks and both
   remedies (one multi-block `JOINT` variable or explicit `MEAN_FIELD`).
   Validate serialized filter and plan together without silent migration.
   Verify two fair bits with identity dynamics (observe equality, omit the next
   reading, checkpoint/restore) predict agreement `1.0` under one `JOINT`
   carrier, `0.5` under explicit `MEAN_FIELD`, and reject an undeclared split,
   while preserving strictly disconnected components (including `32 × 4`).
2. `1.7a`: Discover learned categorical goal owners from
   `arena.goal_parameter_plans` in `RollingAgent` instead of `"Cc"`, preserving
   Fig. 5 stage-on-plan, `reset_episode` commit and pending checkpoints.
3. `2.8a`: Omit reading-history arrays when `move_steps=0` ($O(1)$ checkpoint
   bytes across 1,000+ ticks). Verify identical weights, resampling and PRNG
   use after importing legacy no-move checkpoints, and fail closed if
   `move_steps > 0` is requested without retained history.
4. `4.1`: Stabilize `hierarchy_kernel.py:19–46` cost accumulation against
   $O(T^2\epsilon)$ canceling-accumulator rounding drift across 4,096+ float32
   and float64 ticks (including all-zero and all-missing readings). Justify the
   `hierarchy_io.py` restore check against independent continuation and
   deliberate endpoint corruption across the 4,096-tick rollover boundary.
5. `6.1`: Centralize lossless `FactorAxisMap.permute` in `src/cffg/core/` across
   all built-in consumers (`gaussian_affine`, `noisy_max`, `additive_logit`,
   `gaussian_linear`, `matrix_cat`, `transition_mixture`), covering non-involutory
   3-cycles, repeated ports on self-transitions/equalities, $\Pi\Sigma\Pi^\top$
   covariance congruence, bound `DATA`, discrete labels, `Learnables` natural
   statistics and `AgentSpec` bindings. Verify forward invariance before inverse
   undo and across reload; fail closed atomically on unmapped custom factors.
6. Update `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md` to match.

## Design & Guardrails

- Change-path rows: **New IR field** / validation (`1.1a`, `6.1`), **Learnable
  or checkpoint feature** (`1.7a`, `2.8a`, `4.1`), and **Studio model editing
  and experiments** (`6.1`). Keep `FactorAxisMap.permute` strictly lossless and
  separate from lossy state-split/merge policies; overlapping discrete boundary
  clique storage (`1.1b`) is deferred.
- Duplicated execution surfaces: check `host/JIT` (`hierarchy_kernel.py`) and
  `current/legacy checkpoint` decoding (`2.8a`, `4.1`, `1.7a`, rejecting
  ambiguous legacy `1.1a` splits); `flooding/scheduled` and `single/vmap` are
  `N/A` for these schema, recurrence and editing repairs.

## Notes

**2026-12-16T06:13:58Z**

Implemented in b95b07e..df0ffb5. Reproduced agreement 1 vs 1/2 through a missed tick and restore. Both Fig. 5 owner names passed pending checkpoint tests. No-move particles imported validated legacy history then discarded it, with equivalent RNG, ancestry and constant storage at 1024 readings. All four 4096-tick drift failures now pass with centered transport and checkpointed rounding remainders. FactorAxisMap stages bijections before Studio publication, with tied arrays, learner state, label and DATA transforms. Noisy-max parent coordinates are reorderable, its ordinal output remains fixed. Focused 40 Studio/agent/codec/goal, 19 particle, 18 hierarchy and 2 slow rollover checks passed. Dashboard at df0ffb5 passed all 3735 in 643.55s, 43.55s over target. Fourteen new tests cost 14.249 aggregate worker seconds. Documentation, hygiene, dependency and diff checks passed.

**2026-12-18T03:15:06Z**

PR #312 review 7809079236. Reproduced all three plated failures on the reviewed base. Studio changed BFE from 2.475749 to 0.684981, a shared emission changed BFE from 1.625146 to 1.433134, and a separate plate DATA port raised KeyError. Integrated #311, brought the scoped address and Studio reader forward from cff-zndo (20954903), and staged complete permutations against canonical plate wiring (2d8683d3). Copies share a domain convention. Tied arrays move once, private arrays retain their values in that order, and host DATA, labels, plate metadata and both learning inventories follow. Accepted proposals use the same path. Unmapped readers and invalid compound edits fail atomically.

113 focused tests passed across plate permutations, Studio, plates, learning bundles and edit codec. The four-worker dashboard at 2d8683d3 passed all 3,750 selected tests in 654.938 s. The six regressions used 1.112 aggregate test seconds. The 600 s target remains open in cff-o339. The archived PCGym window took 24.306 s and the observed balanced fit took 20.162 s. No coverage changes. Saved ~/agent-share/cffg-pr312-review-2d8683d3-runtimes.json separately because merging generated history conflicts with #314. Ready for re-review in stack order.

**2026-12-18T03:49:53Z**

Integration gate on reviewed main through #312. At 234cb9d4 all 3,759 selected tests passed in 651.877 s, including simultaneous invalid DATA and clamp attribution. cff-o339 tracks the 600 s budget. PCGym took 23.767 s and registration took 21.123 s. The new regression took 0.343 s. No coverage removed.
