---
id: cmw34-tpsa
status: closed
deps: []
links: [cmw34-mxyy]
created: 2026-11-29T04:55:13Z
type: chore
priority: 1
assignee: coopwilliams
tags: [integration]
---
# Integrate the AXIOM, planning, structure, plate, tree, rollout and Studio review stacks


## Background in Plain English — WHY

Cooper selected the remaining AXIOM, planning, structure-learning, plate, recurrence-tree, rollout and Studio branches for integration. Several independently reviewed branches change the compiler, execution interfaces and drawing code. The combined library must retain those behaviors and the recorded decisions about which work has stopped.

## Outcomes / Acceptance Criteria — WHAT

1. Land every requested original PR head on main and verify its merge status.
2. Preserve tree topology and parameter ownership when lowering compact plates. Check the public planning modes, signed energy accounting, model serialization, agent restarts and combined schedule/label rendering.
3. Keep cpgh-81gw closed. Preserve the local solver success, the stopped rollout ticket and the open qualification blocking cff-ahps and cff-t2g3.
4. Record focused integration checks and the combined short-suite result.

## Methodological Suggestions — HOW

Use the architecture change paths for model structure and compiler lowering, learning and checkpoint restoration, runtime numerics, and visualization. Compare compact and expanded declarations, eager and compiled operation, and single and batched execution where the incoming branches meet. Preserve each original PR head as an ancestor. Use the integrated runtime history from main as the baseline for the combined gate.

## Future work

The paused rollout qualification remains with cmw2-jc7i. The AXIOM evaluation remains paused in cao-srin.

## Definitions

A PR head is the reviewed revision of a branch. Recurrence owners identify which transition gates share learned parameters.

## Notes

**2026-11-29T05:21:55Z**

At 5d08e76 the first combined suite had 3406 passes and one failing published compiler record assertion in 607.373 seconds. ExteriorPort is now an immutable compiled record and compiler compatibility export. The compiler/compact/recurrence focus passed 103 checks. Interval Studio import, editing and export passed focused checks; outstanding worker support is cmw34-mxyy. The earlier failure remains in the runtime history.

**2026-11-29T05:32:19Z**

Corrective integrated short suite at 9929139 passed all 3,409 selected tests with four workers, zero failures and 18 warnings. Dashboard wall was 587.936 seconds. All 44 original heads are ancestors, and the 73 tickets closed by the constituent PR diffs remain closed. cpgh-81gw, cff-5edo and clr-xtni retain their selected PR ticket bytes. cmw2-jc7i remains open on both downstream dependency lists. tk dep cycle and cumulative git diff --check passed. Nested plate fixed/shared/partial recurrence, bundle continuation, scope/codec replay, actual H4097 paired planning, overlay/caption geometry and public Studio interval edit/export have focused evidence. cmw34-mxyy owns interval worker execution.
