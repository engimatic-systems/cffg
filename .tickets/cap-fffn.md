---
id: cap-fffn
status: open
deps: [cap-toqt]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [time, wave15, learning]
---
# Commit two-rate transition statistics once at their declared boundaries

## Why / Capability

One journey may provide many motor observations but only one completed
route. Today's two-clock Hierarchy counts transitions without committing
the corresponding Learnables. Close that gap independently of child goals.

## Acceptance Criteria

- For a declared two-rate transition learner, use the realized action and
  joint regime/state statistics. Commit fast factors each eligible tick and
  slow factors once at period completion. Replanning has no learning effect.
- With a period of two and three fully observed moves, prove three fast
  commits, one slow commit and the correct pending partial period.
  Compare parameter posteriors and next predictions with explicit unrolling.
- Derive which statistics can be finalized immediately and which must wait
  for later evidence. Include a late cue that changes the earlier attribution.
  If filtering and smoothing differ, label the approximation and quantify it.
- Missing readings cannot create sensor counts. Account separately for
  modeled latent transitions. No slow prior may return as fresh evidence.
- Try zero support, all missing, f32/f64, 10–100× longer periods and failure
  during the last step. Checkpoint halfway and retry. Require identical
  counts, next beliefs, signed ledger and truthful failure category.

## Design & Guardrails

- Extend D16, Hierarchy and Learnables. Preserve joint boundary ownership.
  cff-03s5 owns coupling to goals and the single Template integration proof.
- Architecture rows Learnable or checkpoint feature and Runtime numerical
  or status invariant. Exercise host/JIT and current/legacy checkpoints,
  flooding/scheduled on the unrolled reference. Single/vmap N/A for the
  host Hierarchy. Do not imply Colony support from this test.
