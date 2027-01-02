---
id: cw-4hyk
status: closed
deps: [cap-sflr]
links: []
created: 2026-12-30T18:48:26Z
type: bug
priority: 2
assignee: coopwilliams
---
# Recover the active rolling objective at a timed hybrid goal boundary

A named Gaussian goal active at step two lowers correctly. The automatic planning path reports BFE on all three steps though the middle solve uses GFE. Restoring a pending second-step proposal on an initially inactive layout repeats the stale label. Predict solver restrictions for the upcoming layout instead of the previous solve.

## Design

Pre-code check — Runtime numerical or status invariant and Learnable or checkpoint feature. Share Engine.plan objective tags, stage restored layouts before interpreting pending metadata and retain the v7 BP solver label. Reuse RollingGoals future-slice checks to detect unsupported exact/paired requests before execution. Avoid schema changes for existing named checkpoints. No kernel, flood or batched code changes.

## Acceptance Criteria

Reproduce BFE→GFE→BFE in f32 or f64 with one serialized model. Require the same objective after restoring each pending decision, preserve command, dispatch, score and support. Keep existing fallback and version checks.


## Notes

**2026-12-30T18:51:50Z**

Active Engine objective drives each decision. A pending restore now stages the goal cursor and horizon before checking its solver and objective, preserving the v7 algorithm tag. Verified both activation orders including fresh-agent reloads at every step. All 10 rolling sensing tests passed with slow cases enabled.
