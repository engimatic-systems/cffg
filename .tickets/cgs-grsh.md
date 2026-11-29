---
id: cgs-grsh
status: in_progress
deps: []
links: [cff-gjjk, cml-hj19]
created: 2026-11-29T06:07:31Z
type: feature
priority: 2
assignee: coopwilliams
tags: [ergonomics, gfe, safety]
---
# Compile categorical goal utilities and audit their epistemic tradeoff


## Background in Plain English — WHY

Idea #02 in the limitations roadmap addresses S8. A modeler chooses how much better one outcome is than another. Today they must translate those preferences into a normalized categorical goal by hand. A small preference can trade off against the value of learning from an observation.

## Outcomes / Acceptance Criteria — WHAT

1.1 A JAX-free GoalSpec accepts utility vectors or ordered bands in nats and emits an ordinary normalized categorical probability blob. Adding a common constant preserves the result. Masked outcomes stay exactly zero.
1.2 Reject ambiguous dimensions, an empty supported set, invalid values and finite utilities that would lose support at the requested precision. Check sparse and singleton support, float32 and float64, and at least 1,024 outcomes.
2.1 Optional lint compares finite preferences on a substituted categorical observation with a one-observation information bound in nats. Distinguish hard zeros, learned parameters and unreachable outcomes where the available data permits. A spread describes the scale of possible differences, not an action-level guarantee.
2.2 The standalone and compile-time reports agree on the same values. Structural-only lint and ordinary compilation retain their current behavior. Exercise a real categorical goal through the native compiler.
3.1 A short README example lets an agent author, bind and audit a goal.

## Methodological Suggestions — HOW

Use shifted softmax for probability blobs, existing factor/blob declarations for transport, and the existing lint pass after successful compilation. Change-path index: new IR field and runtime numerical/status rows checked. This helper writes an existing probability representation; the diagnostic owns no inference terms. Host/JIT, flood/scheduled, single/batched execution and current/legacy checkpoints consume existing blobs. No new rule, schema, solver or checkpoint field is required.

## Future work

A Studio goal editor and evaluation on a particular control task can use the same authoring interface.

## Definitions

A nat is a unit of log probability. A utility difference of one nat gives preference odds of e to one. A hard mask assigns zero goal probability to a named outcome index. The epistemic term values information gained from a future observation.
