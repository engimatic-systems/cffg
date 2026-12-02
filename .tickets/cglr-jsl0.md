---
id: cglr-jsl0
status: closed
deps: []
links: [cgs-grsh, cgfs-qdj0]
created: 2026-12-01T18:20:58Z
type: task
priority: 2
assignee: coopwilliams
tags: [design, goals, agent]
---
# Review the goal language for observations, penalties and temporal progress

## Background in Plain English — WHY

A model author can already build a categorical goal prior from utilities. Cooper wants to review a common notation for targets, hard support, penalties and progress over time before choosing an implementation. A goal that can be checked from observations may require additional inference machinery to influence a plan.

## Outcomes / Acceptance Criteria — WHAT

1.1 Every proposed operation has a code example and a short explanation.
1.2 The reference defines units, boundaries, missing data, timing, composition and penalty accounting.
1.3 Composed examples distinguish planned progress from real fulfillment.
1.4 Each family-specific example identifies its inference requirements. Deferred requests have one classification rule.
2.1 Cooper can review the syntax in its own PR based on the categorical authoring change.

## Methodological Suggestions — HOW

Use a single review note under docs/todo-notes. Check examples against the stated signatures, goal types and existing factor owners. Architecture change-path rows for IR, rule families, runtime state and checkpointing describe possible implementation surfaces. This proposal changes none of them. Host/JIT, flood/scheduled, single/batched and checkpoint migrations are N/A for this documentation change.

## Future work

Record Cooper's review decision here. On approval, split the accepted syntax into implementation tickets, move shipped contracts to the README and remove the corresponding future-work note when the work lands.

## Definitions

A region is a set of acceptable values. A nat measures a log-weight difference. A monitor summarizes evidence from a sequence of real observations. A lowering translates a declaration into graph variables and factors.

## Notes

**2026-12-01T18:26:47Z**

Review draft: docs/todo-notes/goal-language.md. Checked the signatures and keyword forms in 38 reference snippets, parsed all six Python blocks, verified local link targets and checked the worked penalty arithmetic. All 31 proposed methods have reference examples. Reviewed the current discrete, Gaussian, hybrid, interval, nonlinear and exponential-family ownership boundaries against source. The checked examples use proposed syntax; no runtime was implemented or tested. Awaiting Cooper’s syntax review before implementation.

**2026-12-02T05:06:19Z**

Revised the proposal to use receiver-specific fluent methods and one terminal over= argument. Window summaries define numeric domains before scoring; per_window scores the resulting rule. Boolean timing methods apply the retained two-valued rule once. The four-reading example shows four nats from per-tick scoring versus two for the episode. Checked all documented operations on syntax-only receivers, including wrong receiver, missing window and repeated timing controls. Rechecked local links, examples, dependency cycles and diff. Awaiting design review.

**2026-12-02T06:24:13Z**

Revised the design in response to the five review threads on #279. One fluent surface reuses the categorical probability compiler. Declared observations, actions and hidden states bind by role. A custom factored world model exposes decision, carry and named DATA interfaces. The adapter wires simultaneous planning goals, filters optional feedback together and checkpoints progress. The worked diagnostic example uses 16 sensor ports and 18 named goals. V1 uses episode and fixed step windows. Existing build_rollout calls are supported. Validation covers the syntax examples, local links, objective arithmetic and the categorical backend controls in float32/64. The proposed rolling contract is a design awaiting review and implementation.

**2026-12-02T18:26:47Z**

Final design review addressed. A whole-domain allow() expresses a flat sensor preference. Open singly owned outputs can infer their GFE generator; explicit owners are checked against native topology. The diagnostic example uses uniform binary noise for unqueried ports, plus utilities +2 for correct, -6 for wrong and zero for pending. The reviewer-supplied native Engine fixture (SHA-256 aade2e7a4f9ba1c84fbc121ef947f4b03efc447c4d0a39474ea55690283d1416) converged on all four CPU/x64 cases. On the one-step 16-noise-sensor control, one ask/commit odds ratio rose from .088 to .375 with a disjoint unavailable label. In the separate two-step, two-sensor model, the informative question was first MAP at 50:50 and the likely verdict at 99:1. Added future shared-emission acceptance checks for zero Dirichlet and MNIW increments from masked sources, both sources observed, and neither observed. The design review is complete; rolling adapter implementation remains future work.
