---
id: cgfr-i6rv
status: closed
deps: [cgfs-11ol]
links: []
created: 2026-12-02T20:01:27Z
type: task
priority: 2
assignee: coopwilliams
---
# Check when a 99% success requirement can be met


## Background in Plain English — WHY

A model builder set a 99:1 preference for success. The reported probability of success was 73.68% when sampling an action. Cooper wants to know why and how to tell whether an execution policy can meet a required success rate.

## Outcomes / Acceptance Criteria — WHAT

1. Reproduce the recorded one-step result and independently establish the largest possible success probability for its action table.
2. Demonstrate how a minimum success probability changes the chosen policy on a feasible case, and report an infeasible one explicitly.
3. Quantify the effect of genuinely independent retries, with an explicit event, stopping rule and horizon. Show a case where retrying gives no benefit.
4. Publish the worked examples with reproducible evidence alongside the goal-formulation report.

## Methodological Suggestions — HOW

Use the architecture change-path index for runtime numerical invariants. Read the native action distribution through the public Engine. An exact calculation over a small known action table can check it independently. Host/JIT, batched execution, serialization and learned parameters receive no library changes. Retain the original evidence and expose any changed assumptions.

## Future work

A general chance-constrained planner would need its own design and qualification. This experiment covers known binary action models.

## Definitions

A preference supplies relative weights for outcomes. A chance constraint sets a minimum modeled probability for a stated event under the policy that will actually run.

## Notes

**2026-12-02T20:03:47Z**

The 99:1 native solve matches all archived fields. One attempt gives 73.6805% success under action sampling and at most 80% for any policy. A minimum of 99% is infeasible. A feasible 75% minimum is attained with better-action probability 11/12. Under perfect control, 99:1 produces 90.8675% with equal habits; the constrained optimum gives 99%, independently reproduced by native calibrated 9801:1 odds in that special case. Independent retries with the better action cross 99% on attempt three; a persistent common failure holds the ceiling at 80%. Ran uv run --frozen python tools/goal_success_requirement.py twice and compared JSON byte-for-byte, checked original native fields, lint/format, hosted hashes, numerical annotations, playback controls and the new evidence link at desktop and mobile widths. Scope is an isolated diagnostic and report supplement. Runtime code, shared dependencies, test selection and grading are unchanged. The explicit minimum check is an experimental binary calculation.
