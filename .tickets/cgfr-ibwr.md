---
id: cgfr-ibwr
status: closed
deps: [cgfr-i6rv]
links: []
created: 2026-12-02T23:40:29Z
type: task
priority: 2
assignee: coopwilliams
---
# Show what the agent preferred, believed, executed, and observed

## Background in Plain English — WHY

A 99% preference weight for success can be read as a prediction about the world. Cooper supplied two deterministic runs where the successful action changes sides. They let readers see what the planner believes and what happens when the agent takes its most likely action.

## Outcomes / Acceptance Criteria — WHAT

1. Open the report on both perfect-control runs and make their action beliefs and observed outcomes inspectable.
2. Distinguish normalized goal weights, variational action beliefs, execution rules and predicted or observed outcomes in all replay views.
3. Independently replay the native witness and verify that the earlier evidence and its provenance remain intact.
4. Verify desktop and mobile controls and the hosted files at the existing report URL.

## Methodological Suggestions — HOW

Use the architecture index for runtime numerical invariants as the reference for native readout semantics. This change covers the isolated report, its evidence and its reproduction check. Host/JIT, batching, model serialization and solver code are outside the change.

## Future work

No further changes are identified for this report follow-up.

## Definitions

A preference weight expresses how desirable an outcome is. A variational action belief is the distribution over actions returned by planning. Mode execution always takes the action with greatest belief.


## Notes

**2026-12-02T23:45:35Z**

The native float64 replay gave q(working action)=0.908674751 for both mappings, matching the original two q vectors and the analytic square-root odds. Each deterministic mode was applied and returned success. Run uv run --frozen python tools/goal_perfect_control_check.py. The report opens on these executions and gives separate preference, belief, execution and outcome fields on all 20 frames. Chromium passed all seven views at 1280×900 and 390×844, offline and on localhost:8080, including links, numerical comparisons, desktop/mobile widths, keyboard, seek, forward/back and play/pause/end. The six hosted report/evidence/provenance files match the checkout byte-for-byte. The three earlier evidence files match a34f9a3; report-provenance.json retains the prior report digest and the original witness names its measured runtime revision. Ruff format/check, git diff --check and tk dep cycle pass. Isolated report, evidence and standalone reproduction check only; no runtime, dependency, suite selection, or grading changes. No full suite or dashboard run.
