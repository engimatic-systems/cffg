---
id: cmw2-3up1
status: closed
deps: []
links: []
created: 2026-11-29T04:40:46Z
type: chore
priority: 1
assignee: coopwilliams
tags: [integration]
---
# Integrate the requested planning, inference and benchmark PRs on main


## Background in Plain English — WHY

Cooper requested the first 23 open pull requests in the merge wave after #197, #208 and #209 reached main. These branches were tested separately. The batch needs one combined check because several branches change the same execution paths.

## Outcomes / Acceptance Criteria — WHAT

1. Preserve each requested head and its dependencies on main, including the stopped-study decisions and their measurements.
2. Run the short suite on the combined source and verify ticket dependencies and the GitHub merge states.

## Methodological Suggestions — HOW

Use the Runtime numerical or status invariant and compilation change paths for conflict resolution. Check the sparse and ordinary ledgers, single and batched dispatch, exact and synchronous schedules, compiler lint and the interval engine readouts. Preserve the branch-specific measurements in their original commits. The integrated dashboard measures the combined tree.

## Future work

The separate rollout qualification remains paused in cmw2-jc7i. The frozen AXIOM campaign remains with cao-srin.

## Definitions

A pull request head identifies the reviewed revision. A merge commit preserves that revision in the history of the target branch.

## Notes

**2026-11-29T04:50:25Z**

Integrated all 23 requested heads in dependency order from main at 150e49b. The source at 44d81d8 passed 3,025 selected tests, with 17 warnings and zero failures. The four-worker dashboard and its runtime history record the combined run. The ledger, schedule and import checks passed 61 focused cases, and the interval public API passed 11 focused cases. The original stopped cff-g7rc ticket from #267 and rejected candidate receipt from #258 are byte-identical in the integrated tree. tk dep cycle passed.
