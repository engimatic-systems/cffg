---
id: cgfs-11ol
status: closed
deps: [cgfs-qdj0]
links: []
created: 2026-12-02T18:42:33Z
type: task
priority: 1
assignee: coopwilliams
---
# Watch native agents plan and learn from feedback under different goal formulations

## Background in Plain English — WHY

Cooper wants to see actual small inference runs before deciding on large benchmarks. A probability assigned to a desired outcome can differ from the physical chance of reaching it. The model of an unasked question can itself influence the next action.

## Outcomes / Acceptance Criteria — WHAT

1.1 Record complete, reproducible native outcomes and labeled comparison settings. Include a real simulated action, a reading, a belief update and a replan. Check a simple case independently.
2.1 Give Gemini Carbon the measured data to author an offline HTML report. Include play/pause, scan controls, annotations and short practical takeaways. Verify displayed values and controls on desktop and mobile.
3.1 Identify what failed, what was measured, the applicable population, and which questions remain open. Keep the experiment evidence separate from the public library change.

## Methodological Suggestions — HOW

Architecture change path: model experiments use the public compiler/Engine and preserve status and numerical support. Engine host/JIT and checkpoint formats are unchanged. Record seeds, selected vs applied actions, marginal action probabilities and free energy where available.

## Future work

Large confirmatory benchmarks require a separate decision after Cooper inspects this report.

## Definitions

A counterfactual is a separately solved comparison. An episode is a sequence in which the selected action is applied and its obtained reading informs the next decision.

## Notes

**2026-12-02T19:13:32Z**

Measured exploratory controls at 50f3598 using production source 2ea7a89. All 12 diagnostic checks passed. One seeded simulator episode applied a question, returned signal zero, filtered, then replanned and committed correctly. Independent binary GFE probability errors were at most 2.67e-11 with calibrated native energies agreeing within 1e-8 nats. Gemini 4 Carbon using agy authored the scientific report, frame annotations and visual presentation. Codex reviewed the numbers, finished playback integration and edited the interpretation. Verified all 18 frames in six views on desktop 1280 and mobile 390, forward/back, range seek, keyboard and play/pause/terminal playback. Hosted and offline copies match the measured artifacts. The report lives in notes/goal-formulation and agent-share/cffg-goal-formulation/index.html. The separate driver and static artifacts have no runtime, schema, discovery or pass/fail role in CFFG; both evidence producers, independent oracles and browser behavior are their focused qualification.
