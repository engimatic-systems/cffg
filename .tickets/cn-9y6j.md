---
id: cn-9y6j
status: closed
deps: []
links: []
created: 2026-12-23T06:24:05Z
type: epic
priority: 2
assignee: coopwilliams
tags: [noumenal]
---
# Evaluate recognition, belief retention and mixed action search downstream

Find out which abilities an application can gain without changing CFFG. Measure decision quality as well as inference error.

## Design

North Star Scope Firewall. Application code in top-level experiments only. No edits to the installed library. Each stage publishes repeatable measurements, interpretation and limits.

## Acceptance Criteria

Five reviewable stages, a report with state and action diagrams and a zipper review. Leave merging to Cooper.


## Notes

**2026-12-23T06:24:56Z**

Dependency direction prerequisite --> dependent
cn-weqe --> cn-1qob + cn-p78z (independent) --> cn-8msd --> cn-j6l5.
Code order A then C for stacked review. tk ready, blocked and dep tree --full checked.
Reference tasks? Boat uses previous current to move, Rover scores scheduler snapshots, Robot learns from applied overrides. Sources switching_filter.py:72, survey_scheduler.py:113, examples/adaptive_robot.py:14. High confidence.

**2026-12-23T06:40:32Z**

Stack #350 through #353 staged. The final study combines calibrated camera evidence, mode-preserving banks and bounded gate selection. No installed source changes. Review and final validation pending.

**2026-12-23T07:03:05Z**

Completed bb noumenal-five with cffg-2/g-noumenal. LGTM on #350, #351, #352, #353 and #355, no rereviews. Supersedes stopped noumenal-trials (incorrect final number, no review on #354). Human merge pending. No changes under src/cffg. Promotion only drafted for bounded rolling history. If generalized, check near-symmetry before Gaussian inversion, use log-domain scoring for extreme logits and far-tail quadrature, and retain the route-index convention. Report and underlying measurements are in ~/agent-share/noumenal-trials/.
