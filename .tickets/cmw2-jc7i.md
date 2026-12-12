---
id: cmw2-jc7i
status: closed
deps: [cff-5edo]
links: []
created: 2026-11-29T04:38:08Z
type: task
priority: 3
assignee: coopwilliams
tags: [planning, deferred]
---
# Qualify long-horizon rollout behavior and warm-start cost before downstream acceptance

## Background in Plain English — WHY

Cooper stopped the Hallway rollout study after one 20-step pair took 30.1191 seconds from scratch and 20.5272 seconds when reusing the previous plan. The second pair reached the 115-second limit. The local solver fix in #264 qualified a first decision at horizon 25. The warm-start and long-run evidence required by the factor-library roadmap and the glucose benchmark is still outstanding. This open ticket preserves that dependency while the study is paused.

## Outcomes / Acceptance Criteria — WHAT

1. Record the disposition of the outstanding rollout criteria listed in cff-5edo at #249, including the scheduling, cache lifecycle, numerical and action-equivalence checks. Any change to a downstream requirement requires Cooper’s explicit decision and an update to that requirement.
2. For the existing speed claim, show a median speedup of at least 3× across at least 100 matched steady-state decisions at horizon 20 with identical convergence and action checks.
3. For the existing behavior and storage claims, report the required paired horizon-20/25 comparison and bounded storage over 10,000 decisions under the original criteria.

## Methodological Suggestions — HOW

Use the Runtime numerical or status invariant change path if the investigation resumes. Reuse the archived measurements and status definitions. Cooper’s decision in #249 paused further runs.

## Future work

Prerequisite --> dependent

    cmw2-jc7i --> cff-ahps (factor-library rollout acceptance)
              +-> cff-t2g3 (eight-hour glucose control benchmark)

The glucose benchmark owns its controller evaluation. The original rollout ticket retains the measured timing and stop decision.

## Notes

**2026-12-12T04:25:39Z**

Closed as not-doing per Cooper: retiring the synthetic Hallway 3x warm-start / 10,000-decision gate; future Hallway or long-horizon planning work will be scoped directly when needed.
