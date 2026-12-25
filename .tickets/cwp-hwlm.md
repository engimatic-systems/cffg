---
id: cwp-hwlm
status: closed
deps: []
links: [cwp-n9sk]
created: 2026-12-25T16:12:57Z
type: task
priority: 1
assignee: coopwilliams
tags: [roadmap, comparison, review]
---
# Distinguish first setup from failed access to the live comparison queues

## Why / Capability

A new project needs to prepare its first experiment. Another checkout must
never mistake a sandbox restriction or a lost ticket store for a new project.

## Acceptance Criteria

- Allow foundations before first setup on a verified coordinator. Require
  matching registrations before any experiment or builder launch. Ensure both
  projects read the live queues for every ticket.
- Test a new coordinator, partial initialization, inaccessible and
  inconsistent queues, missing or closed registrations, active and closed
  holds and a stale checkout. Check both plans and resubmit immutable
  revisions for review.

## Design & Guardrails

- No live registration, activation or experiment. Use disposable ticket
  stores. An actual miss stays with Cooper until explicit release.
- Planning only. Architecture index and host/JIT, flooding/scheduled,
  single/vmap and checkpoint execution surfaces N/A.

## Notes

**2026-12-25T16:14:57Z**

Selected prerequisites --> dependents from tk ready, tk blocked and
tk dep tree --full. Plus joins parallel paths. Holds override readiness.

cap-hn8q (ready) --> cap-wy3h --> cap-zgem --> cap-a5vd (conditional)
cap-toqt (ready) --> cwp-723z + cff-7i74 + cff-03s5 + cwp-ploz --> cap-d9ci
cwp-184a (ready) --> cwp-ploz + cap-uqt0 --> cwp-c3cs
cwp-c3cs + cwp-amj9 + cwp-t43s + cwp-mm2t + cwp-rvvz + cwp-d5o8 --> cff-4ya5

Only confirmed pre-setup allows foundation work without stores. All actual
study jobs require paired live registration. No branch or host fallback.
The documented shell ran against disposable tk records on a stale tree.
36 cases passed, including partial setup, access denial, mismatched and
expired IDs, one-sided, overlapping and in-progress holds. No live stores
or results created. Also passed cycle, diff and path checks plus
check_docs.py and eight hygiene and README tests. Recirculate both
clean heads. Record approval outside the worktrees.
