---
id: cwp-n9sk
status: closed
deps: []
links: [cwp-01m5, cwp-hwlm]
created: 2026-12-25T15:59:00Z
type: task
priority: 1
assignee: coopwilliams
tags: [roadmap, comparison, review]
---
# Clarify comparison holds across worktrees and protect model qualifications

## Why / Capability

A local ready queue cannot clear a failed experiment while another worktree is
still holding for Cooper.

## Acceptance Criteria

- Specify authoritative queues, any active hold and closed ticket history.
  Keep the workbench and standalone model proofs independent of applications.
- Address material objections in the comparison review. Check dependency paths
  and documentation before recirculating clean revisions for sign-off.

## Design & Guardrails

- Roadmap and ticket policy only. Architecture index N/A. Host/JIT,
  flooding/scheduled, single/vmap and archive execution N/A. Keep competition
  code and application claims downstream.

## Notes

**2026-12-25T16:03:17Z**

Selected prerequisites --> dependents from tk ready, tk blocked and
tk dep tree --full. Plus joins inputs. Dots stand for other prerequisites.

cap-hn8q (ready) --> cap-wy3h --> cap-zgem --> cap-a5vd (if approved)
cap-toqt (ready) --> cwp-723z + ... --> cap-d9ci
cwp-184a (ready) --> cwp-ploz + ... --> cap-d9ci
cwp-ploz + cap-uqt0 --> cwp-c3cs + ... --> cff-4ya5

Release public reference cases and the prototype independently. Separate
Aelfrice aw-vs7q owns scored evidence for cap-wy3h. One-sided holds in
either live store stop both projects. Tested that behavior with temporary
tickets from a stale checkout. Documentation, hygiene and README tests (8),
cycle, path and diff checks passed. Send the frozen pair for another round.
The live queues will be initialized before the first experiment.
