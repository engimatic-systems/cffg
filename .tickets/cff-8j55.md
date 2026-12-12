---
id: cff-8j55
status: closed
deps: []
links: []
created: 2026-12-12T04:25:24Z
type: chore
priority: 1
assignee: coopwilliams
tags: [roadmap, docs]
---
# Rewrite extant open tickets to concise standard and close retired epics

## Why / Capability

Brings all remaining open tickets onto the concise (~30–60 line) human-reviewable ticket standard established in `cff-637f`, resolves completed/retired epics (`cff-xa6z`, `cmw2-jc7i`, `cff-ahps`, `cao-srin`, `car-zieb`), splits the simglucose harness from controller development (`cff-cr8s` -> `cff-t2g3` under `cff-21ta`) with strict basal-only enforcement, resets `cff-1xig` to a clean first-stable-release fixture gate, and tightens generality guardrails on `cmw34-mxyy`, `cpi-l6nv`, and `cpi-wew1`.

## Acceptance Criteria

1. Completed and paused/retired tickets (`cff-xa6z`, `cmw2-jc7i`, `cff-ahps`, `cao-srin`, `car-zieb`) are closed with clear closeout notes and scrubbed of boilerplate glossaries/wiggle scans.
2. All 7 remaining open tickets (`cff-cr8s`, `cff-t2g3`, `cff-21ta`, `cff-1xig`, `cmw34-mxyy`, `cpi-l6nv`, `cpi-wew1`) follow the concise `AGENTS.md` standard (~30–60 lines, clear real-workflow outcomes, generality guardrails, and architecture change-path checks) with `docs/todo-notes/glucose-cffg-agent.md` aligned on basal-only actions.
3. `tk dep cycle`, `tests/test_hygiene.py`, and `git diff --check` pass cleanly.

## Design & Guardrails

- Architecture change-path row & duplicated execution surfaces: ticket- and todo-note-only roadmap refinement (`N/A` across `host/JIT`, `flooding/scheduled`, `single-instance/vmap`, and `current/legacy checkpoint`).

## Notes

**2026-12-12T04:28:00Z**

Roadmap dependency summary across all remaining active tickets:

```text
Legend: prerequisite --> dependent

[ ] cff-cr8s: 8h adult+adolescent unannounced-meal harness (ready, parked)
      |
      +--> [ ] cff-t2g3: modular basal-only continual-learning CFFG controller
                 |
                 +--> [ ] cff-21ta: simglucose TIR benchmark epic

[ ] cff-1xig: pin immutable .cffgz golden fixtures at first stable release (ready, release-gated)
[ ] cmw34-mxyy: Studio interval-forest interactive runs & profiling (ready)
[ ] cpi-l6nv: coupled parent beliefs / explaining-away tilt in additive_logit (ready)
[ ] cpi-wew1: contingent policy search directly on factored templates (ready)
```
