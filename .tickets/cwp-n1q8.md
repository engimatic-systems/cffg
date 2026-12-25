---
id: cwp-n1q8
status: closed
deps: []
links: [cwp-xqoz, cwp-01m5]
created: 2026-12-24T18:46:28Z
type: task
priority: 1
assignee: coopwilliams
tags: [planning, wave4]
---
# Close the hybrid, timing and spatial gaps in the Wave 4 plan

## Why / Capability

Close the implementation gaps found by reviewing the Wave 1.5–4 dependency
trees against the public workbench and the separate experiment plan.

## Acceptance Criteria

- Name the exact shared-context implementation and integrated proof, the
  single tick and checkpoint owner, the spatial operations and the intended
  first stable writer.
- Record mathematical controls for delayed signals, entropy ownership and
  selection bias. Validate the revised ticket links, scope, runnable roots and
  docs.

## Design & Guardrails

- Planning only. No package changes. Architecture and duplicated execution
  surfaces N/A here. Each implementation ticket owns its runtime requirements.

## Notes

**2026-12-24T18:50:21Z**

Reviewed the revised gates with tk ready, tk blocked and tk dep tree --full.
Prerequisite --> dependent. * ready. Brackets require all open inputs.
These paths update the fuller trees in cwp-svr4 and cwp-xqoz.

    *cap-toqt --> cwp-723z
    [cff-7i74, cff-03s5, cwp-ploz, cwp-723z] --> cap-d9ci
    *cwp-029k --> cwp-b6s3
    [cwp-b6s3, cff-03s5, cff-toie] --> cwp-rvqi
    [cap-d9ci, *cff-831g, cwp-h6o0, cwp-rvqi, cwp-f4cu] --> cwp-vsda
    [*cff-6lri, *cwp-tw3w] --> cwp-cplw
    *cwp-zxso --> cff-vwy9 | cwp-amj9 (parallel)
    [cff-wu6k, cff-qmx7, cff-vwy9, *cff-yzap, cwp-wuza,
     cwp-amj9, *cwp-pw1u] --> cff-gftu
    *cwp-uv2x (independent)
    [cff-r864, cap-d9ci, cwp-8nyk, *cff-831g, *cff-sq28] --> cff-1xig

Start the public failure reference alongside the clock, credit and
topology roots. Bounded conditioning precedes hybrid coupling. The
first stable writer still sets the archive floor. The ordinary posterior,
planning objective and a downstream mission each need their own proof.
Documentation and ticket checks cover this plan. No engine was changed.
