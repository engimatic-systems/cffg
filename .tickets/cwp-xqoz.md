---
id: cwp-xqoz
status: closed
deps: []
links: [cwp-svr4, cwp-n1q8]
created: 2026-12-23T20:46:42Z
type: task
priority: 1
assignee: coopwilliams
tags: [planning, wave4]
---
# Trace model-building and decision experiments from Wave 2 through Wave 4

## Why / Capability

Connect the engineering waves to verifiable graph experiments while keeping experimental policies downstream.

## Design & Guardrails

Roadmap and tickets only. Architecture index and all four duplicate surfaces N/A at planning level.

## Acceptance Criteria

Explain the handoffs, remove false blockers, scope the major tasks, and verify ticket trees, links and documentation.

## Notes

**2026-12-23T21:17:36Z**

Checked tk ready, tk blocked and tk dep tree --full for each gate.
Prerequisite --> dependent. * ready. Brackets require every member.
See cwp-svr4 for the learning, duration and memory branches of Wave 1.5.

    *cap-toqt --> cap-ttwq
    [*cwp-184a, cap-ttwq] --> cwp-ploz
    *cap-sflr --> cap-uqt0
    [*cwp-zxso, *cff-m3xj, *cwp-wdcz, *cwp-a33l,
     cap-uqt0, cwp-ploz] --> cwp-8nyk (Wave 2)
    [*cff-6lri, *cpi-wew1] --> cwp-jms4
    [*cff-6lri, *cwp-tw3w] --> cwp-cplw
    [cwp-jms4, cwp-cplw, *cff-mmgo] --> cff-wgf9 (Wave 3)
    [*cff-16sy, cff-7i74, cff-03s5] --> cwp-t43s
    *cdr-x1ei --> cff-cupz
    [cff-cupz, *cwp-tw3w] --> cwp-rvvz
    *cwp-zxso --> cwp-amj9
    [cap-ttwq, *cpr-k1ou, *cff-sq28] --> cff-464o
    [cff-464o, *cwp-zxso, *cff-m3xj] --> cwp-mm2t
    *cwp-184a --> cwp-d5o8
    [cap-uqt0, cwp-ploz] --> cwp-c3cs
    [cwp-t43s, cwp-rvvz, cwp-amj9, cwp-mm2t,
     cwp-d5o8, cwp-c3cs] --> cff-4ya5 (first Wave 4 proof)

Start time, delayed credit and topology in parallel. Four other model
proofs can progress independently. See docs/ROADMAP.md. Aelfrice 4d173ee
demonstrates action coupling, projection error and missing attribution.
Keep simulator results and all consumer dependencies outside these gates.
Documentation and tickets only. check_docs, hygiene and readme (8 tests),
tk dep cycle, local link and graph audit and git diff --check passed.
