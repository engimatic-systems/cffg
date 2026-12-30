---
id: cwp-8y50
status: closed
deps: []
links: []
created: 2026-12-26T05:57:03Z
type: task
priority: 1
assignee: coopwilliams
tags: [roadmap, time, review]
---
# Map time terms to calls and scope segmentation, scheduling and region recall

## Why / Capability

A modeler needs to say what advanced and which evidence changed a schedule or
recall decision. Record the design before any engine work.

## Acceptance Criteria

- Publish a time-only lookup with short headwords, code anchors, planned terms
  and real overloads. Make one possible ambiguity easy to flag while working a
  ticket.
- Scope inferred boundaries on supplied processes, contextual scheduling and
  dynamic residency that work apart and together. Keep execution and modeled
  time distinct.
- Write the accounting derivation and its failure cases. Map the work into the
  existing waves and check dependencies. No new module, feature claim or
  experiment.

## Design & Guardrails

- Architecture change-path row and duplicated execution surfaces are N/A for
  this planning change. Future runtime work names its own rows and surfaces.
  Keep the LLM and domain policy downstream.

## Notes

**2026-12-26T06:10:16Z**

Published the time lookup and D25. Begin with the ledger and clock roots.
How many steps? Code review of models/rollout.py and models/kalman.py
confirms transitions vs states at high confidence. See the lookup for
counter origins and overloads. No feature, trial or performance claim.

Prerequisite --> dependent. * means ready. Omit completed work.

    cap-toqt* --> cap-ttwq --> cap-t93p
    cap-toqt* + cwp-sn63* --> cap-fffn --> cwp-9w2u
    cap-fffn + cap-t93p --> cff-7i74 --> cwp-7sud --> cwp-wgcm
    cap-ttwq + cwp-184a* --> cwp-ploz
    cwp-ploz + cff-7i74 --> cwp-xbdp
    cap-ttwq + cff-sq28* + cpr-k1ou* --> cff-464o
    cff-464o + cff-m3xj* + cwp-zxso* --> cwp-mm2t
    cap-sflr* --> cap-uqt0
    cwp-mm2t + cap-uqt0 + cwp-v9kp* --> cwp-1kt5
    cwp-1kt5 + cwp-xbdp + cwp-9w2u --> cwp-la1v (Wave 4)

The long fixed-rate cff-4ya5 proof and the short cwp-la1v proof are
parallel. Aelfrice qualifies each claim on its installed pin.
