---
id: cwp-01m5
status: closed
deps: []
links: [cwp-n1q8, cwp-n9sk]
created: 2026-12-25T15:34:40Z
type: task
priority: 1
assignee: coopwilliams
tags: [roadmap, review, comparison]
---
# Require independent tool comparisons and Cooper’s review before resuming after a miss

## Why / Capability

Keep model qualification independent while every experiment compares CFFG
against three serious alternatives and development pauses when the evidence
falls short.

## Acceptance Criteria

- Cover decision experiments, synthetic cases and the parked benchmark. Retain
  mathematical checks, current priorities and local dependency trees.
- Make the pause discoverable to both projects. Name who reassesses and what
  evidence is needed. Keep builders and scoring outside the wheel.
- Prepare the pair for Carbon and Neon. Verify ticket reachability,
  documentation and hygiene. Record sign-off separately by revision.

## Design & Guardrails

- Planning only. No new public behavior, mathematical rule or runner.
  Architecture change-path index N/A. Host/JIT, flooding/scheduled,
  single/vmap and archive surfaces N/A.
- Cooper owns the North Star. Leave model proofs and old receipts intact.

## Notes

**2026-12-25T15:42:13Z**

Prerequisite --> dependent. Selected paths from tk dep tree --full,
tk ready and tk blocked. Plus joins prerequisites, ellipses omit paths.

cap-hn8q (ready) --> cap-wy3h --> cap-zgem --> cap-a5vd (conditional)
cap-toqt (ready) --> cwp-723z + cff-7i74 + cff-03s5 + cwp-ploz --> cap-d9ci
cwp-029k (ready) --> cwp-b6s3 + cff-03s5 + cff-toie --> cwp-rvqi
cap-d9ci + cwp-rvqi + cff-831g + cwp-h6o0 + cwp-f4cu --> cwp-vsda
cwp-zxso (ready) --> cwp-amj9 + ... --> cff-4ya5

New rule in AGENTS and ROADMAP. Run the tool study downstream with
published cap-hn8q inputs, cite its decisions separately from the bank
ablation. All experiments require four independent agents. A miss stops
both queues for Cooper. Exact proofs remain runnable independently.
Simglucose stays parked. No engine changes. Docs, eight hygiene and
README tests, dependency checks and diff passed. Submit clean heads to
the blackboard. No comparison has been run or signed off by closing this
planning ticket.
