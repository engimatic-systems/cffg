---
id: cap-sha1
status: closed
deps: []
links: []
created: 2026-12-23T20:09:25Z
type: task
priority: 1
assignee: coopwilliams
tags: [roadmap, aelfrice]
---
# Stage temporal and hybrid foundations and define Aelfrice ownership

Draft local roadmap changes at Cooper’s request. Put the written rationale ahead of the tickets. Keep installed code and the owner-authored North Star unchanged.

## Design

Roadmap and ticket metadata only. Architecture change-path and runtime surfaces N/A. The companion decision memo lives on Aelfrice’s planning branch.

## Acceptance Criteria

Record the dependency tree from tk, existing and proposed ownership, proof gates, priorities and unresolved decisions. Check documentation, ticket dependencies and diff.


## Notes

**2026-12-23T20:14:50Z**

Proposed local plan. Checked with tk dep tree --full on cap-d9ci,
cap-wy3h and cap-uqt0, then tk ready and tk blocked. Only open work
shown. Prerequisite --> dependent. Repeated edges elided, tk governs.

    ready cap-toqt --> cap-fffn --+
    ready cff-toie ---------------+--> cff-03s5 --> cap-ttwq
                                                       +--> cff-464o
                                                       +--> cap-t93p --> cff-7i74
                                                                           +--> cap-d9ci
                                                                           +--> cap-a2pw (P2)
    ready cap-hn8q -- if positive --> cap-zgem --> cap-a5vd --> cap-wy3h
    ready cap-sflr (P2) --> cap-uqt0 (P2)

Research handoff, high confidence from local contracts

- Who owns wakeups? cff-464o and cff-4ya5 need deterministic interruption
  and game integration. Expose facts and resume in CFFG, leave worker
  scheduling downstream. Keep the original long-run acceptance tests.
- Is amortization essential? cff-wgf9 and cff-y8xx can check isolation
  and normalized predictions from cold starts. Link cff-ozgl and test
  initialization when present. It remains P3.
- What already selects a method? Engine.plan, schedule_for and Colony
  already make choices. tests/test_observed_hubs.py exercises changing
  masks without changing shape. Explain and reuse eligibility decisions
  before expanding caching. Preserve cff-6lri.

Drafted roadmap, linked proofs and left implementation open. Review the
clock and delayed-credit decisions in Aelfrice docs/DECISIONS.md. A
negative cap-hn8q retires or rescopes its conditional children. This is a
review branch. Changes to docs and tickets only, no new runtime claims.
