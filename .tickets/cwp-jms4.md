---
id: cwp-jms4
status: open
deps: [cff-6lri, cpi-wew1]
links: []
created: 2026-12-23T20:55:21Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-wgf9
tags: [wave3, planning]
---
# Roll out observation-contingent decisions without hindsight on Colony

## Why / Capability

A future observation can change the next action. Planning must not grant that
observation to a controller before it has been received.

## Acceptance Criteria

- Run depth ≥3 factored observation branches using Colony. Force a single
  action for each information set. Compare every branch mass, action and
  expected loss to exhaustive enumeration. Never score skipped positive-mass
  branches as free.
- Match the depth-four CueTask in tests/test_contingent_search.py. At cue cost
  2.8 buy the cue and follow its direction for a .4 gain. At 3.6 commit
  immediately. Keep GFE and expected preference loss distinct.
- Scale to a wide factored model without flattening. Check missing cues,
  exact-zero branches, impossible siblings, tied actions, f32/f64, 10–100×
  branches and explicit budget/exhaustion. Reorder members, restore and repeat
  with identical keys.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Reuse cpi-wew1 factored branch-support search directly (zero duplicate search implementation).
- Runtime numerical or status invariant. Use contingent_search, Colony and
  existing preference rules. Host/JIT, flooding/scheduled on eligible graphs,
  single/vmap and current/legacy restart.
- Compare cold starts. No new inverse learner required.

## Notes

**2026-12-23T20:59:51Z**

Can we reuse policy prefixes? hybrid-aif 1ec05fb8 planning/tree.py shares prefixes and planning/factorised.py searches action coordinates. Share only identical information histories including private visibility and commitments. Compare coordinate search with exhaustive coupled actions before using it. High confidence on reuse, no optimality claim for coordinate descent.
