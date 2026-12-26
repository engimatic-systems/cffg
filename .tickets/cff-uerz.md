---
id: cff-uerz
status: open
deps: [cgir-a7rb]
links: [cff-6lri]
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-ons0
tags: [gamer-roadmap, yomi-hustle, simulator, colony]
---
# Bind masked outcome and utility tables at fixed capacity

## Why / Capability

Bounded action sets can change every turn. Bind measured outcomes, utilities
and legal masks to a fixed-capacity model without smuggling a simulator or
candidate policy into the engine.

## Acceptance Criteria

- Use existing set_params or typed ports first. Rebind a 32×32 outcome table,
  transition probabilities and masks with no post-warmup retrace at fixed
  capacity and dtype. Introduce a new factor only on a reproducible gap with a
  derived objective.
- Keep general utilities separate from normalized probabilities and
  logarithmic potentials. Exclude padded actions with exact zero support.
  Compare live scores, policies, statuses and gradients where relevant to
  independent exact-size rebuilds with dtype-scaled tolerances.
- Use a discontinuous threshold where adjacent angle bins reverse the
  decision, ties, a single legal action, empty and malformed masks, invalid or
  nonfinite data and f32/f64. Test 10× turns, edited inputs, failed rebind
  rollback, permutation and reload.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and New factor or rule family only if
  needed. Test host/JIT, flooding/scheduled, single/vmap, current/legacy
  bundle reconstruction.
- Candidate generation, pruning and forward simulation are external. A fixed
  grid can only justify claims on that grid.
