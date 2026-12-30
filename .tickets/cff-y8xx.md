---
id: cff-y8xx
status: open
deps: [cff-6lri, cwp-wdcz]
links: [cff-ozgl, cwp-cplw]
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, symbiont, colony, counterfactual, scoring]
---
# Fork predictive branches and compare calibrated hypotheses without mutation

## Why / Capability

Fork a model without mutating it. Compare candidate predictions for one
observable question, including actions when a calibrated action channel is
available.

## Acceptance Criteria

- Run N partial DATA and declared action branches with one immutable source.
  Return status, requested marginals, normalized predictive log scores and
  within-model FE deltas only on comparable evidence. No branch can advance
  source beliefs, learners, clocks or keys.
- Use cwp-wdcz for model weights. Keep equivalent predictions tied, handle
  impossible evidence without normalization and allow optional cwp-cplw action
  likelihoods. Score before updating. Distinguish conditioning, prediction
  under a declared input and a structural intervention.
- Compare cold sequential rebuilds and a 128-member mixed Colony with zero
  additional traces at stable shape. Cover contradictory and vacuous clamps,
  exact zeros, missing then changed masks, f32/f64 and restore. Isolate
  rejected optional warm starts.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Exercise host/JIT, flooding/scheduled, single/vmap and current/legacy
  restore.
- Aelfrice proposes hypotheses. cwp-cqpw covers causal claims. A DATA clamp
  alone conditions.
