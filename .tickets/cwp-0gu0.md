---
id: cwp-0gu0
status: open
deps: [cwp-cplw]
links: []
created: 2026-12-23T20:58:43Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave4, interaction]
---
# Preserve information sets across private observations, public actions and censoring

## Why / Capability

Private observations affect public choices. An observer may infer a
distribution over hidden states, but the policy cannot use a state that has
not been revealed to that player.

## Acceptance Criteria

- Declare public history, private inputs, available actions, chance and
  disclosure timing in a serialized finite model. Enforce identical action
  distributions at indistinguishable histories. Retain perfect recall where
  assumed. Condition public beliefs on the strategy that actually generated
  each action.
- Use two private draws without replacement and an optional public reveal.
  Compare all reachable information sets, action likelihoods and posterior
  type weights with exhaustive enumeration. A terminal stop without a reveal
  still conveys the action. Marginalize the unrevealed card. Never feed
  scoring labels back.
- Include a signaling case, observationally indistinguishable policies, forced
  moves, irrational responses, zero-support deals, missing disclosures,
  f32/f64 and 10–100× histories. Reject invalid disclosure order. Restore
  before a public action and check independent streams.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Verify host/JIT, flooding/scheduled through model execution, single/vmap and
  current/legacy checkpoints.
- Try existing Template, constraints and contingent search first. Any missing
  information-set identity needs the New IR field review. No card rules,
  tournament code, or game-theoretic exploitability evaluators in CFFG
  (Cooper `cwp-4tox` 5b: strictly generic information-set math in CFFG;
  poker exploitability stays downstream in Aelfrice `aw-78wq` and FGBench
  `fgb-nmln`).
