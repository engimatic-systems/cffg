---
id: cff-3fjn
status: closed
deps: [cff-94mg]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-ons0
tags: [gamer-roadmap, yomi-hustle, game-theory, qre, tom]
---
# Certify zero-sum minimax and report regularized equilibria separately

## Why / Capability

A decision maker may maximize its worst-case value or choose a noisy
equilibrium. Distinguish the two even when a symmetric example hides the
difference.

## Acceptance Criteria

- For finite zero-sum matrices derive legal mixed strategies and a certified
  saddle gap max_i(Ay)_i − min_j(xᵀA)_j. Compare each unilateral regret and
  security value with an independent LP. Reject unsupported general-sum
  claims. Mask illegal actions exactly. A dominated legal action is still
  legal.
- Derive finite-temperature logit quantal response separately. Report the
  regularized gap and raw gap in utility units. With A=diag(2,1), minimax
  first-action probabilities are both 1/3, value 2/3. At β=2 log 2 the logit
  pair (1/2,1/3) has raw gap 1/6 despite zero regularized gap.
- Test rock-paper-scissors, asymmetry, ties, a single legal action, empty
  masks, f32/f64, 64×64 and a warm target below 10 ms on a named host. Use
  gauge projection and globalized updates or a globally justified scheme.
  Check finite residual, objective, divergence and exhaustion.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant. Use converged model outputs in a
  separate numerical readout with explicit assumptions. No pseudo-probability
  from raw payoff and no FE claim.
- Exercise host/JIT and single/vmap. Flooding/scheduled and current/legacy N/A
  for stateless solves. cwp-xhnu uses posterior predictions.

## Notes

**2026-12-23T20:58:44Z**

Can removing a prior penalty guarantee Nash? No at finite temperature. See Cen, Wei & Chi §2 (https://proceedings.neurips.cc/paper/2021/file/eb1848290d5a7de9c9ccabc67fefa211-Paper.pdf). The independently checked diagonal example gives profile exploitability 1/12 under the half-gap convention. High confidence.

**2026-12-26T22:42:54Z**

Moved downstream to Aelfrice aw-78wq per Cooper Decision 2 (non-FE game-theory equilibrium evaluator belongs outside src/cffg/).
