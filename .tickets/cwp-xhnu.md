---
id: cwp-xhnu
status: closed
deps: [cwp-cplw, cff-3fjn]
links: []
created: 2026-12-23T20:58:43Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-ons0
tags: [wave4, interaction]
---
# Measure exploitation and security loss under a predictive opponent model

## Why / Capability

Compute the advantage and risk of acting against a predictable opponent. A
posterior best response has different guarantees from a worst-case strategy.

## Acceptance Criteria

- For each proposed action evaluate Σ_m w_m A_m q_m, retaining correlation
  between the predictive opponent policy and payoff matrix. Compare held-out
  gain and worst-case security loss to minimax. State any explicit robustness
  objective and solver certificate.
- With a unit Dirichlet prior and five observed Rocks, predict (6,1,1)/8. Pure
  Paper has expected gain 5/8 and security value −1. Include a case where
  multiplying averaged payoffs and policies changes the action.
- Check support, vacuous histories, private cues, masked actions, f32/f64,
  100× models, permutation and replay. Report calibration, resource costs and
  failure status. Preserve installed priors on equivalent models.
- Check the supplied law exactly here. Use the four-tool rule for any
  held-out play experiment, including a synthetic opponent.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant. Check host/JIT, single/vmap,
  flooding/scheduled through predictors and current/legacy model replay.
- Aelfrice chooses the risk budget and opponent pool. No equilibrium claim for
  a fixed-opponent best response.

## Notes

**2026-12-26T22:42:55Z**

Moved downstream to Aelfrice aw-78wq per Cooper Decision 2 (opponent-exploitation vs security-loss evaluator belongs outside src/cffg/).
