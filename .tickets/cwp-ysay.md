---
id: cwp-ysay
status: open
deps: [cwp-0gu0, cwp-jms4]
links: []
created: 2026-12-23T20:58:43Z
type: epic
priority: 2
assignee: coopwilliams
tags: [wave4, poker]
---
# Wave 4 · Qualify sequential hidden-information strategies and posterior calibration

## Why / Capability

Test multi-round decisions under private information with an opponent who can
learn from our actions. A sequence of stage-game equilibria cannot certify a
contingent strategy.

## Acceptance Criteria

- Derive an information-set best-response calculation with fixed legal sets,
  counterfactual reach and perfect recall. Verify realizable strategy
  normalization at every reachable information set. Define off-path behavior,
  tie handling and the uncertainty of any sampled best response.
- Use a serialized six-deal three-rank test against an independent
  sequence-form oracle. Reproduce the standard Kuhn game value −1/18 to the
  first player at equilibrium. Compare both unilateral gains, exploitability,
  bluff frequencies where identified, and posteriors after a stop with no
  reveal.
- Extend to a two-round public-reveal model with repeated ranks. Check against
  an independent full-tree evaluation on the declared Leduc rules. Include
  calibrated adaptation to a biased strategy with its separate security cost.
  Show where a clairvoyant control or showdown-only estimator fails.
- Test sparse, vacuous and unreachable branches, f32/f64, 10× histories and
  restart. Require finite bounds or a named budget outcome. If using regret
  minimization, certify the averaged strategy. Reproducible seeding for
  sampling.
- Require all four tools on every scored stage of play. A sequence-form
  value checks correctness independently of the tournament.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Compare host/JIT, flooding/scheduled on predictors, single/vmap and
  current/legacy restoration. Keep equilibrium diagnostics distinct from FE.
- Use generic chance and information structures. Domain evaluation, player
  pools and betting rules remain downstream.

## Notes

**2026-12-23T20:59:28Z**

Does the one-step saddle proof transfer? No. Best responses must share decisions inside information sets. See Zinkevich et al. §3 (https://papers.nips.cc/paper_files/paper/2007/file/08d98638c6fcd194a4b1e6992063e944-Paper.pdf) and OpenSpiel exploitability (https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/exploitability.py). High confidence under the stated finite perfect-recall assumptions.
