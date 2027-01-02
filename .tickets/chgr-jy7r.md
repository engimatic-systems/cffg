---
id: chgr-jy7r
status: open
deps: []
links: [cap-hn8q]
created: 2026-12-13T04:35:46Z
type: task
priority: 3
assignee: coopwilliams
parent: chgr-tnds
tags: [research, hybrid, planning, learning, parked]
---
# Research long-horizon planning with action-dependent learned dynamics

## Why / Capability

Research for audit 3.1 and 3.2. One observed transition can make a previously
eligible controller too expensive to plan exactly. Can we retain a useful,
scored posterior over actions after independently learning each action's
dynamics, even when a complete enumeration no longer fits the budget?

## Acceptance Criteria

1. Reproduce with pair() from tests/test_hybrid_rolling_agent.py, horizon 13,
   learning enabled, equal habits and goal +2. Write live points and the
   carried prior. Apply action 0, observe [1.2], then prepare the next plan.
   Compare A and Q before and after learning. Record the dispatch change
   from paired inference to rejection at 8,192 live paths above the 4,096
   cap. A float64 probe measured maximum differences between the two actions
   of 0.07247 in A and 0.00536 in Q after one update.
2. Compare at least one bounded alternative with independent enumeration
   on smaller switching chains. Predeclare tolerances for action marginal,
   expected goal cost and absolute score. Include coordinated actions,
   rare transitions, cases where the best first action reverses, and the
   `docs/derivations/D03-gaussian-mixtures.md` D03.6 three-step delayed-dependence control (uniform
   adjacent pairs vs. exact $P(u_1 \neq u_3) = 83.704\%$ and unavoidable
   first-order Markov gap $\log\cosh(9/11) = 0.30292$ nat) across both shared
   dynamics and a single-branch perturbation: report that endpoint-opposition
   event probability alongside first-action error and score for every candidate
   representing a joint law (recording the `50%` ceiling if first-order Markov,
   without inferring longer-horizon accuracy from `T=3` alone or expanding
   `chgr-6xdy`).
3. Evaluate the second tick and longer rollouts, measuring time, memory,
   iterations and accuracy as horizon grows 10×. Preserve distinct matrices
   and noise. Simply raising the cap or tying learned parameters fails.
4. Test exact zeros, tiny live probabilities, missing goals, improper noise,
   float32/64 and extreme scales. Specify dtype-aware guards, globalization
   for iterative solves and distinct convergence, exhaustion and divergence.
   Nonfinite FE or residuals preclude success.
5. Record a go/no-go decision with evidence, counterexamples, objective
   derivation and remaining scope. A negative finding is valid. Recommend
   a separate implementation ticket only if the evidence supports it.

## Design & Guardrails

- `docs/architecture/README.md` **Learnable or checkpoint feature** and **Runtime
  numerical or status invariant**. Compare D3.4 and D3.6, hybrid_goal_chain.py,
  hybrid_goal_paired.py and live component MNIW updates (cehg-juww).
- Reproduce via an equivalent frozen point model before planner admission
  lands. Keep the serialized learner intact. Host research only, JIT, vmap,
  flooding/scheduled and legacy decoding are N/A. No production changes.
