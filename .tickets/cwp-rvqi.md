---
id: cwp-rvqi
status: closed
deps: [cff-03s5, cff-toie, cff-0a1g, cwp-b6s3, cw-r4lp]
links: []
created: 2026-12-23T20:50:50Z
type: feature
priority: 2
assignee: coopwilliams
tags: [goals, hierarchy, wave2]
---
# Couple shared slow context to hybrid child dynamics and preferences in one Template

## Why / Capability

Prove the same slow context can change a fast continuous transition and a
child preference in one bidirectional model without splitting their posterior
into independent copies.

## Acceptance Criteria

- Unroll a finite-horizon switched model with K fast steps, partial Gaussian
  goals and missing readings. Carry a shared latent parent into both dynamics
  and preference and return evidence to it. Require the public Template,
  declared constraints and applied controls alone to reconstruct the score.
- Use cwp-b6s3 (including its absorbed cwp-029k shared-regime check) for
  ordinary shared-context evidence. Compare joint moments, selector odds and credit. For planning,
  independently optimize the declared substituted objective under the same
  factorization. Verify actions and signed terms, then measure projection
  error. Show a product of marginals changing the decision.
- Check sparse regimes, singular messages with proper combined precision,
  invalid support, vacuous goals, f32/f64 and 10× horizons. Restore
  mid-period. Report any unbounded mixture approximation and test failed
  commits.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Derived component coordinate and Learnable or checkpoint feature. Cover
  host/JIT, flooding/scheduled on supported oracle graphs, single/vmap on
  Engine and current/legacy migration. No new hierarchy or goal DSL.
- Use fixed input gains first. cff-831g covers mode-dependent control
  authority.

## Notes

**2026-12-30T21:16:10Z**

Pre-code design check — Derived component coordinate and Learnable or checkpoint feature. Use one public planning Template with a categorical equality fan, fixed control gains, switched Gaussian transitions, partial Gaussian preference and optional observations. Reuse RegimeSpec JOINT, the conditional solver, existing separator, learner and rolling checkpoint. Expose the live conditional plan results, weights and signed score decomposition from the existing computation. Unify the decision readout, do not add graph IR, external rescoring, a hierarchy or goal syntax. Keep all modelling choices in tests. Verify signed terms by independent Gaussian integration, joint simplex optimization, non-product decisions and exact ordinary separation. Measure projection error. Exercise zero support, singular sites with a proper joint, improper support, vacuous goals, f32/f64, K and 10K horizons, JIT and host, flood and scheduled oracles, single and vmap, partial feedback, failure atomicity and mid-period current/legacy restoration. Conditional diagnostics are ephemeral, no checkpoint payload change.

**2026-12-30T21:16:10Z**

Can one context own both switched dynamics and the live preference? Yes. A single categorical prior and equality fan to the boundary mixture, all switched gains, a parent mixture and a substituted sensor preserves the conditional branches. Put the live linear preference on the sensor output. GaussianPlanSpec and GaussianFilterSpec with RegimeSpec JOINT require a held planning context and a square filter transition. Identity holds context across observations. Existing RegimeFilter.propose scores each branch before averaging, and filter merges pairs only at their destination. Engine.condition_discrete is for ordinary conditional forests. Conditional plan/filter receipts and deferred learning remain gaps. Sources core/gaussian_agent.py, agents/{gaussian_agent,regime_filter}.py, vm/separator.py, tests/{switched_affine_fixture,test_gaussian_preference}.py. High confidence from source inspection.
Where can dependence reverse action? A two-mode prior (.8,.2), desired offsets (.25,-2.25), polarity (+,-) gives E[s*g]=.65 versus E[s]E[g]=-.15. Moving the sign into a later state coefficient preserves the reversal with a fixed input gain. Treat scores as branch costs in a KL-regularized simplex optimization and derive the actual additive Gaussian and conditional entropy terms for the chosen topology separately. Sources D05.1b/2b, tests/test_switched_control.py, independent elimination. High confidence in the sign, not generic evidence or a claim of exact GFE gradients through the state.

**2026-12-30T21:28:43Z**

The independent simplex and conditional optimizers give F=1.90102870 both ways. Marginalizing the two labels independently changes the command from +0.08883033 to −0.01037275. Even ordinary exact conditioning at reading .6 exposes a fourth-moment gap of 2.858e−6 in the projected action. D05.1c explains why no general error bound follows. The transient receipt separates predictive tilting from physical assimilation. Solving exposed cw-r4lp, now repaired. 75 focused checks including all slow cases passed before the additional failed-proposal regression.

**2026-12-30T21:37:07Z**

A public planning Template carries one regime through the boundary, every switched transition and a Gaussian goal parent. The rolling decision exposes conditional RunResults, log prior, log weight, command and signed contribution. Independent optimization gives the same objective 1.90102870 yet commands +0.08883033 and −0.01037275 when the dependence is removed. D05.1c distinguishes this simplex objective from ordinary evidence.

Reuse the existing equality fan, separator, hybrid composite and conditioned rolling solve. One diagnostic reset and the same command readout cover both single and conditional results. No new model primitive, hierarchy, persistent state or scenario in src. Separate fix cw-r4lp keeps the categorical support limit while letting Gaussian precision reach distant coordinates before whitening.

Against `wave2/16-cff-toie`, `src/cffg/` has +56 / −14 lines (net +42). No file moves. Core totals 60617 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

Derived component coordinate, learnable/checkpoint feature, runtime numerical invariant. Existing host controller and JIT kernels handle fixed context and conditional branches. Ordinary evidence uses mapped conditional forests and separate one-hot replays, scheduled and flooded. Receipt storage is bounded by the number of live regimes for one proposal, absent after failed solves, holds, resets and restore. Current and legacy v5 boundary recovery exercised. IMM moment projection has no general error bound.

Validation — 75 focused checks with slow cases, then 35 related checks including failed-branch rollback and locked feedback. Independent signed objective, posterior moments, selector odds and sufficient statistics, unidentifiable directions, sparse support, partial/missing evidence, f32/f64, 2 and 20 steps, mid-hold restart. Full `uv run python tools/dashboard.py --run-suite` passed 4,413 with 3 skips in 447 s. Documentation, hygiene, README, dependency and whitespace checks.

Next, cwp-vsda combines switched learning, bounded feedback and slow commitments under one clock. No scored experiment.
