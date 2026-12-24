---
id: cwp-rvqi
status: open
deps: [cff-03s5, cff-toie, cff-0a1g, cwp-b6s3]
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
- Use cwp-b6s3 for ordinary shared-context evidence and cwp-029k as
  a check. Compare joint moments, selector odds and credit. For planning,
  independently optimize the declared substituted objective under the same
  factorization. Verify actions and signed terms, then measure projection
  error. Show a product of marginals changing the decision.
- Check sparse regimes, singular messages with proper combined precision,
  invalid support, vacuous goals, f32/f64 and 10× horizons. Restore
  mid-period. Report any unbounded mixture approximation and test failed
  commits.

## Design & Guardrails

- Derived component coordinate and Learnable or checkpoint feature. Cover
  host/JIT, flooding/scheduled on supported oracle graphs, single/vmap on
  Engine and current/legacy migration. No new hierarchy or goal DSL.
- Use fixed input gains first. cff-831g covers mode-dependent control
  authority.
