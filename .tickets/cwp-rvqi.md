---
id: cwp-rvqi
status: open
deps: [cff-03s5, cff-toie, cff-0a1g, cwp-029k]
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
- Compare state–regime dependence, selector odds, learning, action and each
  signed term with cwp-029k enumeration under matching approximations. Contrast a
  product-of-marginals control that changes the decision. Compare with exact
  elimination where admitted, measuring projection error elsewhere.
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
