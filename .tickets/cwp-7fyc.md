---
id: cwp-7fyc
status: open
deps: []
links: [cwp-huea, cpi-l6nv]
created: 2026-12-23T21:00:28Z
type: task
priority: 3
assignee: coopwilliams
tags: [wave4, learning, parked]
---
# Separate uncertain causes from learned multi-parent channel parameters

## Why / Capability

A changing latent state and a changing sensor can explain the same
observation. Establish what a repeated-measurement design identifies before
adding new learner families.

## Acceptance Criteria

- On a binary response with probability sigmoid(θ−b), vary θ and b over {0,
  log 3} independently and uniformly. After one success require .625 and .375
  high marginals and .25 joint high. Revealing b high raises the θ high
  posterior to 2/3. Compare normalized predictions and dependence to
  enumeration.
- Demonstrate shift symmetry, connected crossed observations and a location
  anchor. Include disconnected and rank-deficient designs where learning two
  separate effects is unjustified. Test a noise-only sensor and distinguish
  latent categories from fitted coefficients.
- Test repeated shared measurements and partial observations with a fixed
  multi-parent likelihood. Compare supported latent-state inference, cpi-l6nv
  when available and a candidate online coefficient update against held-out
  predictions. Derive objective and attribution separately. No coefficient
  learning claim from updating a state alone.
- Verify sparse inputs, vacuity, impossible observations, f32/f64 and 10–100×
  parents or traces. Require projected gauges, globalized steps and explicit
  nonfinite, exhausted or converged outcomes for a fitted reference.
- Any experiment comparing predictive performance needs the four-tool
  gate. Preserve exact posterior and identifiability checks separately.

## Design & Guardrails

- New factor or rule family and Learnable or checkpoint feature for any
  proposed change. Probe host/JIT, flooding/scheduled and single/vmap where
  supported. Current/legacy schema changes N/A for research.
- Open a separate learner implementation ticket only with a failing public
  witness and a reference.

## Notes

**2026-12-23T21:00:29Z**

Can intercepts and state offsets both be recovered? A common shift is invisible. See Chen et al. Prop. 1 (https://arxiv.org/abs/2105.01769). High confidence in the binary example. Richer models require separate identifiability conditions.

**2026-12-26T08:00:00Z**

Parked (P3 / Deferred Cordon) during roadmap hygiene pruning (zero active dependents). Reopen at Wave 2/4 rescoping if multi-parent channel coefficient learning is needed by a real tutor/diagnostic model.
