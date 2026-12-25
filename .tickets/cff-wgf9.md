---
id: cff-wgf9
status: open
deps: [cff-mmgo, cwp-jms4, cwp-cplw]
links: [cff-ozgl, cwp-8nyk, cwp-huea]
created: 2026-12-15T03:04:29Z
type: epic
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, cognitive, aif, tom, colony]
---
# Wave 3 · Qualify contingent planning and inverse inference on a changing Colony

## Why / Capability

Make a contingent choice while learning about a second decision maker. Jointly
test a changing belief about the other agent and the information available at
decision time.

## Acceptance Criteria

- Combine cwp-jms4 and cwp-cplw on a held-out sequential interaction. Compare
  with independent sequential enumeration and a deliberately clairvoyant
  negative control. Preserve information sets, odds, costs and the conditional
  action tree across private observations.
- Use cff-mmgo for a second case with uncertain response parameters. Compare
  fixed candidates, adaptive particles and small quadrature. Score realized
  predictions, not internal energies. Record predictive calibration, budget
  status, observation ownership, latency and memory.
- Require cold-start parity, observed/missing/changed masks, exact-zero
  exclusions, f32/f64, 10–100× branches, member reordering, no post-warmup
  retracing at fixed capacity and a mid-episode restore. Check optional hints
  only if enabled.
- Use model oracles for the local proof. Run scored interaction studies
  with four independently built entrants under the roadmap rule.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Compare host/JIT, flooding/scheduled including mixed and exact paths,
  single/vmap and current/legacy archives.
- No domain policy. Independent model qualification can use cwp-cplw before
  this broader gate.
