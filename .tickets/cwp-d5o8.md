---
id: cwp-d5o8
status: open
deps: [cwp-184a]
links: [cff-03s5]
created: 2026-12-23T21:01:26Z
type: feature
priority: 2
assignee: coopwilliams
tags: [topology, wave2]
---
# Pass prior-free evidence across a declared component boundary

## Why / Capability

One model can contribute measurements to another without returning the prior
it was given as if it were new evidence. Make such an exchange explicit and
compare with the same graph joined directly.

## Acceptance Criteria

- Demonstrate on public ports a likelihood or cavity message with declared
  scope, support, event provenance, measure and normalization. Include a joint
  boundary. Compare both directions and signed FE with a single tree. A log
  scale discarded for belief updates must be retained for evidence claims.
- With prior .8, three uninformative returns must leave .8. Treating the
  posterior repeatedly as fresh evidence can give 256/257. Include a real
  informative reading exactly once, duplicate rejection and a pairwise
  exclusion whose effect disappears if split into unaries.
- Use explicit exclusion on zeros and refuse an unidentified quotient. Test
  vacuous likelihoods, conflicting support, f32/f64, 10× boundaries, replay
  and pre-commit failure. For cycles distinguish a declared iterative solve
  from repeated observations.
- Use existing ports if sufficient. Otherwise expose the minimal missing
  operation with the same independent reference. An external caller can route
  the declared values but cannot divide beliefs, infer responsibilities or
  coordinate convergence.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Derived component coordinate and Runtime numerical or status invariant. Test
  host/JIT, flooding/scheduled, single/vmap where admitted, current/legacy
  restoration if carry changes.
- This is a third, explicitly communicating control. The disconnected baseline
  never passes posterior messages.
