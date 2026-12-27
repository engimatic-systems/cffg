---
id: cwp-ploz
status: in_progress
deps: [cwp-184a, cap-ttwq]
links: []
created: 2026-12-23T20:50:50Z
type: task
priority: 1
assignee: coopwilliams
tags: [topology, wave15]
---
# Compare independent and connected components through a held decision and restart

## Why / Capability

Two systems should be comparable with the same simple caller. One runs many
separate subgraphs. The other expresses dependence within a single graph and
reaches a different decision for an inspectable reason.

## Acceptance Criteria

- Declare a 32+ component sensor and control model with heterogeneous clocks.
  Give independent controllers disjoint action fields or fixed, declared
  ownership. The caller only binds observations, routes declared values,
  applies actions and records results. No external fusion or arbitration.
- Use the neutral and informative cases from cwp-184a. Hold a choice through a
  missing or repeated reading. Change one observation, trace a remote action
  reversal only where the graph predicts it and verify restart at the next
  decision. Account for one likelihood per physical datum in any joint ledger.
- Include a connected cycle with a shared latent and a cold exact small
  reference. Report approximation error, undamped residual, status and signed
  FE. Do not demand exact Bethe evidence on loops. Benchmark 10× components
  and 100× ticks with memory, latency and rebuild counts.
- Check f32/f64, vacuity, contradictory support, permutation, isolated failure
  and atomic rollback. Compare clocks, counts, RNG and result to explicit
  unrolling. Report failures without routing to hidden fallback code.

## Design & Guardrails

- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Test host/JIT, flooding/scheduled where admitted, single/vmap on independent
  members and current/legacy restart.
- Build on public bindings. Independent ledgers cannot score a shared model
  merely by summation. No cross-component posterior recycling.

## Notes

**2026-12-27T09:38:27Z**

Pre-code design check — Runtime numerical or status invariant / Learnable or checkpoint feature. Use cwp-184a sensor graphs plus a fixed physical command owner, native transition_mixture, action habit and preference, heterogeneous ClockSpec and shared RollingAgent proposal, applied feedback and checkpoint. Keep fixtures in tests. No new component wrapper, solver or state fields. Compare a disconnected bank and neutral/informative links with explicit unrolling, signed ledgers, deferred counts, PRNG, interruption and current/legacy readers. Include a cold shared-latent cycle against enumeration, undamped residual, auto/flood and single/vmap controls, sparse and impossible inputs, f32/f64, 32 and 320 components at 100 ticks. No cross-topology fusion. Record cost and failure scope.
