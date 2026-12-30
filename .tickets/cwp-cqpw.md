---
id: cwp-cqpw
status: open
deps: [cff-y8xx]
links: []
created: 2026-12-23T20:55:21Z
type: feature
priority: 3
assignee: coopwilliams
tags: [causality, wave3, parked]
---
# Distinguish conditioning from interventions and same-unit counterfactuals

## Why / Capability

For a recorded decision, distinguish what we would predict on seeing a value
from what changing its generating mechanism would do.

## Acceptance Criteria

- Declare a causal mechanism and exogenous inputs for an admitted acyclic
  model. Verify graph surgery and the extra assumptions needed to abduct,
  intervene and predict with the same noise. Reject unidentifiable requests
  with the missing assumption named.
- Let U be fair, A=U and Y=U. P(Y=1|A=1)=1 while P(Y=1|do(A=1))=.5. Given
  A=Y=0 the same unit has Y₁=0. The observationally identical model Y=A gives
  Y₁=1. Test all three answers and the mechanism-free failure.
- Test exact exclusions, missing noise, f32/f64, 10× larger mechanisms,
  restore and branch isolation. Compare with exogenous enumeration. A modified
  replay alone cannot certify a causal effect.

## Design & Guardrails

- New IR field if mechanism identity is missing and Runtime numerical or
  status invariant. Test host/JIT, flooding/scheduled, single/vmap and
  current/legacy persistence. Use existing templates wherever possible.
- No environment simulator or learned causal discovery in this task.

## Notes

**2026-12-23T20:55:22Z**

When is a fork causal? Only the declared mechanism and noise coupling justify the two stronger claims. See Pearl pp. 3–4 (https://ftp.cs.ucla.edu/pub/stat_ser/r484.pdf). High confidence in the binary witness, scope of a general interface remains open.

**2026-12-26T08:00:00Z**

Parked (P3 / Deferred Cordon) during roadmap hygiene pruning (zero active dependents). Reopen after cff-y8xx (immutable branch forking) ships and a concrete counterfactual task needs causal surgery IR.
