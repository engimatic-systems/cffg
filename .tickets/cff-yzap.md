---
id: cff-yzap
status: closed
deps: [cff-94mg]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, arc-agi-3, gfe, goals, empowerment]
---
# Bound finite-channel empowerment and test its use as an explicit preference

## Why / Capability

Distinguish controllability from the entropy of a noisy sensor. Report
finite-channel empowerment as a diagnostic. A designer may subsequently test
its use as a preference.

## Acceptance Criteria

- Derive open-loop finite-horizon channel capacity between an input
  sequence and terminal state. Optimize over input laws for a declared
  initial condition, horizon and output. State
  whether uncertainty over models is integrated before optimization. Never
  equate support size with capacity.
- Use a full-support input iterate on legal commands. Certify the lower bound
  I(q,W) and upper bound max_u KL(W_u || qW). Derive any truncation error. Use
  dtype-scaled residual and gap tests with explicit exhausted and divergent
  states, preserving zeros without a floor.
- Identity over two commands has log 2 nats. Identical fair-noise outputs have
  zero. Equal unknown identity and flip channels mix to zero despite each
  having capacity log 2. Exercise absorbing states, unreachable outputs,
  vacuity, f32/f64 and 12 factored blocks. Report work and memory.
- Compose a normalized declared preference on a switch-and-distractor graph
  and ablate it. Show both a useful choice and a dead end where
  controllability misses the task goal. Require unchanged BFE/GFE when
  disabled. A designer supplies the mapping and strength.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant. Use existing public goal lowering.
  Test host/JIT, single/vmap, flooding/scheduled through model predictions and
  bundle replay. Current/legacy state changes N/A.
- No default motivation, latent win predicate or LLM affordance logic in CFFG.

## Notes

**2026-12-23T20:58:44Z**

Does empowerment identify a goal? No. It measures capacity. See Klyubin et al. Eq. 3 (https://uhra.herts.ac.uk/id/eprint/282/1/901241.pdf) and the dual information bound (https://arxiv.org/abs/2205.06471). High confidence in the finite-channel examples. Task benefits require separate trials.

**2026-12-26T22:42:55Z**

Moved downstream to Aelfrice aw-ne2m per Cooper Decision 2 (open-loop Blahut-Arimoto empowerment belongs outside src/cffg/).
