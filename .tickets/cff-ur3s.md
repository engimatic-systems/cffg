---
id: cff-ur3s
status: open
deps: [cff-y8xx]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, arc-agi-3, eig, colony, contingent]
---
# Measure fixed-design information about competing models from joint predictions

## Why / Capability

Choose a fixed experimental action sequence by the expected reduction in
uncertainty over heterogeneous models. Separate the current model weights from
predictions conditional on a single model.

## Acceptance Criteria

- Derive the weighted Jensen–Shannon divergence over a common observable
  sequence. Integrate states and parameter uncertainty. Verify common output
  labels, prompt masks, units, base measure, conditioning history and control
  convention. Do not compare internal FE offsets.
- Agree with exact enumeration on four competing graphs. Require a probe that
  halves prior entropy in the balanced partition case. Identical predictions
  give zero. For equal models emitting either 00/11 or 01/10 equiprobably,
  each marginal gain is zero but the joint gain is log 2 nats.
- Respect 0 ≤ I ≤ H(weights) including zero-weight candidates and exact
  exclusions. A repeated perfect observation of one bit earns it once.
  Exercise missing outputs, vacuity, f32/f64 and 32 models in four signature
  buckets. Report approximation error and unresolved rankings.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant. Exercise host/JIT, flooding/scheduled
  on predictive paths, single/vmap and bundle replay. Current/legacy state
  change N/A for the readout.
- cwp-wuza handles adaptive choices. No external hypothesis generator or
  hidden task prior.
