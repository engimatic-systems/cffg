---
id: cwp-0t4k
status: open
deps: [cgir-d7lm]
links: [cff-831g]
created: 2026-12-23T20:54:11Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave2, hybrid]
---
# Link a Gaussian box event to a discrete selector with an auditable EP score

## Why / Capability

A threshold on a continuous state changes a discrete event. A hard simulator
decision and a smooth Taylor surrogate answer different questions.

## Acceptance Criteria

- Derive the interval or box membership constraint, tilted mass, moments in
  both directions and the EP energy correction. Preserve in-box and out-of-box
  support, cavity normalization and the scope of any multivariate
  approximation.
- Validate against scalar quadrature and independent small Gaussian
  integration. Include a narrow region causing a switch in the preferred
  control. Verify a complementary tail beyond eight standard deviations
  without subtraction loss.
- Exercise impossible intervals, vacuous and improper cavities, f32/f64,
  correlated axes and 10× state dimensions. Require damped, gauge-aware
  updates, finite undamped residuals, explicit exhaustion or divergence, and
  honest FE labels.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family and Runtime numerical or status invariant. Update
  lowering, kernel bindings, solver and ledger. Compare host/JIT,
  flooding/scheduled, single/vmap and bundle reload. Current/legacy state
  change N/A unless new sites persist.
- Build on cgir-d7lm. Environment physics and thresholds stay downstream.
