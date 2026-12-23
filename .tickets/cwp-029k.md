---
id: cwp-029k
status: open
deps: []
links: [cap-hn8q]
created: 2026-12-23T20:54:11Z
type: task
priority: 1
assignee: coopwilliams
tags: [wave15, hybrid]
---
# Measure posterior and decision error on a shared hybrid regime by conditioning

## Why / Capability

A shared latent regime can link four continuous steps. A converged moment
projection can lose the dependence that makes a late measurement decisive.
Quantify the gap separately from storing more histories.

## Acceptance Criteria

- Build a public Template with a single binary context shared by four
  gaussian_mixture_linear steps. Use a late position reading, two candidate
  controls and a cost threshold. Sweep the reading across the switch in
  preferred action.
- Independently condition on each regime and use Gaussian elimination for the
  entire path, including conditional log evidence and moments. Normalize the
  mixture and check with low-dimensional quadrature. Compare probabilities,
  cross moments, per-owner FE, residuals, status and choices with the current
  projected and exact eligible paths.
- Qualify a reusable conditioning path for the bounded shared context.
  Preserve the joint state through an observation and explain the exactness
  boundary. If no public path passes, open a blocking implementation ticket
  with the reduced model. Never promote an external mixture loop into agent
  logic.
- Test zero prior mass, all missing, singular observation maps, improper
  cavities, f32/f64 and 10–100× steps. Measure complexity in the separator
  size. Give a budget failure before exponential expansion.

## Design & Guardrails

- Derived component coordinate and Runtime numerical or status invariant.
  Audit D03/D12, plan_hybrid and Engine.run separately. Host/JIT,
  flooding/scheduled and single/vmap where eligible. Current/legacy schema
  changes N/A for a probe.
- One static common cause is a separate issue from cap-hn8q history reduction.

## Notes

**2026-12-23T20:54:11Z**

Can Engine.run on the unrolled graph serve as the oracle? No. On bc4868af Neon observed convergence with P(regime) near .655 vs .986 from conditioning in a four-step example. High confidence in the D03 limitation. Treat the specific values as exploratory until reproduced. Use the independent conditional reference in cwp-rvqi.
