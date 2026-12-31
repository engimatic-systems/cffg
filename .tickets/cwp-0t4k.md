---
id: cwp-0t4k
status: in_progress
deps: [cgir-d7lm, cw-uzy8, cw-x0eo]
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

## Notes

**2026-12-31T00:29:08Z**

Pre-code design check — New factor or rule family and Runtime numerical or status invariant. Add a hybrid gaussian_box_event declaration with explicit moment matching on the Gaussian input, a binary selector (outside, inside) and one [dimension, 2] bounds blob. Extend the iterative Gaussian binding with a selector slot and reuse HybridMessages, startup admission, damping, residual checks, ArenaTables, signed Gaussian sites, readouts and ledger. No new execution path or persisted sites. Reuse D15a scalar interval moments, compute disjoint first exits in log space, quadrature for correlated pairs and declared sequential moment projection above two dimensions. Compare scalar quadrature and bivariate identities in f32/f64, two-sided tails past eight sigma, singleton/full boxes, zero/vacuous selector, improper Gaussian, 10+ dimensions, explicit outer exhaustion and failure. Check narrow control reversal, host/JIT, scheduled/flood, single/vmap/Colony and bundle reload. Existing snapshots and convex action handling unchanged. Keep all threshold scenarios in tests.

**2026-12-31T00:29:08Z**

Side research — How can a discrete event reuse Gaussian EP without losing the outside tail or double charging evidence? Partition by first exit and side, tilt with the selector cavity, retain signed sites and charge negative joint tilted entropy before ordinary Gaussian and categorical corrections. A shared Gaussian binding needs live discrete reads in sweeps, both readout paths, startup, support and ledger. Sources: D15 and D15a, kernels/{gaussian_interval,gaussian_interval_kernels,gauss}.py and vm/execution/{startup,synchronous}.py. Independent centered bivariate quadrant and tail identities provide controls. High confidence for scalar and exact lifting, high-dimensional correlated results require explicit approximation labels.
