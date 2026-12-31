---
id: cwp-0t4k
status: closed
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

**2026-12-31T01:06:18Z**

`gaussian_box_event` sends outside and inside probabilities to a discrete neighbour and projects the reverse evidence into a signed Gaussian site. In a connected mixture, observing the narrow region changes the preferred action from 55% for the first to 57.4% for the second. Clearing the reading restores the prior. D15a derives disjoint exit masses, moments and the joint entropy correction. The ledger identifies scalar truncation, conditional quadrature for pairs and coordinate-ordered projection above two dimensions. Correlated higher-dimensional scores carry no evidence bound or command certificate.

Extend the registered iterative Gaussian binding with binary selector slots. A shared live input gather serves the sweep, ledger and both readouts. Reuse HybridMessages, the D15a scalar integral, startup guards and the existing trust controller. cw-uzy8 masks the unused uniform width before differentiation. cw-x0eo removes duplicate trust setup and uses one scale for whitened adaptive equations. All control examples live in tests.

Against `wave2/22-cff-dft8`, `src/cffg/` has +454 / −74 lines (net +380). No file moves. Core totals 61889 nonblank, non-comment Python lines excluding Studio, within the 75,000-line limit through 2C.

New factor or rule family and Runtime numerical or status invariant. Both mixed and flood schedules use the same update. Host and device check structural selector support, including reserved rows. No new persisted state or specialized runner. Fixed indicator labels stay in order under axis edits. D7 documents the precision-scale regression. D15a quantifies trivariate projection error at 0.0044 probability on a correlated orthant.

Validation — 46 focused checks passed including slow pair and live-action replays, bundle reload, missing and contradictory observations, hostile f32/f64 inputs, 40-sigma tails, 10 dimensions, gradients, vmap, reserved Colony and public single runs. Both legacy narrow-interval replays and 93 adjacent solver tests passed. `uv run python tools/dashboard.py --run-suite` passed twice, 4,514 passed and 3 skipped in 564 s and 495 s warm. Documentation, hygiene, dependencies and diff checks passed.

Stack cff-6hy0 here for linear-Gaussian sensor ranking. Leave the nonlinear box event outside the exact tree calculation.
