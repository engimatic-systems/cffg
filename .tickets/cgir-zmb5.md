---
id: cgir-zmb5
status: closed
deps: [cgir-d7lm, cff-94mg]
links: []
created: 2026-12-12T20:46:05Z
type: feature
priority: 1
assignee: coopwilliams
parent: cgir-a7rb
tags: [gaussian, inference]
---
# Register a serializable Gaussian interval factor with stable scalar moments


## Why / Capability

A modeler should be able to place a hard interval on an action coordinate
or bind a range reading to a Gaussian sensor inside a normal Template.
Use the same scalar moments for both and for box preferences on vector edges.

## Acceptance Criteria

1. Implement cgir-d7lm with a registered Gaussian rule and explicit
   `MOMENT_MATCHING` endpoint. Preserve coordinate identity, bounds, observation
   semantics and approximation identity through scoping, composition, plates,
   JSON, structure hashing and CFFGZ reload. Reject ambiguous declarations.
2. Run a connected affine model with a box goal and correlated controls through Engine.
   Return tilted moments, a replacement site with the old site removed,
   local objective terms and numerical status. Verify the analytic two-variable
   shift, cross-covariance and one-bound energy against independent references.
3. Preserve exact exclusion. Missing observations contribute neutral evidence.
   Distinguish invalid input, zero mass, improper cavities and numerical
   failure. Test vacuous input, disjoint support, nearly coincident endpoints,
   far tails and nearly singular correlations in float32 and float64.
   Use stable log-space differences and justified dtype-aware guards.
4. Exercise 15, 50 and 500 sites with linear local work per sweep. Compare
   host/JIT and scalar/vmap values, energies and failure masks. No Cartesian
   quadrature, fixed two-coordinate cap or assumed action independence.
5. Update README, rule docstrings and ARCHITECTURE alongside the code.
   Narrow the Gaussian interval exclusions in `docs/LIMITATIONS.md` to the
   unimplemented cases. Keep the D13a forest and D15 reference limits clear.

## Design & Guardrails

- Change paths are New IR field and New factor or rule family. Cover
  validation, codec, registry, lowering, parameter packing, node energy,
  edge corrections, readouts and storage estimates. Retain old model semantics.
- Verify flooding/scheduled agreement on the affine case and current/legacy
  model loading. Agent checkpoint changes are N/A here. Provide the runnable
  serialized fixture for both downstream tickets.

## Notes

**2026-12-16T06:28:41Z**

Implemented the D15a scalar moments and three serialized potentials. Attach one MOMENT_MATCHING endpoint per coordinate, use equality branches for multiple restrictions. Intersect overlapping observations before projection. DATA endpoints are excluded from the latent Gaussian chart. Derivative checks caught nonfinite gradients at infinite bounds, now fixed. 135 kernel/codec/plate/doc checks passed. After final storage and invalid readout edits 22 interval and storage checks passed. Reusable example: uv run python examples/gaussian_interval.py /tmp/cffg-interval-example.cffgz (confirmed float32 FE 1.15691996). Continue combined suite at the coupled qualification tip. No evidence bound for multiple EP sites.

**2026-12-16T06:50:45Z**

The combined gate exposed two runtime import violations. Moved numerical imports out of factor registration. Core, compiled-value and interval checks now pass (53 tests). See the coupled branch for the full rerun.
