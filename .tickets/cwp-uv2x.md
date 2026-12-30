---
id: cwp-uv2x
status: open
deps: [ctmr-wqr8, cff-94mg]
links: [cff-vwy9]
created: 2026-12-24T18:48:15Z
type: feature
priority: 3
assignee: coopwilliams
tags: [wave4, discrete, algebra, parked]
---
# Enforce a modular linear constraint with exact local messages and traceback

## Why / Capability

Represent wraparound constraints on many discrete variables without flattening
their state space.

## Acceptance Criteria

- Derive all cavity updates, node energy, max-product and conditional
  traceback for Σ a_i x_i = c modulo K using prefix and suffix residue
  distributions. Target O(n K²) work, O(n K) storage and no dense joint table.
- Compare with complete enumeration on small trees. At K=4 and c=2 the
  constraint 2x=2 supports both 1 and 3. Test zero and negative coefficients,
  repeated residues, noninvertible maps, tied optima and unreachable residues.
  Do not divide by a nonunit.
- Validate exact log zeros, all-impossible and vacuous inputs, improper
  messages, f32/f64, 10–100× operands and modulus. Verify local attribution,
  signed FE, decoded assignments and no dense intermediates. Keep global
  claims on trees or against an independent reference.

## Design & Guardrails

- New factor or rule family. Cover validation, kernels, ledger, estimator and
  traceback. Verify host/JIT, flooding/scheduled and two-pass, single/vmap and
  current/legacy round trips.
- No puzzle convention. This independent extension does not gate discovery
  without a model that needs it.

## Notes

**2026-12-24T18:48:33Z**

How should nonunits be handled? Accumulate the mass of every input mapping to each residue, then convolve. Python integer checks matched exhaustive enumeration on 96 cases including zeros and nonunits (n=1…4, K=2…4, seed 7). High confidence on the partition only.

**2026-12-26T08:00:00Z**

Parked (P3 / Deferred Cordon) during roadmap hygiene pruning (zero active dependents). Reopen only when a concrete discovery or control model genuinely requires modular linear arithmetic.
