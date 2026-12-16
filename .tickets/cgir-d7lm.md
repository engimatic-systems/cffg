---
id: cgir-d7lm
status: closed
deps: []
links: []
created: 2026-12-12T20:46:05Z
type: task
priority: 1
assignee: coopwilliams
parent: cgir-a7rb
tags: [gaussian, derivation]
---
# Derive the Gaussian interval EP update, objective and decision checks


## Why / Capability

An interval on one action should change the beliefs of correlated actions
and states. D15 computes a closed frozen joint. Opening that boundary needs
a defined approximation and a free energy that counts every contribution once.

## Acceptance Criteria

1. Extend `docs/DERIVATIONS.md` alongside D13 and D15 with a plain-English
   explanation, equations and independent executable oracles. Derive the
   scalar cavity, tilted mass, moments and entropy, Gaussian projection and
   replacement site for a coordinate of a vector Gaussian. Show how the
   remaining coordinates receive the update through their correlations.
2. Distinguish an unnormalized feasibility indicator, an interval observation
   and a preference. State normalization and supported objective semantics
   for each. Assess weighted bins, including variance-increasing tilts and
   signed sites. Record where those require additional inference support.
3. Derive the moment-constrained free energy, site and separator corrections,
   command readout and stationarity checks. Preserve hard support in the
   tilted belief. Do not substitute Gaussian entropy for truncated entropy
   or add the closed D15 mass correction again. Explain adaptive relinearization.
4. For unit Gaussians correlated at −0.8, constraining only the second to
   [0, 1] must move the first mean to approximately −0.36788978. Check the
   one-site evidence, D15 two-command oracle and a correlated longer horizon.
   Set justified dtype-specific numerical and approximation tolerances before
   implementation. Quantify correlation error separately from solver residual.
5. Specify exact zeros, contradictory bounds, vacuous and improper cavities,
   narrow intervals and extreme tails in float32/64. Define failure behavior
   and 10–100× scale cases. Include a case where a small damped step misleads.

## Design & Guardrails

- Change paths in `docs/ARCHITECTURE.md` are New factor or rule family and
  Runtime numerical or status invariant. Record the mathematical contract
  for message, ledger, readout and solver. Keep production claims in
  `docs/LIMITATIONS.md` unchanged until the corresponding path ships.
- Independent host oracles only. JIT, flooding/scheduled, single/vmap and
  current/legacy persistence are N/A for this derivation. Production parity
  belongs to cgir-zmb5 and cgir-01n4.

## Notes

**2026-12-16T05:05:27Z**

Which correction prices an interval once? Match the scalar tilt and Gaussian separator moments, retain the truncated entropy, and add log(site integral / tilt mass) to the Gaussian-with-sites energy. The conditional entropy on remaining coordinates cancels. Local D13 §§4–5 and D15 §§1–3, high confidence. Before production work, cap well-scaled arithmetic errors at 256 eps, normalized update residual at 64 eps, mean and covariance approximation errors at 1% of half-width and half-width products, Pearson error at 0.01 and evidence cost error at 0.01 nat/site on D15 and a 12-step AR(1) example. These qualify fixtures only.

**2026-12-16T05:19:03Z**

D15a and its independent host checks are complete. Errors in the first command and correlations stayed inside the predeclared bounds. This is a reference, with native execution assigned to cgir-zmb5 after cff-94mg. Documentation checks, 24 focused tests, tk dep cycle and diff checks passed. Complete stacked dashboard at 7c2b48b passed 3,697 tests in 627.669 s. New cases took 32.271 aggregate seconds, with 23.493 in two adaptive Colony retry cases. Preserve coverage while reusing compilation where possible.
