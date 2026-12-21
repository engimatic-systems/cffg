---
id: ct1r-ul0i
status: closed
deps: []
links: []
created: 2026-12-12T21:12:49Z
type: bug
priority: 1
assignee: coopwilliams
tags: [planning, validation]
---
# Reject unsupported planning evaluators and uncertainty modes before execution

## Why / Capability

Tier 1 audit 5.7. A converged planning run can silently omit the evaluator
or uncertainty treatment the modeler requested.

Use `build_rollout("case", steps=1, epistemic_b=True, ...)` with d=[0.4,0.6],
A=[[0.8,0.1],[0.2,0.9]], c=[0.7,0.3], uniform binary habits and identity
and swap transitions. Add `parameter_message="mu3_is_v1"` or an unknown
name to the single P-substitution on tm1. After JSON round-trip both run
without a key, with zero mu3 groups, empty diagnostics and the control FE
of 0.354145. Unknown `parameter_uncertainty` on obs1 silently selects fixed A.

## Acceptance Criteria

1. Reject unsupported evaluators on `transition_mixture`, including the
   observation-only mu3 option, and unknown uncertainty modes on transitions
   and `matrix_cat`. Name the factor, option and value before execution.
   Valid normalized arrays must never mask an invalid declaration.
2. Check direct compilation, JSON reconstruction, bundle admission and Colony
   structure reuse. Preserve conflict diagnostics, repeated identical details,
   opaque metadata and valid model hashes (cff-gvch).
3. Verify fixed and Dirichlet observations, keyed mu3 with diagnostics
   (cff-iwgl), learned goals and analytic transition novelty (cff-fk2u).
   Check compiled groups, FE and status. Include sparse fixed support, invalid
   count proposals, float32/64 and repeated factors at 10× scale.

## Design & Guardrails

- Follow **New IR field** for existing declaration semantics in
  `docs/architecture/README.md`. Check `core/validate.py`, JSON/hash and scoping,
  `specialized/discovery.py` before consumption and packing/assembly
  (cff-edoz). Preserve serializer scope. No new transition estimator.
- Host admission precedes JIT, flood/scheduled and single/vmap execution.
  Runtime kernels, incoming messages and current/legacy checkpoints are N/A.
- Extend `tests/test_constraint_details.py` and `tests/test_mu3.py`.

## Notes

**2026-12-20T04:33:57Z**

Discovery checks P-substitution options before consuming transitions. Retained validation of duplicate details and opaque metadata, including serializer scope. 34 focused constraint and mu3 tests passed with three opt-in slow tests deselected.
