---
id: cwp-f4cu
status: in_progress
deps: [cwp-sn63, cff-0a1g, cw-aqlj]
links: [cap-a5vd]
created: 2026-12-23T20:54:11Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave2, hybrid, learning]
---
# Learn regime transitions alongside affine coefficients from a joint boundary

## Why / Capability

A rolling switched plant can adapt its affine law while remaining unable to
learn how often regimes change. Give the transition matrix a single persistent
learner owner.

## Acceptance Criteria

- Bind a Dirichlet regime transition and centered MNIW plant without an
  externally writable alias. Compute joint source–destination credit after the
  informative reading and the correct cross moments for the applied control.
  Score forecasts before learning and update both owners atomically.
- Compare to a tiny switching path enumeration and a frozen-matrix control.
  Distinguish approximate fractional updates, filtered and smoothed targets,
  and early projection error. Missing evidence cannot reinforce a prediction.
  No independent-marginal product.
- Verify zero transition support, all missing, vacuity, invalid owners,
  f32/f64 and 100× ticks. Interrupt between phases and reload. Match counts,
  action, objective, status and rollback after a failed sibling.
- Check a constant context with eight uncertain motor observations then
  one precise cue. Compare immediately committed MNIW statistics against
  pending context-conditioned moments and unrolled smoothing. Verify real
  float32 log weights on the device as well as float64 references.
- Retire the dynamic prior and transition collision for supported bindings,
  keeping conflicting writes invalid. Audit RegimeFilter.validate and its
  host float64 assumption. Document actual accumulation and storage dtypes.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature and Derived component coordinate. Check
  `core/gaussian_agent.py` validation and `agents/regime_filter.py` ownership
  through the unified `RollingAgent` lifecycle (`cwp-723z`). Preserve
  MU3/ordinary lifecycle separation. Host/JIT, current/legacy,
  flooding/scheduled on oracle and single/vmap where supported.
- Use current one-per-regime carry first. Check compatibility with cap-a5vd if
  promoted.

## Notes

**2026-12-30T16:32:08Z**

Pre-code design check — Extend the existing RegimeSpec filter transition with one dedicated matrix_cat Dirichlet LearnableSpec. Keep the single-reader, control and prior collision checks and remove public writes to this owned member. Condition each branch privately at its resolved address after ordinary Learnables.write. One pre-event normalized forecast feeds evidence, the joint and both staged owners. Share D16's informative-column test, preserve one Gaussian per destination and reuse the ordinary RollingAgent locked-feedback checkpoint without a second learner, IR, arena or smoother.

Change paths — Learnable or checkpoint feature and Derived component coordinate. Host rolling orchestration, JAX device log normalization for learned transitions and the same underlying Gaussian rules. Preserve frozen legacy carry and ordinary versus MU3 separation. No new flood/scheduled, single/vmap rule or solver, so compare those paths where supported. Check exact zeros, absent or uninformative evidence, invalid bindings, f32 tail revival and f64 path enumeration, 100× ticks, pending restart and failed sibling rollback.

**2026-12-30T16:32:08Z**

Independent probes — where to bind and which oracle distinguishes the update? Core dynamic inputs and compiler addresses permit a dedicated transition without exposing it to set_params. D16 §§4,6 stage normalized predictive columns, while Learnables.write uses expected log potential. NumPy enumeration of the two-regime fixture found joint-versus-product gap 0.19462, and eight ambiguous ticks followed by a cue gave immediate mass 4 vs pending 7.99979 on the first component. Compare augmented MNIW second moments with a full Gaussian trajectory conditional. High confidence in source audit and scalar witnesses. Production dtype and restart still require tests.
