---
id: cap-a5vd
status: open
deps: [cap-zgem]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-wy3h
tags: [hybrid, wave15]
---
# Use retained joint weights consistently for planning and learning

## Why / Capability

A filter with richer beliefs is of limited use if planning or learning
immediately discards the state–regime association. Use one authoritative
joint belief for prediction, decisions and realized sufficient statistics.

## Acceptance Criteria

- Derive when weighted branch statistics must be collected relative to
  merging. Use the joint histories and their observation-conditioned weights,
  including cross moments. Compare with exact enumeration before reduction.
- Recover a delayed decision after alternatives arrive in the same regime.
  Score both possible actions and log the approximation. A forecast or
  repeated proposal cannot train a parameter. Overrides use the applied input.
- Exercise reflected D12 histories and a case where the approximation
  changes the sign of a parameter update. Report the error and evidence
  scope before and after reduction and across candidate capacities.
- Verify interruption, retry, checkpoint and legacy compatibility. Compare
  losses, decisions and calibrated predictions on cap-hn8q at equal budgets.
  Exercise NEG, impossible and missing inputs, near-singular and vacuous
  states, float32/64 and 10–100× scale. Require complete failure provenance.
- Document which consumers support the bank. Keep scalar projections
  explicit and preserve exact one-per-regime behavior when selected.

## Design & Guardrails

- Architecture rows Derived component coordinate and Learnable or checkpoint
  feature. Test host/JIT, flooding/scheduled on oracle graphs, single/vmap
  where supported and current/legacy restore. No claim of general smoothing,
  global BFE bounds or backward messages without a separate derivation.
