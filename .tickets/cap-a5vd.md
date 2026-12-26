---
id: cap-a5vd
status: open
deps: [cap-zgem]
links: [cap-wy3h, cwp-f4cu, cap-toqt]
created: 2026-12-23T20:09:47Z
type: feature
priority: 2
assignee: coopwilliams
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
  losses, decisions and predictions with cap-hn8q’s fixed oracles. Any
  scored task on the implementation needs a new four-tool study.
  Exercise NEG, impossible and missing inputs, near-singular and vacuous
  states, float32/64 and 10–100× scale. Require complete failure provenance.
- Document which consumers support the bank. Keep scalar projections
  explicit and preserve exact one-per-regime behavior when selected.
- Marginalize storage slots within each physical regime. Duplicating a
  component and splitting its weight leaves scores and counts invariant.
  One regime implies zero regime MI even with separated components.
  Bound mixture entropy or check by quadrature. Flag unresolved rankings.
  Collect lagged cross moments before merging unless preserved exactly.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Architecture rows Derived component coordinate and Learnable or checkpoint
  feature. Test host/JIT, flooding/scheduled on oracle graphs, single/vmap
  where supported and current/legacy restore. No claim of general smoothing,
  global BFE bounds or backward messages without a separate derivation.

## Notes

**2026-12-23T20:52:34Z**

Which latent earns information? D05 conditions on physical regimes. Mixture entropy within a regime must include all its slots. See Kolchinsky & Tracey (https://arxiv.org/abs/1706.02419). High confidence in the identity. Sharp enough bounds for decisions remain experimental.
