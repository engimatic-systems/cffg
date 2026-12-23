---
id: cap-zgem
status: open
deps: [cap-hn8q]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-wy3h
tags: [hybrid, wave15]
---
# Carry a bounded mode-preserving Gaussian bank through prediction and restore

## Why / Capability

After an explicit positive decision in cap-hn8q, preserve a bounded set of
conditional Gaussian histories through one rolling prediction and update.
A negative research result closes or rescopes this work without promotion.

## Acceptance Criteria

- Declare opt-in total K and read out mode IDs, log weights, means and
  covariances. Cover odd K and deterministic ties. Reject insufficient
  capacity for live modes before commit. Never revive zero support.
- Keep legacy behavior for one history per regime. Match exhaustive
  inference when all live paths fit. Reproduce reversal and delayed-fix
  posterior references for scalar and correlated vector states.
- Validate symmetry at dtype scale before symmetrizing. Exercise improper
  messages, all-impossible branches, missing data, float32/64 and 100×
  wider states or horizons. Reject indefinite or nonfinite results loudly.
- Place the bank and approximation metadata in persisted state. Restore
  midway with matching weights, moments, FE, key and next update. Verify
  current/legacy migration or explicit rejection with pre-restore state intact.
- Record local reduction cost separately from graph FE. Define statuses,
  support failures and bounds. Gate unsupported planning or learning consumers
  explicitly until cap-a5vd, without changing today's default behavior.

## Design & Guardrails

- Architecture rows Derived component coordinate, New IR field and Learnable
  or checkpoint feature. Audit validation, hash, compiler, runtime, readouts,
  schemas and Studio visibility together. Arena remains reconstructible.
- Compare host/JIT and single/vmap for supported batches. Check both
  flooding/scheduled on the reference, including signed ledger terms.
  No graph-wide bound or unsourced backward projection.
