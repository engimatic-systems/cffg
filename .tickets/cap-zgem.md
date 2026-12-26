---
id: cap-zgem
status: open
deps: [cap-wy3h]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 2
assignee: coopwilliams
tags: [hybrid, wave15]
---
# Carry a bounded mode-preserving Gaussian bank through prediction and restore

## Why / Capability

After an explicit positive decision in cap-wy3h, preserve a bounded set of
conditional Gaussian histories through one rolling prediction and update.
A negative research result closes or rescopes this work without promotion.

## Acceptance Criteria

- Declare opt-in total K and read out mode IDs, log weights, means and
  covariances. Cover odd K and deterministic ties. Reject insufficient
  capacity for live modes before commit. A forbidden path remains absent.
  A reachable destination can regain mass. Preserve physical regime IDs.
  A merged component has no unique ancestral path.
- Keep legacy behavior for one history per regime. Match exhaustive
  inference only for exact switching, conditionally linear Gaussian paths
  when every path has fit throughout. Preserve source motion, observation
  and destination order on D23. Reproduce reversal and delayed-fix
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
- Replace duplicate serial branch evaluation in regime_filter when parity
  holds. Preserve one-per-regime cost and behavior on the default path.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Architecture rows Derived component coordinate, New IR field and Learnable
  or checkpoint feature. Audit validation, hash, compiler, runtime, readouts,
  schemas and Studio visibility together. Arena remains reconstructible.
- Compare host/JIT and single/vmap for supported batches. Check both
  flooding/scheduled on the reference, including signed ledger terms.
  No graph-wide bound or unsourced backward projection.
