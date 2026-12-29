---
id: cap-uqt0
status: open
deps: [cap-sflr]
links: [cff-6lri, cff-1710, cwp-zxso]
created: 2026-12-23T20:09:47Z
type: task
priority: 2
assignee: coopwilliams
tags: [compiler, wave2]
---
# Make compiled reuse and invalidation observable across Engine and Colony

## Why / Capability

A modeler changing a measurement or learned parameter between ticks should
know what changed, which executable remains usable and why a rebuild occurs.
Separate structural identity from data-dependent inference eligibility.

## Acceptance Criteria

- Instrument one Engine and mixed Colony with fresh builds, repeated binds,
  tied parameter changes, supported reserve resizing and topology edits.
  Compare each result to an independent rebuild from the serialized model.
- Report what survives each edit and what invalidates it. Measure host
  setup, JAX retraces, resident memory and latency over 1×, 16× and 100×
  runs. Separate process-local reuse from a persistent compilation cache.
- Preserve owner keys, compiler permissions and failure isolation. No stale
  masked evidence, leaked parameter update or cross-member state reuse.
  Include float32/64, exact zeros, impossible and missing readings.
- **Audit-only by default:** measure before mutating; do **not** introduce a
  speculative incremental recompiler or new cache layer without a measured
  bottleneck justifying its complexity. Prototype the smallest safe
  invalidation boundary only if measurements show material work to remove.
  A clean rebuild must remain available as an oracle.
- Reuse one eligibility explanation from `cap-sflr`. Consolidate competing
  cache decisions or document why their invalidation semantics differ.
  Own repeated retrace / invalidation benchmarking here (keeping `cwp-zxso`
  focused on address stability and actual buffer sizing).
- Audit registry revisions, observed_hubs masks, Colony spawn, alternate
  engines and outer derivative caches. Demonstrate invalidation after a
  registered implementation changes and reuse after a data-only bind.
  Retire throwaway layout rebuilds only after measuring them.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Architecture rows Runtime numerical or status invariant and New IR field
  for the identity audit. No new IR field is implied. Exercise host/JIT,
  flooding/scheduled and single/vmap. Current/legacy restores must rebuild
  without saved executable state. cwp-zxso owns addressing and reserved
  capacity measurement. cff-6lri owns expanded batching coverage.

## Notes

**2026-12-23T20:59:51Z**

When can a compiled model survive a change? Follow hybrid-aif 1ec05fb8 composing-systems.md for parameter and carry separation. Check CFFG public admission, mask-dependent dispatch and rebuild parity before reusing an executable. High confidence on the distinction, costs to measure.
