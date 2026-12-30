---
id: cap-uqt0
status: in_progress
deps: [cap-sflr, cw-68yx]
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

**2026-12-30T13:04:14Z**

Pre-code design check — Runtime numerical or status invariant and New IR field identity audit only. Instrument current Engine and Colony operations in tests against a fresh serialized rebuild. Use existing bound schedule and dispatch explanations, registry snapshots, process-local no-tracing guards and measurements with persistent cache disabled. Compare host setup, execution latency and resident bytes at 1/16/100 repetitions. Cover changed DATA, owners, topology, masks, capacity, precision, invalid inputs and isolated failure. Include single/vmap, host/JIT, flood/scheduled and archive restore paths. No new IR, numerical rule, production instrumentation or speculative cache.

**2026-12-30T13:04:14Z**

Which changes invalidate executable reuse? High confidence source inspection. agents/colony.py:46–119,178–244 compares structural declarations, x64 and registry identities and checks resolved learning plans. Batch keys add state signature and hard-port mask. vm/observed_hubs.py:45–117 caches mask, not label. vm/engine.py:205–208,439–460,617–623 selects schedule alternates over one arena. vm/outer_coordinates.py:72–97 keys exact supports, vm/outer_kernels.py:62–125 separates local plan misses and shared derivatives. Verify with actual callback replacement, fresh oracles, cache-disabled warm no-tracing tests. Inspect mutable Colony configuration, bundle and interval re-resolution before considering changes.

**2026-12-30T13:05:14Z**

Measured a cached two_pass admission bypass and stale capacity. cw-68yx corrects the existing match in this PR before the audit. No cache added.
