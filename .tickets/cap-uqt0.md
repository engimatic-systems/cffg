---
id: cap-uqt0
status: closed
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

**2026-12-30T13:14:29Z**

Compare fresh builds, DATA rebinds and mixed Colony spawns against serialized unreserved oracles. The audit reproduced one admission defect. A cached cyclic graph accepted an explicitly unavailable two-pass schedule, and reserve changes could be ignored. cw-68yx fixes both.

Extended the existing spawn match by two net source lines. The compatibility key includes precision, schedule, observed-data policy and normalized reservation. No new cache or incremental compiler. The measurements justify retaining live engines for data changes.

Against `wave2/03-cwp-zxso`, `src/cffg/` has +8 / −6 lines (net +2). No file moves. Core totals 58042 nonblank, non-comment Python lines excluding Studio, below the 100k–120k soft ceiling.

Runtime numerical or status invariant and New IR field audit. Ordinary host and JIT, auto and flood, single and vmap, registry replacement, parameter owners, hub masks, alternate engines, outer derivatives and archive rebuilds. Existing members keep their engine. No IR, permission default or checkpoint format change.

Validation — JAX_ENABLE_COMPILATION_CACHE=0 uv run pytest -qs -m "slow or not slow" tests/test_reuse_audit.py passed all 4. Both precisions at 1, 16 and 100 repetitions, zero retraces at 100 under jax.no_tracing(). See notes/benchmarks/schedules-and-colony.md §7 for latency, traces, XLA builds and RSS. 10 related tests passed. Dashboard --run-suite passed 4,214 with 3 skips in 379 s. Docs and dependency checks passed.

Next is cff-464o. Timings are local observations, not cross-machine thresholds.
