---
id: cwp-1kt5
status: open
deps: [cwp-mm2t, cap-uqt0, cwp-v9kp]
links: [cff-4ya5]
created: 2026-12-26T06:02:08Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave4, regions, residency]
---
# Request and restore regions from a persistent model under a memory limit

## Why / Capability

A model should be able to bring back a region because of a distant clue or a
changed cost, even if only part of its graph fits. Prove this first with fixed
phase rates.

## Acceptance Criteria

- Encode the request in the graph. Preserve a reachable joint boundary and
  route new evidence while a region is away. Reproduce D25 §4 with equal
  unaries, .9 versus .1 need and opposite requests. Change only cost at .5 to
  reverse the choice. The host enforces a declared capacity rule.
- Distinguish request, acceptance or denial, loading and availability. Handle
  simultaneous requests, preemption, a stale load and a clue received during
  restore. Unseen, evicted, removed and unused slots must differ. No eviction
  may silently drop uncertain state or pending evidence.
- Use serialized region identity and versioned data. Restore joint support,
  evidence ownership, clocks, statistics, parameters, pending choices and keys
  atomically. Compare signed terms, outcomes and subsequent learning against
  an all-resident run. Invalidate on a boundary or parameter change.
- Bind every summary to its parameter versions and owned credit. Update a
  tied parameter elsewhere while this region sleeps. Restore observation
  masks, clear stale inferred zeros and revalidate before the next read.
  Preserve pending and finalized updates under noninvertible learning.
- Demonstrate an actual release and reload of unequal regions. Bound resident
  host and device bytes including buffers, transfers and overlap. Report
  archive, separator, compile and cold and warm costs independently. Grow the
  archived set 10–100× at a fixed active limit. A mask alone fails.
- Handle insufficient capacity, unsupported cuts and interrupted or corrupt
  reads without partial commit. Recompute or expand when affordable, otherwise
  fail explicitly. Test f32/f64, zeros, vacuity, conflicting data and failed
  solves. Retry and restart must agree with uninterrupted execution.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Use bounded compiled shapes. Prove any padding inert in support, writes,
  diagnostics and scalar and detailed FE. No stale scatter to a live edge
  or invalid precision from unused Gaussian or EF slots.
- Keep the logical model fixed during a transfer. Separate edits (cwp-mm2t)
  and cadence (cwp-xbdp). No application labels or host-side inference.
- Derived component coordinate and Learnable or checkpoint feature. Verify
  host/JIT, flooding/scheduled, isolated single/vmap lanes and current/legacy
  reload. Keep physical I/O outside compiled kernels.
