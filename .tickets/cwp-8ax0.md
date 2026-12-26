---
id: cwp-8ax0
status: open
deps: [cff-mmgo]
links: []
created: 2026-12-23T21:09:25Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave3, learning]
---
# Bound parameter rejuvenation and preserve the target on window eviction

## Why / Capability

A full-history Metropolis move becomes more expensive at every step. A fixed
window must specify exactly which posterior its incoming weights and moves
target.

## Acceptance Criteria

- Support an explicit lag L and move_steps > 0 with O(L) storage and replay
  per tick at fixed model and particle count. Distinguish a sliding target,
  sufficient full-history summary and approximate lag. Derive the log_evidence
  normalizer for each. Use D06d full evidence only when justified.
- With equally weighted ±1 means, unit noise, readings 1 then 0, L=1, ESS
  threshold .01 and rejected first moves, the sliding pre-move odds must be
  1:1 after eviction. Full history gives exp(2):1. Check the eviction through
  save and restore.
- Address both unresampled downdates and post-resampling genealogies. A lost
  alternative cannot be restored by dividing a weight. Rebuild state against
  the declared incoming boundary for accepted moves. Preserve ancestor copies
  and keys on rejection.
- Compare tracking and ESS under shifts, sparse support, missing and
  impossible readings, f32/f64, 10× particles and 100× the lag. Exercise
  failure at eviction. Report degeneration and nonfinite proposals explicitly.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature. Test host/JIT, flooding/scheduled state
  inference, single/vmap with member keys, current/legacy reload. Require
  explicit migration among full, windowed and move_steps=0 formats.
- Preserve full-history moves as a separate baseline. cff-wgf9 can test
  uncertain responses without evicting any evidence.
