---
id: cwp-t43s
status: open
deps: [cff-16sy, cff-7i74, cff-03s5]
links: []
created: 2026-12-23T20:57:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-4ya5
tags: [wave4, persistence]
---
# Carry a sparse controlled fast model through slow changes without dense expansion

## Why / Capability

The dense two-clock reference has no sparse action-conditioned fast kernel. An
agent needs fast feedback, a slow context and executed controls even when the
state cannot be flattened.

## Acceptance Criteria

- Bind a declared sparse controlled subgraph to the common clock, with slow
  context affecting motion and a preference. Preserve joint context and state
  through interruption and update from applied actions. No Python posterior
  handoff or duplicate hierarchy engine.
- Compare with a small explicit product-state reference by elimination. Test a
  later cue reversing the next fast action while the slow commitment persists.
  Check one contribution per reading, fast and pending slow statistics, goal
  terms, total ledger and restore.
- Accept a new reading at zero elapsed time. At one or k forced steps
  match explicit unrolling. Use fixed-shape sparse sweeps, O(k K D) for
  degree D. Vary k within capacity without retracing or dense powers.
  Restore mid-gap. Never invent observations, decisions or action counts.
  Account for informative duration and any inferred transitions explicitly.
- At 2,048 states and 16 actions audit compilation, step, backward messages,
  planning, learning and checkpoint for hidden quadratic arrays. Include
  missing and impossible inputs, vacuity, f32/f64 and 100× periods. Exercise a
  failed last tick with unchanged keys.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family, Derived component coordinate and Learnable or
  checkpoint feature. Reuse cff-16sy and the cap-ttwq phase transition
  including holds and observed stops. Hierarchy is the dense discrete
  reference. Test host/JIT, flooding/scheduled,
  current/legacy and single/vmap on supported kernels.
- Use typed graph ports. Routes, coordinates and safety decisions remain
  downstream.
