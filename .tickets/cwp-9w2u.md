---
id: cwp-9w2u
status: open
deps: [cap-fffn]
links: [cap-toqt, cwp-sn63, cwp-wgcm]
created: 2026-12-23T20:50:50Z
type: feature
priority: 3
assignee: coopwilliams
tags: [time, wave2, parked]
---
# Replay a bounded window for delayed observations without rewriting actions

## Why / Capability

A reading captured at t can arrive after other observations and controls. Give
a modeler a bounded alternative to dropping it or pretending it describes the
present.

## Acceptance Criteria

- Declare lag, effect on pending learning and accepted timestamp range.
  Compare a delayed reading with the chronologically unrolled posterior at
  receipt, conditioned on the actual applied controls. Keep the record of what
  was known and decided before delivery intact.
- Replay within the window once. Reject conflicting duplicates, evicted
  packets and retroactive changes to finalized updates atomically. A different
  projected or corrected learning law needs its own reference.
- Use a fixed alarm trace as in cff-7i74. Preserve information in a stop
  acknowledgment without counting the delayed alarm again after restart.
  No runtime option controller is required for this control.
- Restore during replay. Verify ownership, joints, signed FE for the same
  window, pending state, future decisions and random streams. Include empty,
  vacuous, sparse and impossible events, f32/f64 and 100× the lag with bounded
  carry.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature and Runtime numerical or status invariant.
  Check host/JIT, flooding/scheduled on the reference, single/vmap for
  supported agents and current/legacy migration.
- Contrast with an on-time reading about the past in cwp-sn63. No time travel
  in the environment.
