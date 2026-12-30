---
id: cwp-xbdp
status: open
deps: [cwp-ploz, cff-7i74]
links: [cap-a2pw, cwp-c3cs]
created: 2026-12-26T06:02:08Z
type: feature
priority: 3
assignee: coopwilliams
tags: [wave2, time, scheduling, parked]
---
# Let accepted beliefs set the next component schedule while all regions stay resident

## Why / Capability

A model that changes its mind about what matters should be able to change the
rhythm of its work even with every region in memory.

## Acceptance Criteria

- Serialize a finite menu of future periods, offsets, and allowed phases per
  component. Hash the finite rate menu into `ClockSpec.identity` and
  checkpoint the next effective selection and effective tick separately
  (preserving `check_filter` single-use feedback and `_period` credit
  boundaries). A converged model result selects the next schedule through a
  declared rule. Hold it fixed inside a solve. Specify ties, conflicting
  requests, effective boundary, expiry, preemption, override, and recovery.
- Vary sensing, inference, renewal and learning separately. Switch one role
  while siblings keep their clocks. Show a remote observation can change the
  next due time in a connected model. Check independent and neutral controls.
  A constant choice must recover the fixed schedule.
- Keep an always-reachable path for interrupts and fresh evidence. Bound
  deferral and prevent starvation. Distinguish unsampled, missing, pending and
  held. Preserve elapsed dynamics, survival and applied actions across zero
  and many transitions. A sleep cannot count as a solved update.
- Compare due sets, accepted actions, beliefs, signed owners, key streams and
  pending and final counts with explicit unrolling under the same law. Price
  informative timing once. Test concurrent requests and near-tie changes
  without same-boundary feedback or duplicate updates.
- An agent choosing its own wake from known history adds no evidence.
  Reproduce the external arrival versus forced wake case in D25 §3.
  A learned latent gate keeps its probability mass inside the model.
- Restore on each side of a switch. Roll back rejected or failed changes.
  Include f32/f64, zero and vacuous support, contradiction, exhausted and
  divergent solves, 10× components and 100× events. Record work, memory and
  retraces under bounded shapes.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Keep all regions resident. This is independent of local solver skipping
  (cwp-c3cs) and inferred segments (cwp-wgcm). No external policy callback.
- New IR field and Runtime numerical or status invariant. Cover Engine and
  RollingAgent (categorical, Gaussian and scheduled two-rate), host/JIT,
  flooding/scheduled, single/vmap with different due sets and current/legacy
  checkpoints. Use frozen Hierarchy only for fixed-clock D16 comparisons.
  Require per-lane state and ledger isolation. Measure actual work instead
  of inferring savings from a lane mask.
