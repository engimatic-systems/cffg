---
id: cwp-c3cs
status: open
deps: [cap-uqt0, cwp-ploz]
links: [cwp-xbdp]
created: 2026-12-23T21:01:26Z
type: task
priority: 2
assignee: coopwilliams
tags: [topology, wave3]
---
# Measure local updates on a connected graph with mixed inference methods

## Why / Capability

A local edit in a large connected model might force all components through a
costly solver. Measure what must change and what can lawfully be reused.

## Acceptance Criteria

- Compose dissimilar exact and approximate regions, a shared separator and an
  optional probe. Compare independent, neutral and genuinely coupled models.
  Vary one local mask, parameter and goal separately. Record eligibility,
  affected dependencies, solver iterations, retraces, working set and p50/p99
  time.
- Check fresh whole solves against reuse at the same fixed point assumptions.
  Prove any skipped region has unchanged inputs, boundary messages and
  evidence accounting. Exercise a cycle needing revisits. Preserve support,
  normalized residuals, FE owners and truthful global status.
- Inject a failed local update. Attribute it without treating an invalid joint
  as a partial success. Verify untouched independent members and rollback.
  Include missing and impossible inputs, f32/f64, 100× regions and restore
  after a structural edit.
- Only introduce local scheduling on a measured need with an equivalence
  oracle. Compare a dependency-ordered schedule and the current whole solve,
  documenting when a cold run remains necessary.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant. Check host/JIT, flooding/scheduled,
  single/vmap when applicable and current/legacy reconstruction. Use compiled
  topology and ScheduleProgram.
- No parallel scheduler or wall-clock service. cff-4ya5 repeats this on the
  large sparse and assignment composition.
