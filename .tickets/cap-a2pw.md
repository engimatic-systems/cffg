---
id: cap-a2pw
status: in_progress
deps: [cff-7i74]
links: [cwp-xbdp]
created: 2026-12-23T20:09:47Z
type: task
priority: 2
assignee: coopwilliams
tags: [time, wave2]
---
# Qualify additional independent clocks and deterministic event ordering

## Why / Capability

Test where a wider clock model earns its complexity. Reproduce the two-rate
proof with three or more distinct rates and events supplied by the caller.

## Acceptance Criteria

- **0-core-LOC qualification over shipped `ClockSpec`/`Rate` (`core/clock.py`,
  `core/phases.py`):** Qualify `1/3/7` AND **large coprime periods** (e.g.
  `13/17/19` or `101/103/107`, since `lcm(1,3,7)=21` barely tests non-LCM
  allocation) with an explicit event trace and early termination.
- Verify admitted vs. rejected events (confirming `TickCursor.stage` accepts
  matching delayed copies while rejecting fresh stale readings — bounded
  delayed-packet replay lives strictly in `cwp-9w2u`) and stable canonical
  tie handling for simultaneous triggers and shared-write rejection.
- Verify held commands, posterior odds, FE ownership, counts, and restart.
  Include sparse impossible events, gaps, `f32`/`f64`, ten components, and
  `100×` horizons. Measure latency and memory relative to two-rate execution.
- Demonstrate $O(\text{components})$ memory without enumerating a joint LCM
  cycle. Do **not** add new IR or runtime code unless qualification exposes a
  concrete failure in `core/phases.py` or `core/clock.py`.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Test one logical order. Wall-clock concurrency, callback selection and
  process management belong to Aelfrice.
- Architecture rows New IR field and Runtime numerical or status invariant.
  Cover host/JIT and current/legacy carry. Compare flooding/scheduled on
  unrolled oracles and single/vmap where the consumer supports batching.
- Expand supported models only with evidence of correct replay and a real
  use case. Preserve the common one-tick default.

## Notes

**2026-12-31T01:55:16Z**

Pre-code design check — New IR field / Runtime numerical or status invariant. Qualify the shipped ClockSpec, Rate, TickCursor, Engine.run_tick and Learnables with no runtime, IR, solver or serialization change. Reuse the existing three-sensor window, packet, cursor round trip and signed ledger helpers. Compare 1/3/7 and 13/17/19 traces with explicit clock-free bindings and an independent two-state sum, including a held option, early stop, tied arrivals, no-observation gaps, deferred counts, retry and mid-hold restore. Validate current and legacy cursor formats, matching late copies versus fresh stale readings, canonical tie order, conflicting writers, sparse infeasibility and atomicity. Compare f32/f64 with dtype-aware residuals, flooding/scheduled, host/JIT and staged Colony lanes against single execution. Check ten components, 100× duration and large coprimes against direct residue counts and carry size. Measure stage latency and memory relative to two rates with the same workload. No inner solve or damping change. No LCM calendar, new delayed-packet inference or new core code. Test-only qualification, nothing to delete from src.
