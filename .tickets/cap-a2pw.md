---
id: cap-a2pw
status: open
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

- Compare a 1/3/7-tick system with an explicit event trace, then introduce
  an early termination and a late observation in the same interval.
- Specify which events can be admitted, rejected or replayed. Establish
  stable tie handling for simultaneous triggers and shared writes.
- Verify held commands, posterior odds, FE ownership, counts and restart.
  Include sparse impossible events, gaps, f32/f64, ten components and
  100× horizons. Measure latency and memory relative to two-rate execution.
- Demonstrate that memory does not require enumerating a full least common
  multiple of large coprime periods. Report implementation costs even when
  the result recommends retaining the simpler runtime.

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
