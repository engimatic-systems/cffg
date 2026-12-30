---
id: cap-ttwq
status: closed
deps: [cap-toqt]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [time, wave15]
---
# Schedule declared components independently on a shared tick grid

## Why / Capability

Model authors should be able to declare the schedule of each compatible
component, including siblings that share a rate, without editing the engine
or selecting an inference kernel.

## Acceptance Criteria

- Schedule sensing, inference, command renewal and learning independently
  on Template components via Engine phases. Declare held, consumed or
  absent inputs. Keep one-rate defaults and fixed-ratio Hierarchy valid.
- Prove two rates and more than two components. Use a fast sensor and
  controller plus two independent slow consumers. Hold one output while
  evidence still changes beliefs. Change declaration order without changing
  results. Repeat with a shared parameter and one identifiable observation.
- Check offsets, co-firing, holds, interrupts and retries against unrolling.
  At zero elapsed time accept a new reading without advancing dynamics.
  Match one and many forced ticks without crediting unissued actions.
  A reading can inform many variables. Its likelihood and counts enter once.
- Check exact zeros, vacuous inputs, float32/64, 10× components and
  100× ticks. Track peak carry, compilation and per-tick work. Reject
  inconsistent causal orders before the first action. Restore mid-phase
  without changing keys, FE owner totals, learned counts or next action.
- Exercise a controlled fast subgraph outside the dense five-factor
  Hierarchy shape. Retain that path as a categorical reference or proven
  specialization. Share the causal schedule with duration and termination
  updates. A held decision must not suppress evidence or preemption.
- Implement a shared phase transition for Engine, both rolling families
  and Hierarchy. Use the same code for holds, observed stops and later
  sparse controls. Verify public imports and a saved Template. cap-sflr
  owns lazy facade additions. Keep existing public entry points usable.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence).
- Start with `cap-toqt` and fixed parameters; caller binds declared rates,
  keeping callbacks outside compiled graphs (`cap-a2pw` tests wider clocks).
- New IR field and Runtime numerical or status invariant (`AGENTS.md` standing
  surfaces; document unsupported consumers).

## Notes

**2026-12-23T20:59:51Z**

Which hybrid-aif idea transfers? At 1ec05fb8, composition/runner.py holds a slow task wholesale. Reuse the separation of static topology, dynamic parameters and external carry. A skipped slow decision must still allow new evidence and an interrupt. High confidence in the behavioral distinction. Check the tick-eight override on both topologies.

**2026-12-27T08:39:18Z**

Pre-code design check — New IR field / Runtime numerical or status invariant. Extend ClockSpec and TickCursor with periodic phases, buffered input ownership and held output state. Engine.run_tick binds only due work, coalesces coupled inference in the existing solver and publishes readouts and pooled learning once. Reuse this transition for rolling holds and the D16 period boundary. No alternative numerical scheduler or parallel world runtime.
Probes — vm/schedule_program._restricted_sweep cannot certify arbitrary subsets. Keep coupled likelihood and signed FE owners in one solve, skip wholly idle solves. vm/learn.accumulate pools sources per posterior and agents/colony.accumulate demonstrates staged publication. Move reusable observation ownership below agents and retain deferred updates against frozen parameters. High confidence from the two source traces. Validate serialized and scoped declarations, both agent families, current/legacy recovery, auto/flood, host/JIT solves and independent vmap members. Check sparse zeros, vacuous, missing, repeated, interrupted, zero-time, dual-precision and scaled schedules.

**2026-12-27T08:52:26Z**

Implemented component rates, source buffering, categorical readouts, held commands, interrupts and deferred learning. Co-firing work uses one certified graph solve. No arbitrary masking of solver stages. Rolling and D16 observations remain single-use. Next cap-t93p derives the renewal boundary from the applied option.
201 focused tests plus 2 explicit slow cases. 200 live ticks, 4/40 components, one Engine/program each, build plus warm 0.90/1.71 s, 0.57/1.02 ms per subsequent tick, peak sampled state arrays + serialized cursor 2,282/17,714 bytes. Full dashboard 3,997 passed in 339s, exit 0. Docs, DAG, whitespace checked.
