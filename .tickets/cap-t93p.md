---
id: cap-t93p
status: closed
deps: [cap-ttwq]
links: []
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [time, wave15]
---
# Derive action-dependent hold lengths and resume a command in progress

## Why / Capability

Choosing a short probe or a long maneuver changes when the next decision
is due. A longer commitment must still allow new evidence and fast control.

## Acceptance Criteria

- Derive the semantics of a positive integer duration attached to a named
  action. Resolve an override using the applied action. The
  interval is [t,t+d), with d transitions and the next decision at t+d.
- For durations 1, 3 and 17 prove no extra transition at either endpoint.
  Compare mixed duration sequences with an explicitly unrolled reference.
  A one-tick duration reproduces the legacy trace. Reject zero, negative,
  nonintegral or overflowing values without mutating the state.
- Measure belief updates during holds and a single disposition at expiry.
  Check that planning a longer option does not gain free elapsed time.
  Compare at a common physical horizon, stating any truncation convention.
- Restart immediately before and after expiration, retry a failed last tick
  and inject a changed command. Check phase, keys, joint belief, statistics,
  FE terms and next decision. Include impossible and missing observations,
  f32/f64, sparse support and 100× holds without growing retained history.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Share one binary termination-gate schema with cff-7i74 ahead of cwp-7sud (zero throwaway counter class).
- Extend the cap-ttwq phase transition once. Run a controlled Engine model
  outside Hierarchy and check a dense reference. Both rolling families
  share the event logic. cff-7i74 owns observed endings and cwp-7sud
  latent hazards. Domain policy stays downstream.
- Architecture rows New IR field and Learnable or checkpoint feature.
  Exercise host/JIT and current/legacy archives, flooding/scheduled on
  unrolled references and mixed-phase isolation in supported vmap paths.

## Notes

**2026-12-27T08:53:44Z**

Pre-code design check — New IR field and Learnable or checkpoint feature. Extend the existing Component and shared phase transition with one deterministic binary TerminationGate over named applied options. Derive age and deadline from one half-open interval in PhaseState. Reuse the same due/stop branch for Engine, rolling and D16, without another counter, policy selector or solver. Forecast at a fixed physical horizon, censor the final unfinished interval and keep deterministic expiry out of the likelihood. Observed endings extend the gate in cff-7i74.
Check schema, hash/scoping, saved declarations, current/legacy recovery, host phases over JIT auto/flood, independent vmap below host selection. Exercise invalid durations and overflow, exact-zero support, missing/impossible endings, retries, both precisions and 100× holds.

**2026-12-27T09:03:53Z**

Implemented TerminationGate on the shared PhaseState, D26 and a fixed-horizon option forecast. Length follows the applied option. A fresh primitive and reading are still accepted each tick. A changed option requires a boundary. Next cff-7i74 extends the gate with observed endings after cap-fffn.
148 focused cases, clocked and legacy paths. Verified f32/f64 auto/flood ledgers against 21 primitive steps, 100 long holds, vmap isolation, retries and restore of counts, choices and PRNG. uv run python tools/dashboard.py --run-suite passed 4,009 in 328s. Docs, DAG and whitespace checked.
