---
id: cap-toqt
status: closed
deps: []
links: [cwp-9w2u, cap-a5vd, cwp-huea]
created: 2026-12-23T20:09:47Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [time, wave15]
---
# Define a shared logical tick and replayable observation ownership

## Why / Capability

A reading, a decision, an applied command and a learning commit can occur
at different times. Give them an unambiguous common integer order even
when a forecast spans multiple base ticks.

## Acceptance Criteria

- Specify model time, effective action interval, observation identity,
  capture and delivery ticks, phase and tie handling. Distinguish missing
  data, no event, stale data and a repeated delivery.
  Key by source, episode and sequence. Persist a bounded replay window or
  watermark. Reject conflicting duplicates and expired or out-of-order
  packets atomically until supported.
- Distinguish requested and applied options from each applied primitive.
  Unknown execution needs a declared latent model or a loud failure.
  Serialize causal rules and allowed schedules with the model. Bind external
  event times as data. A change in solver sweep order cannot move a tick.
- Assign distinct event IDs and shared evidence lineage. A stop can be an
  exogenous command, or reveal a safety observation. Declare which one.
  A delayed copy under a new ID adds no likelihood. Distinguish that copy
  from conditionally independent corroboration. Reject undeclared coupling.
- Extend the current one-rate rolling and two-rate categorical references.
  A model that declares no rates retains current results and call order.
- Round-trip the declaration through the template and the live cursor through
  checkpoint state. Restart before/after a decision and after an override.
  Match uninterrupted states, support, FE, counts, PRNG and next choice.
- Reject conflicting simultaneous writes, causal cycles without a declared
  joint solve or delay, and invalid timestamps before mutating any state.
  Prove rollback with a failing sibling and a successful retry.
- Test all-missing, impossible and sparse observations in both precisions,
  long gaps and 100× longer traces. No unbounded event log in live carry.
- Give Engine templates, unified `RollingAgent`, `Hierarchy`, and `cffg.goals`
  (`GoalProgress`, retaining one-based goal windows relative to activation) one
  reusable tick transition and cursor. `cwp-723z` consolidates rolling bindings,
  atomic writes, and Gaussian v2–v7 migrations. Keep typed payload checks local.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence). No second runtime, wall-clock barrier, callback, or solver
  message-order change.
- New IR field and Learnable or checkpoint feature (`AGENTS.md` standing
  surfaces; check validation, JSON/hash, edits, bindings, and replication).

## Notes

**2026-12-27T08:14:26Z**

Pre-code design check — New IR field / Learnable or checkpoint feature. Add an optional frozen clock declaration on Template carried through Arena. Use a single immutable host tick cursor for Engine, both rolling agents, Hierarchy and GoalProgress. Replace their independent increments. Validate one atomic delivery before binding DATA, keep source watermarks and explicit evidence origin, publish only with a successful solve. Keep payload checks in existing binders. No new solver, wall clock or executable callbacks.
Probe — Which duplicated paths? core/{serialize,validate,compose}, compact plate lowering and bundle rewrites must retain clock identity. Legacy default hashes and checkpoint manifests can stay unchanged. Stage cursor in agents/{_agent_checkpoint,_gaussian_agent_checkpoint,hierarchy_io}. Keep D16 pre-rollover result, relative goal time and current/legacy readers. High confidence from source trace. Host only above unchanged JIT, single/vmap and flood/scheduled inference. Check both dtypes, stale and sparse failures, gaps, rollback and bounded long replay.

**2026-12-27T08:36:45Z**

Implemented shared TickCursor, model clock and atomic delivery in Engine, both rolling families, D16 and relative goal windows. A copy needs its retained source. Out-of-order first deliveries await cwp-9w2u. Host ownership precedes unchanged numerical dispatch. No rate declarations required for legacy calls. Next cap-ttwq schedules phases and cwp-723z unifies persistence.
Focused 212 IR/goal and 121 agent checks. Full gate caught an imported compiler record. Reused the IR type through the existing module and verified 92 focused cases. Final uv run python tools/dashboard.py --run-suite 3,985 passed in 323s, exit 0 with a JAX teardown callback warning. No missed cases. Checked docs, DAG and whitespace.
