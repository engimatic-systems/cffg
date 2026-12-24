---
id: cap-toqt
status: open
deps: []
links: [cwp-9w2u, cap-a5vd, cwp-657c]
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
- Give Engine templates, RollingAgent, GaussianRollingAgent and Hierarchy
  one reusable tick transition and cursor. Audit the same trace. cwp-723z
  consolidates _rolling_bindings, _gaussian_rolling_bindings, atomic writes
  and Gaussian v2–v7 migrations. Keep typed payload checks local.

## Design & Guardrails

- Prefer the smallest extension to existing bindings. No second runtime,
  mandatory wall-clock barrier, user callback or message-order change.
- Architecture index rows New IR field and Learnable or checkpoint feature.
  Check validation, JSON/hash, structure edits, bindings and replication.
- Exercise host/JIT and current/legacy restart. Preserve single/batched
  ownership for supported agents. Flooding/scheduled solvers are unchanged
  and must give the same answers on the reference graph.
