---
id: cap-toqt
status: open
deps: []
links: []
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
  phase and tie handling. Distinguish missing data, no event, stale data
  and a repeated delivery. A retry cannot apply the same evidence twice.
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

## Design & Guardrails

- Prefer the smallest extension to existing bindings. No second runtime,
  mandatory wall-clock barrier, user callback or message-order change.
- Architecture index rows New IR field and Learnable or checkpoint feature.
  Check validation, JSON/hash, structure edits, bindings and replication.
- Exercise host/JIT and current/legacy restart. Preserve single/batched
  ownership for supported agents. Flooding/scheduled solvers are unchanged
  and must give the same answers on the reference graph.
