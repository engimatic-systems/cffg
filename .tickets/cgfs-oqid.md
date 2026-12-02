---
id: cgfs-oqid
status: in_progress
deps: [cgfs-qdj0]
links: []
created: 2026-12-02T18:42:33Z
type: feature
priority: 2
assignee: coopwilliams
---
# Bind goal declarations to multi-port rolling agents and carry step-window progress

## Background in Plain English — WHY

The approved design permits many optional observation ports and planning goals in a custom graph. The first sample-goal slice does not provide that rolling interface.

## Outcomes / Acceptance Criteria — WHAT

1.1 Run a small builder-supplied model with two optional sensors and two goals in one plan. Show readings arriving together, separately and missing without carrying a stale observation.
2.1 Verify masked emission learning, all-or-nothing feedback, joint progress, and checkpoint continuation. Qualify a real step window against independently counted samples.
3.1 Preserve single-port behavior and qualify Gaussian/hybrid pending-decision semantics on a small case. Use the 16-sensor fixture from the proposal as a scale check.

## Methodological Suggestions — HOW

Use the binding and feedback sections in docs/todo-notes/goal-language.md. Check both agent families and each claimed planning lowering.

## Future work

Keep wall clocks and session protocols in the deferred scope of the approved spec. cgfs-ot9h qualifies numeric realizations.

## Definitions

A port is a named place where a model receives data. A progress state tracks the part of a timed goal decided by real feedback.

## Notes

**2026-12-02T23:39:48Z**

Architecture change path is Learnable or checkpoint feature. Coordinate categorical and Gaussian/hybrid lifecycle, per-source eligible observations, atomic commit/restore and committed versus imagined goal progress. Check current/legacy checkpoints, deterministic retry, host inference and native source round trips. Rolling adapters reuse native schedule and do not add JIT rules.
