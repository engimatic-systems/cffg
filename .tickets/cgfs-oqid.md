---
id: cgfs-oqid
status: closed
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

**2026-12-03T00:15:51Z**

Qualified at 6ee7a0f. Tested named categorical, Gaussian and known-selector hybrid feedback; simultaneous, partially missing and empty ticks; source-masked shared learner updates; atomic rejection and restored pending commands. The separate opt-in 16-sensor case passed in 24.92 s and matched 18 rules against a manually wired graph on every marginal and total free energy. Finite temporal forecasts pool one verdict per owner and matched three-step path enumeration. A missing docking sample preserves the possible count/last-value relation through restart. Delayed invalid goals now fail construction. Uncertain joint progress without a supported planning boundary raises forecast.joint. The canonical dashboard passed all 3,584 tests in 646.911 s. Architecture and README document the API and domain-specific scope. Original approved design preserved in #279.
