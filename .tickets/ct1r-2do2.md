---
id: ct1r-2do2
status: closed
deps: []
links: []
created: 2026-12-12T21:12:49Z
type: bug
priority: 1
assignee: coopwilliams
tags: [learning, checkpoint]
---
# Validate live changing-transition checkpoints against the original reset prior

## Why / Capability

Tier 1 audit 1.2. A live categorical `RollingAgent` must be able to rewind after
learning. Its reset prior is immutable under ctcp-w305 and determines the next
forecast even when two agents have identical posterior counts.

Use `agent(model(0.2))` in `tests/test_changing_transition_learning.py`. After
`observe(0, 1)`, save a checkpoint. A fresh agent restores it, but the live
one rejects it. Give another agent the live posterior as its reset prior,
call `observe(0, 0)` and save. The live agent accepts this foreign checkpoint.
Restored counts agree, yet next forecast concentrations differ by up to 0.130.

## Acceptance Criteria

1. Restore both immediately and after further learning. Live and fresh restores
   agree on committed counts, immutable priors, beliefs, clocks, next
   `predicted_transition_counts`, action and update on the same evidence.
2. Reject a mismatched prior or hazard even with identical shapes and support.
   Failure leaves learning state, planning state, beliefs, clocks and RNG intact.
3. Cover dense and sparse transitions in float32 and float64, including exact
   zeros, an unupdated column and a model with 10× as many transition columns.
   Preserve stationary restart, native bundle forecasts and legacy rejection
   when identity is absent.

## Design & Guardrails

- Follow **Learnable or checkpoint feature** in `docs/ARCHITECTURE.md`.
  `_agent_checkpoint.py` stages `Learnables` with current `params` as priors.
  Validate against `initial_params` and the `learning_schema.py` manifest
  before publishing restored state. Keep the prior digest and hazard checks.
- Check current/legacy decoding and CFFGZ round trips. Host/JIT, flooding/scheduled
  and single/vmap are N/A for host restore. No change to D1a or incoming messages.
- Document live rewind in README and the checkpoint contract in ARCHITECTURE.
  Clarify H7 in LIMITATIONS so the remaining projection error is distinguished
  from restart identity.

## Notes

**2026-12-16T05:02:42Z**

Rewind stages against immutable initial_params before restoring posteriors. All seven regressions failed before the fix and passed after, including rejected foreign prior and hazard, both precisions and 20 actions. Changing-transition, agent, mu3 agent and spec suites passed (36). Docs, diff and cycle checks passed. No checkpoint schema change. Full validation follows on the stack.
