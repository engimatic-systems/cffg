---
id: cff-464o
status: open
deps: [cff-03s5, cff-zndo, cff-94mg, cap-ttwq]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, symbiont, agent, hierarchy, async]
---
# Expose resumable interrupt boundaries for rolling and two-clock agents

## Why / Capability

Targets FGBench `fgb-lukq`, `fgb-ip9y`, `fgb-mzz5` and `fgb-siyn`. Fast CFFG
ticks run in ~4 ms (`chr-zcfm`), whereas synchronous LLM calls take 2–10 s; game
agents need an event-driven runner that steps `RollingAgent` or `Hierarchy`
autonomously at game speed and wakes a slow structural/subgoal callback strictly
on mathematical surprise or infeasibility predicates.

## Acceptance Criteria

1. Expose deterministic interrupt facts and safe resume points for
   `RollingAgent`, `GaussianRollingAgent` and `Hierarchy` (cap-ttwq).
   A downstream SymbiontRunner must be able to apply dtype-aware policies
   to a VFE surprise spike against a comparable evidence baseline
   (`bfe_t - baseline > tau`),
   `RunStatus.INFEASIBLE` / `BUDGET_EXHAUSTED`, `SlotStatus.FULL`, top-action
   marginal entropy tie, and subgoal horizon expiry.
2. Emit a compact, deterministic `InterruptDigest` (originating
   `FailureDiagnostic`, top-k per-owner FE contributors from `cml-6ba0`,
   boundary beliefs, and active counts) and support atomic hot-swap of an
   updated `Template` / `.cffgz` bundle (`cff-zndo`, `cff-pjyu`) without losing
   committed `Learnables` statistics or advancing PRNG keys twice.
3. Hostile inputs: verify exact log-zero (`NEG`) contradictory observations
   trigger a clean `INFEASIBLE` interrupt (leaving the pre-step valid state
   restorable), vacuous missing-sensor ticks never fire false surprise spikes,
   float32/float64 threshold parity, and 10,000-tick runs with zero memory
   growth.
4. Verify interrupted-and-resumed runs match an explicit checkpoint-save,
   template-edit, and reload oracle bit-for-bit across deterministic PRNG
   streams.
5. Reproduce late, duplicated and stale advice with a deterministic test
   harness. A revision mismatch cannot overwrite later observations or
   reapply a learning commit. Emit a reason without altering live state.

## Design & Guardrails

- Aelfrice ael-wn37 owns the asynchronous loop, thresholds, LLM callback
  and external timing. Supply a versioned conformance fixture. No sleeping
  or network service inside CFFG. cff-4ya5 retains the integration gate.

- Target FGBench tickets: `fgb-lukq`, `fgb-ip9y`, `fgb-mzz5`, `fgb-siyn`.
- Change-path rows: **Runtime numerical or status invariant** and **Learnable or
  checkpoint feature** (`agent.py`, `hierarchy.py`, `run_results.py`).
- Duplicated execution surfaces: verify `host/JIT` (compiled fast ticks between
  interrupts) and `current/legacy checkpoint` parity; `flooding/scheduled`
  inherits underlying `Engine`; `single-instance/vmap` is `N/A` for the
  single-actor coordinator.
