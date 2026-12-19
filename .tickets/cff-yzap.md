---
id: cff-yzap
status: open
deps: [cff-toie, cpi-wew1, cff-ur3s]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-gftu
tags: [gamer-roadmap, arc-agi-3, gfe, goals, empowerment]
---
# Derive and qualify reachable-support empowerment priors for zero-reward interior goal induction

## Why / Capability

Targets FGBench `fgb-bkh0`. ARC-AGI-3 provides zero explicit reward and zero
goal instructions; before the first level-clear transition is observed, uniform
`C` priors explore sensor/parameter noise (`mu3`) without prioritizing
controllable structural bottlenecks (unlocking doors, aligning symmetries,
advancing progress bars).

## Acceptance Criteria

1. Derive (in `docs/derivations/`) a bounded discrete **k-step action-state
   empowerment / controllable-support** diagnostic and prior `E(z_t) =
   max_{q(u)} I(U_{t:t+k}; Z_{t+k} | z_t)` over factored discrete blocks,
   lowering cleanly into interior-edge `P_SUBSTITUTION` latent-goal priors
   (`cff-toie`) without altering standard BFE/GFE semantics when disabled.
2. Apply Blahut-Arimoto inner iteration with dtype-scaled globalization and a
   falsifiable convergence status (`CONVERGED` vs. `BUDGET_EXHAUSTED`),
   combining smoothly with LLM-supplied visual affordance priors over candidate
   win variables.
3. Qualify on a zero-reward Lock-Switch-Door gridworld where random/pure-novelty
   exploration stays trapped in a noisy distractor room (high sensor entropy,
   zero controllability gain) while empowerment-guided GFE flips the switch,
   unlocks the door, and expands reachable state support.
4. Hostile inputs: test absorbing dead-end traps (0.0 nat empowerment, exact
   `NEG` unreachable faces), deterministic identity rooms, float32/float64
   parity, and 12-block factored templates.

## Design & Guardrails

- Target FGBench tickets: `fgb-bkh0`.
- Change-path rows: **New factor or rule family** / goal-lowering helper
  (`src/cffg/goals/`, `docs/derivations/`) and **Runtime numerical or status
  invariant** (Blahut-Arimoto convergence check).
- Duplicated execution surfaces: verify `host/JIT` and `single-instance/vmap`
  (`Colony` candidate worlds); lowered interior-goal templates inherit
  `flooding/scheduled` and `.cffgz` bundle persistence.
