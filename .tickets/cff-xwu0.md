---
id: cff-xwu0
status: open
deps: [cff-i60c, cff-el72]
links: []
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, time, hierarchy, goals]
---
# Qualify recursive N-level planning, learning, and parity boundary carry

## Why / Capability

- **User story:** On a multi-stage rover or NetHack exploration run, a slow mission level (`L3`) sets a mid-level route option (`L2`), which both receives live `L3` preferences and emits fast motor options (`L1`) while bottom-up evidence at `L1` can overturn `L3`; similarly, in an automated clinical lab, a study-protocol controller (`L3`) directs batch-prep schedules (`L2`) that command liquid-handling steps (`L1`) and must revise protocol strategy when step-level anomalies reveal a hidden reagent swap.
- **Approach & North Star:** Generalize rolling planning, learning credit, and boundary carry from 2-level wrappers to recursive arbitrary-$N$ execution over `cff-i60c` nested clocks and `cff-el72` budgeted exact boundary conditioning—advancing North Star compositional deep active inference without single-level special cases.
- **Before vs. after:** Today `RollingAgent`, `OptionTable`, and checkpointed two-rate planning only support 2 levels (and frozen `Hierarchy` is strictly 2-level D16). Afterward, any depth-$N$ composed hierarchy runs top-down preference/option flow, bottom-up evidence reversal, scoped preemption, once-only learning credit, and exact or explicitly declared `MEAN_FIELD` boundary carry.
- **Not included yet:** Learned/contextual clock rates (`cwp-xbdp`, parked `P3`) and retiring the frozen 2-level D16 oracle `Hierarchy` (`cwp-e76h`, kept as reference).

## Acceptance Criteria

- Qualify a `9:3:1` 3-level hierarchy (`L3 → L2 → L1`) composed from independent templates via `cff-d8li` + `cff-i60c` where intermediate `L2` **both receives live `L3` preferences/options and emits `L1` options/preferences**: verify bottom-up `L1` evidence reverses an `L3` decision, an `L2`-scoped stop interrupts `L2`/`L1` while sparing `L3`, an `L3` preemption cascades cleanly down to `L2`/`L1`, mid-hold checkpoint restore reproduces bit-equivalent trajectories, and transition credit commits strictly once per completed level boundary (predictions earn nothing).
- Enforce the **`A XOR B` parity boundary honesty witness** (`L3 = A`, old `L2 = B`, `L1 = B`, new `L2 = A XOR B`, where all pairwise marginals look independent yet joint descendants identify `A`): require exact d-separation or budgeted joint separator carry via `cff-el72` (`condition_discrete(..., budget=...)`), or explicitly declared `MEAN_FIELD` approximation—refusing over-budget exact carry loudly (`BUDGET_EXHAUSTED`) rather than silently pretending pairwise carry is exact.
- Run a **depth-4 scaling measurement** (`L4 → L3 → L2 → L1`) at fixed separator width confirming bounded compile/step cost and clean convergence (reporting measured timings honestly with no unconditional linear-scaling claim).
- Numerical robustness: check zero-probability options/outcomes (sparse support), vacuous/improper boundary messages (loud refusal, atomic rollback), `float32` and `float64` agreement, `10×` horizon length, and active-dimension invariance under padded plates.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` the smallest recursive extension to `RollingAgent` / `_rolling.py` / `OptionTable` / `run_tick` that passes the `9:3:1`, `A XOR B`, and depth-4 witnesses, and what 2-level special-case branches get unified or deleted.
- **Architecture change-path row:** `Derived component coordinate` and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check host vs. JIT, flooding vs. scheduled, `Engine` vs. `Colony`, and current vs. legacy checkpoints (preserving `cwp-e76h` `Hierarchy` untouched).
- Update `docs/CAPABILITIES.md` and `docs/LIMITATIONS.md` (`L11` / Clocks & Holds column) on delivery; zero domain-specific fixtures in `src/cffg/`.
