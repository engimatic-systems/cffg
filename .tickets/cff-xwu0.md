---
id: cff-xwu0
status: closed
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
- **Before vs. after:** Today `RollingAgent`, `OptionTable`, and checkpointed two-rate planning only support 2 levels (and frozen `Hierarchy` is strictly 2-level D16). Afterward, any depth-$N$ composed hierarchy runs top-down preference/option flow, bottom-up evidence reversal, scoped preemption, once-only learning credit, and exact or explicitly declared `MEAN_FIELD` boundary carry across both `Engine.run_tick` and thin `RollingAgent`.
- **Not included yet:** Learned/contextual clock rates (`cwp-xbdp`, parked `P3`) and retiring the frozen 2-level D16 oracle `Hierarchy` (`cwp-e76h`, kept as reference).

## Acceptance Criteria

- Qualify a `9:3:1` 3-level hierarchy (`L3 → L2 → L1`) composed from independent templates via `cff-d8li` + `cff-i60c` where intermediate `L2` **both receives live `L3` preferences/options and emits `L1` options/preferences**: verify inference and once-only transition credit parity via **`Engine.run_tick` directly** as well as thin `RollingAgent` (preventing host-wrapper leakage), bottom-up `L1` evidence reversing an `L3` decision, an `L2`-scoped stop interrupting `L2`/`L1` while sparing `L3`, an `L3` preemption cascading cleanly down to `L2`/`L1`, and mid-hold checkpoint restore reproducing bit-equivalent trajectories (predictions earn zero credit).
- Enforce the **`A XOR B` parity boundary honesty witness** with independent fair bits `A, B` (`L3 = A`, old `L2 = B`, `L1 = B`, new `L2 = A XOR B`, where all pairwise marginals look independent yet joint descendants recover `A`): exercise `cff-el72`'s pure discrete elimination (no dummy Gaussian mixtures required) or budgeted joint separator carry, or explicitly declared `MEAN_FIELD` approximation—refusing over-budget exact carry loudly (`BUDGET_EXHAUSTED`) rather than pretending pairwise carry is exact.
- Run a **depth-4 scaling measurement** (`L4 → L3 → L2 → L1`) at fixed separator width confirming bounded compile/step cost and clean convergence (reporting measured timings honestly with no unconditional linear-scaling claim).
- Numerical robustness: check zero-probability options/outcomes (sparse support), vacuous/improper boundary messages (loud refusal, atomic rollback), `float32` and `float64` agreement, `10×` horizon length, and active-dimension invariance under padded plates.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` the smallest recursive extension to `RollingAgent` / `_rolling.py` / `OptionTable` / `run_tick` that passes the `9:3:1`, `A XOR B`, and depth-4 witnesses, and what 2-level special-case branches get unified or deleted.
- **Architecture change-path row:** `Derived component coordinate` and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check host vs. JIT, flooding vs. scheduled, `Engine` vs. `Colony`, and current vs. legacy checkpoints (preserving `cwp-e76h` `Hierarchy` untouched).
- Update `docs/CAPABILITIES.md` and `docs/LIMITATIONS.md` (`L11` / Clocks & Holds column) on delivery; zero domain-specific fixtures in `src/cffg/`.

## Notes

**2027-01-02T09:45:07Z**

Pre-code design check for #422, North Star compositional time and explicit approximation. Derived component coordinate + Learnable or checkpoint feature. Route optional categorical controls on Component (applied option and inference activation) through ClockSpec into ordinary model factors, separate from sensor evidence. Existing GLUE, CarrySpec, command edges, joint solve and staged learner own the whole hierarchy. One explicit graph-mode RollingAgent factory holds the immutable Engine.run_tick triple, proposals and complete typed checkpoints. Keep paired categorical and Gaussian windows, OptionTable's one plan DATA row and D16 intact. No per-level lifecycle, recursive wrapper, privately rolled marginal or second clock.
Research (high confidence, read-only audits at 8b1cb26c) — agents/{_rolling,agent,option_planning} and core/phases record options but only the primitive enters the model. Bind the actual keyed inputs for the executed transition even on closure. vm/ticks and tests/test_component_schedules show legacy control-only training. Preserve those contracts and gate new nested statistics on due inference and actual evidence, respecting pending publication, including a vacuous-likelihood control. vm/{carry,separator} and core/validate already support a multi-block JOINT categorical coordinate. Request exact boundary conditioning explicitly, copy log weights without probability round-trip, fail over budget before any commit and retain the existing explicit MEAN_FIELD rule. No solver fallback.
Test direct and rolling 9:3:1, ML preferences through both links, interruption, overrides, reversal, missing evidence, exact repeated feedback, deferred statistics and bitwise mid-hold replay. Test independent-bit parity across a second identity transition, exact versus product and insufficient budget. Compare depth 3/4 with fixed separator width and 10× horizon. Host orchestration over existing JIT kernels, scheduled and flood, scoped/plated and active-only padded single/Colony, legacy vs new checkpoints. Check sparse support, dtype, vacuous/improper messages and rollback.

**2027-01-02T10:21:12Z**

Delivered the composed graph path using Component.option_port and start_port with one frozen inference and a matched uncommitted prediction for eligible interior Dirichlet destinations. start_port records the left-hand application, independent of future arrivals. Zero-time stops renew without refitting the reading. Exact categorical JOINT carry is explicit via carry_budget, preserves log tails and refuses atomically. RollingAgent.from_engine wraps the same state/cursor/learner and guarded solver checkpoint. Paired windows, OptionTable and D16 retained for their distinct contracts.
Checks cover 9/3/1 direct and rolling against enumerated joints, 1/3/9 credit, preemption, reversal, prospective goals, mid-hold replay, fair XOR, sparse support, f32/f64, plating, Colony, and 90 steps. Three CPU processes per depth, fixed-width depth 3/4 median cold first tick 565.48/719.67 ms, warm 4.56/4.65 ms, notes/benchmarks/schedules-and-colony.md §8. No scaling extrapolation.
Subtraction/modularity — reused the shared receipt, proposals, cursor, conditional solver and staged publication. No per-level engine, second scheduler, or level-specific controller. Core +496/−70, net +426 with no moves. 83,211 tracked lines, 77,724 Python.
The dashboard caught a duplicate-writer diagnostic regression. Restored validation order, 72 targeted cases then uv run python tools/dashboard.py --run-suite passed 4,635 with 3 skips in 519.567s. Docs, dependency cycle and diff checks pass. Next is Batch 1 review before Phase 0.

**2027-01-02T10:38:02Z**

#423 review follow-up pre-code check, Derived component coordinate and Learnable or checkpoint feature. The matched forecast was exponentiated before removing the source/selector masses. That loses supported rare columns and can fail on a later revived tail or grant credit to source evidence. Reproduce on positive matrix_cat and transition_mixture, both hazard modes and dtypes, before changing the readout. Keep native log support before summing. Derive destination-only scores from the existing BP role rows or VMP marginal, compare conditional columns, use the actual posterior joint for counts. Reuse the host readout over live JIT slots. No second inference or checkpoint format. Exercise source-only and destination evidence, sparse support, flooding and scheduled. Colony retains caller-owned clocks.

**2027-01-02T10:53:07Z**

Review repair complete. Reproduced lost forecast support on f32 at 5 steps and f64 at 35. BP now cancels source and selector shifts before exponentiation, preserves their exact zeros and compares posterior and forecast conditional laws before applying the conjugate joint. VMP uses its own destination marginal. Supported subnormal counts reach the existing host/JIT projection only when possible device flushing is below the relative precision budget on both branches. Excluded or unresolved counts still fail. No new execution path or extra solve. New tests include both transition families, source-only revival, destination revival, zero, absent and positive reset hazards, mismatched physical actions and rollback. Updated core +560/−76, net +484, no moves, 83,269 tracked lines (77,782 Python).
115 focused tests then uv run python tools/dashboard.py --run-suite passed 4,649 with 3 skips in 526.943s. Documentation, tk dep cycle and diff checks passed.
