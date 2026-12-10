---
id: cff-pjyu
status: closed
deps: [cff-reik]
links: [cff-reik, cff-xo1s]
created: 2026-12-10T15:16:28Z
type: feature
priority: 2
assignee: coopwilliams
tags: [compiler, schedule, performance, memory]
---
# Add explicit compile_template capacity reservation for zero-recompilation graph growth

## Background in Plain English — WHY

CFFG serves two distinct inference session shapes with opposite XLA compilation trade-offs:

1. **Workload A — Tight, fixed-topology execution (`reserve=False`, the default):** Fixed graph structure run repeatedly across observations, control horizons, or parameter learning (`RollingAgent`, `Colony`, inner control loops). Workload A wants exact unpadded array dimensions, zero dummy-slot arithmetic, and full cross-stage XLA fusion on compact graphs.
2. **Workload B — Elastic, structure-editing execution (`reserve=True` or `CapacitySpec`):** Interactive modeling (such as Studio edits) or open-ended agents that add variables, factors, observations, goals, or discrete states across turns. Because XLA specializes every compiled executable on exact static array shapes, adding a single variable (`N -> N+1`) or factor (`M -> M+1`) without pre-reserved array headroom changes tensor shapes, triggers a 10-to-35-second recompile on wide models, and retains +300 to +800 MiB of PJRT/LLVM machine code per structural shape.

Once `cff-reik` passes numeric `ArenaTables` dynamically into module-level `@jax.jit` kernels, padding **one layer earlier** in `compile_template(..., reserve=...)` / `assembly.py` resolves Workload B cleanly without penalizing Workload A. Equally important, because `reserve` is strictly a compile-time capacity flag rather than part of `Template`, `Learnables`, or `.cffgz` semantics, a modeler can begin in Workload A (`reserve=False`) for fast inference and parameter learning, switch a **single flag** (`reserve=True`) to grow the graph across structural edits with zero XLA recompilations inside reserved headroom, and switch back (`reserve=False`) to resume tight fused execution with all learned posteriors and carried beliefs intact.

### Trade-offs to verify during implementation

1. **Zero Workload-A regression:** `reserve=False` must bypass capacity rounding and dummy-slot padding so repeated fixed-topology solves pay zero padding overhead.
2. **Outer-coordinate invariance (`OuterChart`):** Adding or removing a GFE goal/observation composite changes the number of outer optimization coordinates unless `reserve` also reserves padded GFE slots in `OuterChart` with zeroed gradients, zeroed curvature steps, and masked energies on inactive slots.
3. **Homogeneous stage folding vs tiny-graph fusion:** Folding repeated same-signature schedule stages via `jax.lax.fori_loop` / `jax.lax.scan` cuts cold compile time on deep or 60-to-90-stage schedules, while retaining Python unrolling up to `stage_unroll_limit` (default preserving `<= 4` stages) avoids fusion loss on tiny graphs (T-maze, D1) and bounds `trust_region` reverse-mode temporary workspace within `<= 2x` of unrolled execution.
4. **Neutral dummy-slot isolation:** Inactive reserved variable edges, factor rows, and padded discrete states must contribute exact zero to node energy, edge entropy, `_max_delta`, support infeasibility (`NEG`), and `FailureIndex` attribution.
5. **Runtime missing observations on `DATA` hubs:** Cutting fake equality-hub cycles at high-fan-out `DATA` ports is valid only while those ports are bound to non-`None` observations; schedule dispatch must key safely on the present-observation mask so `bind_data(..., port=None)` never executes an invalid cut.

## Outcomes / Acceptance Criteria — WHAT

1.1 `compile_template` (and convenience constructors such as `Engine.from_template` / bundle loaders that forward to it) accepts an explicit capacity-reservation option `reserve: bool | CapacitySpec = False`:
  1.1.1 `reserve=False` (default, **Workload A**) produces tight unpadded arrays with zero dummy rows and `< 2%` warm-solve overhead versus `cff-reik` across T-maze, D1, and 500-block planning.
  1.1.2 `reserve=True` (**Workload B** automatic geometric capacity buckets, e.g. `1.5x` or power-of-two steps) or an explicit `CapacitySpec` pads message-edge slots, per-group factor rows, GFE composite and `OuterChart` outer-coordinate rows, edge-entropy pairs, and optional discrete domain-cardinality buckets (padded with exact log-zero `NEG` and neutral identity parameters) in `assembly.py`.
1.2 Schedule compilation folds repeated same-signature stage runs exceeding `stage_unroll_limit` (default keeping `<= 4`-stage fixtures such as T-maze and D1 unrolled) into compiled `jax.lax.fori_loop` / `jax.lax.scan` executions over padded stage-index tensors, keeping peak XLA temporary workspace of looped `trust_region` within `<= 2x` of the unrolled `trust_region` workspace on the 51-block planning benchmark.
1.3 Optional `DATA`-conditioned hub schedule simplification (`cut_observed_data: bool = True`) eliminates fake equality-hub cycles when high-fan-out `DATA` ports carry non-`None` observations, and dispatches to a sound unclamped (or observed-mask-keyed) schedule whenever `bind_data` clears an observation back to `None`.
2.1 **Zero-retrace graph growth gate (`N -> N+1`, `M -> M+1` under `jax.no_tracing()`):** Starting from a warmed compilation with `reserve=True` (or `CapacitySpec`), **adding a brand-new variable and a brand-new factor** (`N -> N+1`, `M -> M+1`, as well as rewiring or removing elements within reserved capacity), calling `compile_template(..., reserve=...)`, and executing `Engine.run` and `Engine.bfe` inside `with jax.no_tracing():` succeeds with **zero** XLA retraces across:
  2.1.1 standard and multi-parent discrete families (`categorical`, `matrix_cat`, `transition_mixture`, `noisy_max`, `additive_logit`)
  2.1.2 continuous and hybrid families (`gaussian_prior`, `gaussian_linear`, `gaussian_affine`, `gaussian_affine_mixture`)
  2.1.3 mixed-GFE `trust_region` planning (verifying `OuterChart` coordinate dimension invariance as active GFE composites are added or deactivated within reserved headroom)
  2.1.4 batched `Colony.run`
2.2 **20-edit memory and cold-start benchmark gate (`tools/wide_compiler_benchmark.py`):**
  2.2.1 Once the reserved bucket signature is warmed, executing the 20-edit structural sequence (adding/removing blocks, states, and parent dependencies within bucket capacity) triggers **zero** new XLA compilations on `Engine.run` and `Engine.bfe` and at most `32 MiB` net process RSS growth on both perception and planning workloads.
  2.2.2 Reserved execution achieves at least a **1.4× uncached cold-start speedup** over the pre-refactor unrolled baseline on the 51-block perception and planning pair. Measure each workload in a fresh process with the JAX compilation cache disabled. Sum the wall times for template compilation, engine construction and the synchronized first calls to `Engine.run` and `Engine.bfe` using the same solver settings on both versions.
  2.2.3 Right above a bucket boundary (`B + 1` active rows under `reserve=True`), warm-solve latency on 50-to-90-stage fixtures is at most `1.75x` the unpadded `reserve=False` solve on the identical schedule.
2.3 **Single-flag Workload A ↔ Workload B lifecycle gate:** An automated end-to-end test:
  2.3.1 Starts in **Workload A** (`reserve=False`), runs inference, updates `Learnables`, and persists/restores state via `.cffgz` (and carried boundary beliefs).
  2.3.2 Transitions to **Workload B** by flipping **only** `reserve=True` on the loaded template and learned state, grows the graph across multiple variable and factor additions (`N -> N+k`, `M -> M+k`) inside `with jax.no_tracing():` after bucket warm-up (`0` new compilations), and verifies existing learned parameter posteriors are preserved.
  2.3.3 Transitions back to **Workload A** (`reserve=False`) on the grown graph and verifies posteriors, learned parameters, `RunStatus`, and Bethe/Generalised free energies agree with `reserve=True` within dtype-scaled tolerance.
3.1 **Dummy-slot neutrality and hostile-input survival:**
  3.1.1 Comparing `reserve=True` (or `CapacitySpec`) against `reserve=False` on the same schedule yields identical active beliefs, Bethe and Generalised free energies, iteration counts, `RunStatus`, and `FailureDiagnostic` outputs within dtype-scaled tolerance in both `float32` and `float64`.
  3.1.2 Inactive reserved edges, factor rows, padded discrete states, and inactive `OuterChart` coordinates contribute exact zero to node energy, exact zero to edge entropy, exact zero to `_max_delta`, zero outer gradient/step drift, no false `NEG` support failures, and no `FailureIndex` misattribution.
  3.1.3 Hostile-input regressions pass under `reserve=True` for exact-zero (`NEG`) sparse support, vacuous incoming messages, `float32` precision, and 10x-to-100x scale across multiple capacity-bucket transitions.

## Methodological Suggestions — HOW

These suggestions are optional; the implementer may choose another sound design that meets every criterion above.

Perform all capacity padding in `assembly.py` when lowering resolved group plans into `Arena` and `ArenaTables`:
- Allocate isolated neutral dummy edge slots (degree 0, vacuous log-messages) as the gather/scatter endpoints of inactive padded factor rows so dummy rows read vacuous inputs, write only to disconnected dummy slots, and are masked out by boolean active masks before energy, convergence-delta, status, and outer-chart reductions.
- Pad `OuterChart` GFE coordinates to the reserved GFE composite capacity when `reserve` is active; mask inactive GFE slots so their residual, Jacobian-vector product, and Steihaug trust-region step entries remain identically zero without shifting active coordinate indices.
- Keep `Template`, `Learnables`, and `.cffgz` serialization completely independent of `reserve` so checkpoints and templates move freely between `reserve=False` and `reserve=True`.

Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/assembly.py`, `src/cffg/compiled.py`, `src/cffg/schedule.py`, `src/cffg/schedule_program.py`, `src/cffg/compiled_iteration.py`, `src/cffg/ledger.py`, `src/cffg/outer.py`, `src/cffg/engine.py`, `src/cffg/colony.py`, `src/cffg/estimate.py`, `tools/wide_compiler_benchmark.py`, `docs/ARCHITECTURE.md`, and `README.md`).

Duplicated execution surfaces checked:
- `host/JIT`: host reference sweeps (`iteration.py`) and reserved-capacity JIT sweeps must agree on every active slot, free energy, status, and failure attribution.
- `flooding/scheduled`: synchronous sweeps (`make_sweep`), unrolled/looped stage programs (`make_propagate`, `make_exact_unit`), and `DATA`-conditioned schedules must agree on converged beliefs and free energy.
- `single-instance/vmap`: both `Engine` and `Colony` (`jax.vmap`) support `reserve` without retracing across within-capacity structural growth.
- `current/legacy checkpoint`: `.cffgz` bundles and `Learnables` saved under `reserve=False` load and execute identically under `reserve=True` and vice versa (enforced by criterion `2.3`); on-disk archive format is unchanged.

## Future work

If interactive editing on multi-thousand-factor graphs ever becomes bottlenecked by Python host-side `compile_template` resolution time rather than XLA compilation, incremental host-side `ArenaTables` row patching can layer directly on top of `reserve=True` without changing any JAX kernel signature.

## Definitions

- **`CapacitySpec`:** Explicit caller-supplied headroom targets (for example reserved variable-edge slots, per-group factor row capacities, GFE composite slots, and discrete cardinality buckets) passed to `compile_template(..., reserve=...)`.
- **`DATA`-conditioned hub cut:** Schedule simplification that treats an equality hub clamped to a concrete non-`None` `DATA` observation as d-separating during schedule coloring while retaining exact likelihood and energy accounting.
- **Neutral dummy slot:** An inactive padded variable-edge or factor-group row initialized with vacuous messages and identity parameters and masked out of energy, delta, status, and outer-chart reductions.
- **`OuterChart`:** The coordinate parameterization in `outer.py` over which the GFE `trust_region` solver differentiates and takes damped steps.
- **Workload A (`reserve=False`):** Tight fixed-topology compilation mode optimizing per-sweep speed and cross-stage XLA fusion with zero padding overhead.
- **Workload B (`reserve=True` / `CapacitySpec`):** Elastic capacity-reserved compilation mode allowing variable, factor, and state additions within reserved buckets with zero XLA recompilation.

## Notes

**2026-12-10T15:18:43Z**

Roadmap dependency summary (superseding cff-qj57, cff-4ybg, and cff-w74u):

```text
Legend: prerequisite --> dependent

[x] cff-ghmd (multi-parent discrete, PR #289) ------> [ ] cpi-l6nv (ready, parallel)
[x] cff-1nhc (multi-parent Gaussian, PR #290)
[x] cff-y7bc (contingent search, PR #287) ----------> [ ] cpi-wew1 (ready, parallel)
[x] cff-xo1s (certified root shortcut, PR #288)
[x] wide_compiler_benchmark.py (PR #286)

[ ] cff-reik: dynamic ArenaTables across 5 JIT entry points (ready root)
      |
      +--> [ ] cff-pjyu: compile_template(..., reserve=...) capacity reservation & A<->B lifecycle (blocked by cff-reik)
```

**2026-12-10T15:47:28Z**

The tight numerical path is on this branch in b4d1ebb. Research on the required wide fixture: powers of two through 16 states and exact larger domains would group all revisions into 42 perception and 41 planning signatures present initially. A row bucket rounding max(4, n+1) upwards covers all group row changes. Sources: tools/wide_graph_fixture.py and registered/lowering.py, verified over all 42 host lowerings. Earlier commit 7342d4e proved the graph cut with outward and returning passes for externally clamped equality trees. Its array-width and latency results do not qualify the new executor. Runtime numerical/status row and paired surfaces are specified above. Capacity masks must preserve exact zeros, vacuous inputs, float32 and wide scaling.

**2026-12-10T15:50:00Z**

Implemented the observed-DATA forest schedule with shared numeric exact propagation. Checked observe, clear, rebind, conflicting observations, float32/64 and simultaneous Colony members with different masks. Focused observed-hub and Colony failure suites: 21 passed.

**2026-12-10T16:16:19Z**

Implemented automatic and explicit capacity limits, reserved parameter views, native tiled stages, masked GFE coordinates and energies, bundle/learning round trips and batched growth. Research on the wide fixture found repeated transition and Newton code by domain shape; pooling through 32 reduces fixed GFE groups from 11 to 7 but increases the estimated cubic work from 239k to 500k. Sources: reserved_layout.py, wide_graph_fixture.py, exact kernel timing. This is an experiment, not a qualification. Earlier post-warm 20-edit results were zero new compilations on both models; RSS ranged from 12.7 to 37.6 MiB for perception and 30.3 to 33.7 MiB for planning across runs. Numeric routing and GFE primal/implicit-gradient regression coverage passed in the 37-test focused run. The dashboard and performance gates remain pending.

**2026-12-10T16:17:40Z**

The clamped 51-block perception forest has 260 independent group batches with 104 distinct (group, width) combinations. Tight execution now packs the exact active row IDs and fires those exact widths in one scan. Standalone tests for observation, clearing, contradictory evidence and per-member schedules: 4 passed.

**2026-12-10T16:31:38Z**

Reserved Gamma–Poisson growth with bound observations runs and evaluates BFE under no_tracing on both automatic and flooding schedules. Conjugate energy and iteration counts match tight. Padded trust-region coordinates now use the active Krylov dimension for exhaustion. A 52-block planning boundary comparison measured 0.633s reserved versus 0.381s tight (1.66×, under 1.75×).

**2026-12-10T16:54:03Z**

Qualified the implementation through e5a6965 on CPU. After a single warm-up, each 51-block workload ran all 20 structural edits with zero new XLA compilations during run/BFE and across the whole measured interval. Net RSS was 21.375 MiB for perception and 21.766 MiB for planning. The warm 52-block boundary medians were 0.616737 s reserved and 0.380958 s tight (1.619x). A real 51-block trust step used 43,773,200 compiled temporary bytes reserved vs 23,186,968 unrolled (1.888x). T-maze, D1 and 500-block default execution all improved versus the tight-only implementation. The full dashboard recorded 3,671 passed, two skipped, zero failures. Raw results and dashboard log are in ~/agent-share/arena-reservation, including final-perception.json, final-planning.json, final-boundary-reserve.json and trust-compiler-{reserved,unrolled}.json.

**2026-12-10T16:54:03Z**

Criterion 2.2.2 remains open. With the synchronized cold interval, JAX compilation cache disabled, 51 blocks, tol=1e-8 and budget=256, the pre-refactor unrolled pair took 10.792 + 14.049 = 24.841 s. Reserved execution took 6.717 + 10.570 = 17.288 s, a 1.437x speedup. The 3x limit is 8.280 s combined. Independent parallel lowering reached 14.24 s in a prototype. Broader fixed-domain pooling through cardinality 80 reached 12.08 s but raised warm perception from 0.024 s to 0.085 s. The 32-state pooling trial also exceeded the edit memory cap at 45.23 MiB for planning. Neither experiment was adopted. Reuse within the native mixed island is committed. The outstanding compiler cost is the distinct typed reductions and fixed-goal Newton code in propagation, sweep and energy. Next investigation: amortize lowering for those signatures across groups while keeping the native registered rules, the active-coordinate GFE derivative and the passing warm, memory and zero-compilation bounds. The acceptance threshold is unchanged.

**2026-12-10T18:21:04Z**

Cooper accepted a 1.4× floor for criterion 2.2.2. The 51-block pair measured 24.841 s unrolled and 17.288 s reserved, a 1.437× uncached speedup. Keep automatic domain bucketing through 16 states and exact cardinalities above 16. Pooling through 80 states increased warm perception latency from 24 ms to 85 ms. A separate trial through 32 states raised net planning RSS to 45.23 MiB over 20 edits, above the 32 MiB cap. With the 16-state cutoff, all 20 edits compiled zero new executables on each workload. Net RSS grew by 21.375 MiB for perception and 21.766 MiB for planning. The revised criterion and the other acceptance gates are satisfied.
