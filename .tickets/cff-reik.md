---
id: cff-reik
status: closed
deps: []
links: [cff-xo1s, cff-pjyu]
created: 2026-12-10T15:16:28Z
type: task
priority: 2
assignee: coopwilliams
tags: [compiler, refactor, performance]
---
# Pass Arena incidence and mask tables as dynamic JAX operands across all JIT entry points

## Background in Plain English — WHY

Rewiring a parent-child edge or rebuilding an `Engine` currently triggers a full XLA trace and allocates fresh native PJRT and LLVM machine code even when every tensor shape and factor cardinality is unchanged.

Today `compile_template` produces `Arena` incidence and addressing tables (`gather`, `scatter`, `edge_pairs`, `ext_slots`, `obs_slots`, per-group indices in `GroupPlan`, and goal-parameter pooling indices in `GoalParameterPlan`) as Python and NumPy fields on `Arena`, alongside host-only Python string diagnostics (`Arena.member_of` and `FailureIndex` labels). All five JIT-compiled subsystems in the runtime close over those `Arena` attributes in Python closures or bind `@jax.jit` per instance:

1. `ScheduleProgram` (`make_propagate`, `make_exact_unit`, `make_support_check`)
2. `execution/synchronous.py` (`make_sweep`)
3. `ledger.py` (`make_belief_energy`, currently compiled separately by `CompiledIteration` and `Engine.bfe`)
4. `CompiledIteration` (both single-instance `Engine.run` and batched `Colony.run` under `jax.vmap`)
5. `outer.py` (`OuterChart` and `OuterKernelProvider` for `trust_region` and candidate-root certification)

An earlier downstream prototype attempted to side-step these closures with a CPU-only categorical interpreter covering five discrete factor types. That approach failed to generalize across multi-parent discrete (`noisy_max`, `additive_logit`), continuous and hybrid (`gaussian_affine`, `gaussian_affine_mixture`), GFE `trust_region` planning, GPU execution, and `Colony`.

The clean architectural prerequisite is to split numeric addressing from host string labels and pass a pure-JAX numeric `ArenaTables` PyTree as an explicit dynamic operand into module-level `@jax.jit` callables keyed only on static array shapes, dtypes, semiring, and registered kernel signature. Once topology indices are dynamic JAX array values rather than closure constants, any two compiled models with matching static shapes share one compiled XLA executable across CPU and GPU, and `compile_template(..., reserve=...)` (`cff-pjyu`) can reserve capacity headroom one layer earlier in `assembly.py`.

## Outcomes / Acceptance Criteria — WHAT

1.1 A pure-JAX runtime operand structure (such as `ArenaTables`, registered as a JAX PyTree with numeric JAX array leaves and zero Python string or arbitrary host-object leaves) carries incidence (`gather`, `scatter`), edge-entropy pairs, external and observation slot maps, per-group gather/scatter/parameter indices, goal-parameter pooling indices, and boolean active-slot masks as explicit dynamic arguments across all five compiled entry points:
  1.1.1 `ScheduleProgram` (`make_propagate`, `make_exact_unit`, `make_support_check`)
  1.1.2 `execution/synchronous.py` (`make_sweep`)
  1.1.3 `ledger.py` (`make_belief_energy`, shared between `CompiledIteration` and `Engine.bfe` so free energy compiles once per static signature)
  1.1.4 `CompiledIteration` (both single-instance `Engine.run` and batched `Colony.run` under `jax.vmap`)
  1.1.5 `outer.py` (`OuterChart` and `OuterKernelProvider`, including `trust_region` and candidate-root smoothness certification)
1.2 Host-only string metadata (`Arena.member_of`, variable/factor names, and human-readable `FailureDiagnostic` attribution) stays strictly on the host outside traced JAX functions, mapping numeric failure ranks back to names after device execution returns.
2.1 **Zero-retrace wiring invariance (`jax.no_tracing()`):** Given two separately compiled `Template` instances with identical static array shapes and domain sizes/dimensions but different parent-child wiring and parameters, warming `Engine.run` and `Engine.bfe` on the first model and running `Engine.run` and `Engine.bfe` on the second model inside `with jax.no_tracing():` completes with zero retraces across every registered factor and solver family:
  2.1.1 standard discrete (`categorical`, `matrix_cat`, `transition_mixture`, discrete GFE)
  2.1.2 multi-parent discrete (`noisy_max`, `additive_logit`)
  2.1.3 continuous and hybrid (`gaussian_prior`, `gaussian_linear`, `gaussian_affine`, `gaussian_mixture`, `gaussian_affine_mixture`, scalar exponential-family, hybrid GFE)
  2.1.4 outer-loop `trust_region` planning (`OuterKernelProvider`)
  2.1.5 batched `Colony.run`
2.2 **Generality and anti-shortcut invariants:**
  2.2.1 Zero factor-type string allowlists; dispatch routes uniformly through registered `FactorKernel` and `GroupPlan` contracts.
  2.2.2 Zero `isinstance(..., jax.core.Tracer)` bailouts or Python host fallbacks inside traced execution paths.
  2.2.3 Zero `jax.default_backend() == "cpu"` or platform locks; kernels remain backend-agnostic JAX across CPU and GPU.
  2.2.4 Zero per-sweep or per-stage host NumPy copies (`np.asarray` or host callbacks) inside `CompiledIteration`, `ScheduleProgram`, or `OuterKernelProvider`.
  2.2.5 Zero trace-time dataclass reflection inside inner stage loops where static PyTree registration suffices.
3.1 Beliefs, Bethe and Generalised free energies, iteration counts, `RunStatus`, and `FailureDiagnostic` outputs match host reference sweeps (`iteration.py`) and pre-refactor values within dtype-scaled tolerance across `float32` and `float64`.
3.2 Hostile-input regressions pass under dynamic `ArenaTables` dispatch for exact-zero (`NEG`) sparse categorical support, vacuous incoming messages, `float32` precision, and 10x-to-100x domain/factor counts.
3.3 Fixed-topology warm-solve wall time on T-maze, D1, and the 51-block and 500-block wide perception and planning benchmarks (`tools/wide_compiler_benchmark.py`) regresses by at most `5%` against the pre-refactor baseline.

## Methodological Suggestions — HOW

These suggestions are optional; the implementer may choose another clean internal factoring that satisfies every acceptance criterion above.

Separate `Arena` cleanly into three concerns:
1. **Static executable key** (hashable tuple of group kernel identifiers, static tensor shapes, dtypes, semiring, solver mode, and static schedule structure) used to cache module-level `@jax.jit` callables.
2. **Dynamic `ArenaTables` PyTree** (JAX integer index arrays and boolean active masks allocated once at `compile_template` / `Engine` construction) passed explicitly alongside `State` into sweeps, stage programs, free-energy evaluation, and outer-solver steps.
3. **Host diagnostic tables** (`member_of`, `FailureIndex`, variable/port name maps) consulted only on the host when formatting readouts or failure reports.

Ensure `Engine.bfe` calls the exact same module-level compiled `make_belief_energy` callable used by `CompiledIteration` rather than tracing a second closure. Verify `jax.vmap` over `Colony` batches `State` (and per-member parameters/observations) against shared `ArenaTables` without re-compiling per member.

Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/assembly.py`, `src/cffg/compiled.py`, `src/cffg/schedule_program.py`, `src/cffg/execution/synchronous.py`, `src/cffg/execution/transport.py`, `src/cffg/compiled_iteration.py`, `src/cffg/ledger.py`, `src/cffg/outer.py`, `src/cffg/engine.py`, `src/cffg/colony.py`, and `docs/ARCHITECTURE.md`).

Duplicated execution surfaces checked:
- `host/JIT`: host reference sweeps (`iteration.py`, `runtime_checks.py`) and dynamic-operand JIT executables must agree on beliefs, free energy, support checks, and failure attribution.
- `flooding/scheduled`: synchronous sweeps (`make_sweep`) and scheduled/exact stage programs (`make_propagate`, `make_exact_unit`) consume the same `ArenaTables` operands.
- `single-instance/vmap`: `Engine.run` and `Colony.run` (`jax.vmap`) share module-level compiled executables without per-instance retracing.
- `current/legacy checkpoint`: structurally irrelevant (`N/A`) because template JSON, `.cffgz` archives, and `Learnables` checkpoint schemas do not change; verify existing `tests/test_bundle.py` and `tests/test_agent.py` suites pass unchanged.

## Future work

Directly unlocks `cff-pjyu` (`compile_template(..., reserve=...)`), which pads `Arena` and `ArenaTables` capacities one layer earlier in `assembly.py` so adding new variables and factors (`N -> N+1`, `M -> M+1`) reuses warmed XLA executables with zero recompilation.

## Definitions

- **`ArenaTables`:** A JAX-registered PyTree holding only numeric addressing arrays (`gather`, `scatter`, group/ledger indices, and boolean active-slot masks) passed dynamically into `@jax.jit` functions instead of being captured in Python closures.
- **`FailureIndex`:** Host-side mapping from numeric factor/edge rank to human-readable template identifiers used when reporting divergence or empty-support diagnostics.
- **`jax.no_tracing()`:** JAX context manager that raises an immediate error if any `@jax.jit` function traces Python code instead of hitting an already-compiled XLA executable cache entry.
- **`NEG`:** The engine's dtype-scaled log-space constant representing exact zero probability.
- **PJRT / LLVM executable cache:** Native compiled machine-code objects retained by XLA for each distinct traced static computation graph.
- **Static executable key:** The hashable compile-time signature (array shapes, dtypes, semiring, and kernel identities) on which module-level `@jax.jit` compilation caches.

## Notes

**2026-12-10T15:28:41Z**

Opened feature/arena-reservation from main at effec9d. The current auto scheduler selects exact two-pass for a forest and colored iteration for a cyclic BP component. A rewire can change this selection while preserving arena shapes and registered kernels. Awaiting Cooper on whether the first run of a newly selected schedule kind must reuse the warmed executable. This determines the static executable key for both tickets. The 20-edit reserved benchmark has its own explicit zero-compilation gate.

**2026-12-10T15:36:30Z**

Cooper confirmed the tight scheduled-run key includes kind and per-stage group/width signature. Energy and flooding must reuse the warmed executable even for a tree-to-cycle rewire. Reserved runs must reuse warmed kinds over the entire edit sequence. Runtime numerical or status invariant row and the four paired surfaces are listed above. Research: scalar ledger needs numeric segment offsets, entropy pairs, tap rows, group rows and goal-pooling indices. Outer code also captures chart gathers, hard indices and schedule hooks. Host join owns names. Sources: ledger_terms.py, compiled_iteration.py, outer_coordinates.py, outer_kernels.py (high confidence, source inspection).

**2026-12-10T15:46:47Z**

Implemented shape-keyed packed addresses and stage rows for tight sweeps, the common ledger, scheduled and exact transport, ordinary scalar and batched iteration, and chart/derivative execution. Numeric member ranks are joined to names by the caller. Focused tests include host-reference, bundle/agent and hostile cases. New public guards cover tree-to-cycle energy/flood, preserved-stage rewires and registered discrete, continuous and hybrid plans. Initial timings overlapped the long benchmark and did not qualify warm latency. Performance qualification and the final dashboard gate are pending.

**2026-12-10T16:16:19Z**

A same-shape HMM equality-role swap can change both the optimized recurrence proof and the needed register sources. Tight stage operands now encode those routing decisions and use the generic flat scan when a dependency spans more than one preceding step. Source: execution/scans.py, execution/hmm_scan.py and the public HMM rewire test. A compiler-generated simultaneous batch writes disjoint active directed slots; combining role scatters allows a single transfer and a sparse linear transpose. The last completed native small/medium tight comparison improved 51-block planning warm median from 0.743 to 0.681s at 1e-8. Remaining paired measurements and full validation are under way.

**2026-12-10T16:31:38Z**

The first full dashboard selected 3670 tests and exposed failures including a poisoned cross-engine derivative factory cache and traced soft/hard transition control. Cached compiled derivative factories now key on both factory identities and physical chart size, and the controller resolves hard-phase deferral on the host. A test replacement returning NaN used to make unrelated subsequent GFE runs diverge after 5 iterations at zero residual. Restoring the factory cache key recovered convergence with merit-gradient norm 1.39e-12. Sources: outer_kernels.py and the seven ordered regression cases; high confidence. All 45 cases that failed in the initial dashboard pass in one process.

**2026-12-10T16:53:32Z**

Validated all five compiled surfaces on the implementation branch. Tree-to-cycle reuse passes under jax.no_tracing() for standalone Engine.bfe and the public Engine.run(..., schedule="flood") override. Tight native runs retain per-stage group and active-width specialization. Scalar EF wiring, registered discrete/Gaussian factors, mixed GFE derivatives and batched Colony all have regression coverage. At e5a6965 the full dashboard completed with 3,671 passed and two skipped, zero failures across four workers (909.249 s). This exceeds the 600 s timing target. Other CPU-intensive test workers were running on the host at completion. The slowest tests were existing PCGym and tied-model fit cases at 43.2 s and 36.3 s. No coverage was removed. CPU warm medians against effec9d, in milliseconds (before to after): T-maze 6.23 to 4.58; D1 18.51 to 12.71; 51-block perception 24.04 to 12.37; 500-block perception 149.42 to 116.17; 51-block planning 742.68 to 681.36; 500-block planning 4049.17 to 2033.15. Wide public runs used tol=1e-8 and budget=256. Planning matched free energy, action posterior and iteration counts, and DATA-conditioned perception certified the same free energy in one pass. Receipts: ~/agent-share/arena-reservation/{base-*,tight-*}.json. CPU measurements only.
