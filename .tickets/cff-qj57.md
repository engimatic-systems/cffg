---
id: cff-qj57
status: open
deps: []
links: [cff-xo1s]
created: 2026-12-03T05:12:29Z
type: feature
priority: 2
assignee: coopwilliams
tags: [compiler, schedule, performance, memory]
---
# Eliminate per-edit XLA recompilation and executable memory growth via bucketed stage loops

## Background in Plain English — WHY

Adding or editing even one variable or factor in a model currently forces JAX and XLA to recompile the entire inference program from scratch and retains hundreds of megabytes of native compiled machine code in process memory.

On the 51-block Wren chatbot model, building and first-running the perception and planning engines takes 27.4 seconds (10.3 seconds compiling 91 perception stages and 15.8 seconds compiling 64 planning stages, plus compiling Bethe free energy a second time in `Engine.bfe`). At 551 blocks, cold compilation takes 35 seconds, and repeated structural edits push resident process memory to 15 GB (+300 to +800 MiB per rebuild) even after Python garbage collection and `jax.clear_caches()`. Live JAX data buffers total only 14 MiB; the retained memory sits in C++ PJRT and LLVM executable pages created because `make_propagate` unrolls all stages in Python, `_batch_stage_fn` bakes NumPy index slices into fresh closures, and `CompiledIteration` binds `jax.jit` per instance. In addition, `build_schedule` colors the unclamped topology even when high-fan-out variables (`move` and `probe` in perception) are clamped to `DATA` ports, inflating a conditional tree into 91 stages.

The architectural cure is to pad arena and stage capacities to reusable size buckets, pass `gather`, `scatter`, parameters, and active-slot masks as dynamic JAX arrays into module-level `@jax.jit` kernels, fold repeated same-family stages into `jax.lax.fori_loop` instead of Python loop unrolling, share one compiled Bethe free energy kernel, and cut fake schedule cycles at guaranteed-observed `DATA` ports.

### Trade-offs to de-risk before production rollout

1. **Bucket-padding arithmetic overhead:** Rounding factor and edge counts up to bucket boundaries (and padding uneven stage widths to a common maximum width) executes neutral dummy rows, which can nearly double work right above a bucket boundary (such as 33 active rows in a 64-row bucket).
2. **Cross-stage XLA fusion loss on tiny graphs:** Replacing Python stage unrolling with `jax.lax.fori_loop` prevents XLA from fusing kernels across stage boundaries, which could slow warm execution on 2-to-4-stage models such as T-maze or D1.
3. **Reverse-mode autodiff tape memory:** Differentiating backward (`jax.vjp`) through a `fori_loop` checkpoints intermediate message arrays at every stage (`n_stages * arena_size`), which could raise peak RAM when the trust-region outer solver differentiates across stages.
4. **Dummy-slot contamination of status and free energy:** Neutral padded slots could trigger false exact-zero infeasibility (`NEG`), alter `_max_delta` convergence checks, shift `FailureIndex` attribution, or corrupt Bethe free energy sums if any reduction omits the active mask.
5. **Runtime missing observations on `DATA` ports:** `bind_data` permits `None` for missing observations at runtime; cutting cycles at a `DATA` variable is invalid unless that port is guaranteed observed or schedules key on the bound observation mask.

## Outcomes / Acceptance Criteria — WHAT

1.1 Before migrating production `Engine` execution, a de-risking benchmark note on this ticket reports warm runtime, cold compile time, peak autodiff memory, and 20-rebuild resident set size (RSS) across tiny 2-to-4-stage fixtures (T-maze, D1), 50-to-90-stage wide models (51-block Wren shape), and 500-block wide models.
1.2 The de-risking note quantifies bucket-boundary (`2^k` versus `2^k + 1` rows) and stage-width padding overhead and sets the bucket step sizes and any small-stage unroll cutoff needed to keep tiny-model warm latency within an explicitly stated bound.
1.3 Peak memory under reverse-mode differentiation across looped stages is measured and bounded (via stage checkpointing or pairing with `cff-xo1s`) before enabling looped stage programs under `trust_region`.
1.4 The de-risking note verifies the schedule contract for optional (`None`) `DATA` ports before enabling `DATA`-conditioned cycle cuts.
2.1 Structural edits (adding or removing variables, factors, or dependencies) that stay within an existing capacity and stage bucket trigger zero new XLA compilations on `Engine.run` and `Engine.bfe`.
2.2 Across 20 sequential within-bucket structural edits and `Engine` rebuilds on the 50-block wide benchmark, resident memory (RSS) after initial bucket warm-up stays bounded without linear per-rebuild executable growth.
2.3 Cold first-run compilation wall time on the 50-to-90-stage wide benchmark improves by at least 3x over the 27-second Python-unrolled baseline, and `CompiledIteration` and `Engine.bfe` share one compiled Bethe free energy executable.
2.4 Observed high-fan-out `DATA` ports no longer induce unnecessary coloring stages when bound, while passing `None` on an optional `DATA` port preserves sound message propagation.
3.1 Beliefs, Bethe and Generalised free energies, iteration counts, `RunStatus`, and `FailureDiagnostic` values under bucket padding match unpadded execution within dtype-scaled tolerance in float32 and float64.
3.2 Dummy padded edges, factors, and stage rows contribute zero to node energy, zero to edge entropy, zero to `_max_delta`, no false `NEG` support failures, and no `FailureIndex` misattribution.
3.3 Hostile-input regressions pass under bucket padding for exact-zero sparse categorical support, vacuous incoming messages, float32 precision, and 10x-to-100x factor counts across multiple bucket transitions.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design once the `1.1`–`1.4` de-risking measurements confirm the trade-off envelope.

Move `@jax.jit` wrappers from instance methods on `CompiledIteration` and `Engine` to module-level functions keyed only on static bucket tuples (capacity bucket, domain sizes, dtype, semiring, and solver class). Pass `gather`, `scatter`, parameter buffers, and boolean active-slot masks as dynamic JAX array arguments, filling inactive padded slots with neutral identity parameters and vacuous messages. Fold consecutive same-group schedule stages into `(n_stages, max_rows, ...)` index tensors stepped with `jax.lax.fori_loop`, keeping Python unrolling below a small cutoff (such as 4 stages) if criterion `1.2` shows tiny fixtures need cross-stage fusion. If the production rollout after criterion `1` exceeds one session, split dynamic bucketed arenas and `DATA`-port schedule cutting into dependent child tickets before editing production code.

Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/schedule_program.py`, `src/cffg/compiled_iteration.py`, `src/cffg/schedule.py`, `src/cffg/assembly.py`, `src/cffg/ledger.py`, `src/cffg/engine.py`, and `src/cffg/estimate.py`).

Duplicated execution surfaces checked:
- `host/JIT`: host reference sweeps (`iteration.py`) and bucketed JIT kernels must agree on every active slot, free energy, and status.
- `flooding/scheduled`: synchronous sweeps (`make_sweep`) and colored/mixed/exact stage programs (`make_propagate`, `make_exact_unit`) must apply the same active-slot masks.
- `single-instance/vmap`: `Colony` batched execution (`vmap`) reuses module-level bucketed kernels and must match sequential runs.
- `current/legacy checkpoint`: structurally irrelevant (`N/A`) because bucketed arenas and compiled stage loops are derived in-memory execution artifacts; template JSON and `.cffgz` formats do not change.

## Future work

In-place incremental `Arena` slot updates that skip Python `compile_template` host re-indexing for single-factor edits can build on bucketed dynamic arenas in a follow-up ticket if sub-millisecond edit latency is needed. Sibling ticket `cff-xo1s` addresses reverse-mode adjoint compilation in `outer.py`.

## Definitions

- **Capacity bucket:** A predetermined array length (such as a power of two or multiple of 32) to which smaller factor and edge arrays are padded with neutral dummy entries so models of similar size share one compiled XLA executable.
- **`DATA` port:** A boundary port on a variable where an external observation is clamped at runtime via `bind_data`.
- **d-separation:** Conditional independence induced by observing a variable, which blocks message flow through that variable and breaks loops that only pass through it.
- **`fori_loop`:** JAX's compiled fixed-shape loop primitive, which compiles the loop body once regardless of iteration count instead of duplicating it in the XLA program.
- **`jax.vjp`:** JAX's reverse-mode vector-Jacobian product transformation for computing gradients, which stores intermediate forward states along loops.
- **`NEG`:** The engine's dtype-scaled log-space representation of exact zero probability.
- **PJRT / LLVM executable memory:** Native C++ machine-code buffers allocated by XLA when compiling a new static computation graph, counted in operating-system resident set size (RSS) rather than JAX array buffers.
- **Vacuous message:** A neutral message that leaves combined beliefs unchanged.
- **`vmap`:** JAX's vectorizing transformation for running one compiled kernel across a batch of model instances.
- **XLA (Accelerated Linear Algebra):** The compiler backend that translates traced JAX Python functions into native CPU or GPU machine code.


