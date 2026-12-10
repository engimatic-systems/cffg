---
id: cff-qj57
status: in_progress
deps: [cff-w74u, cff-4ybg]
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

In an external profiling study of the 51-block Wren chatbot topology (51 categorical chains, two fan-out action hubs, and 50 GFE observation goals), building and first-running the perception and planning engines took 27.4 seconds (10.3 seconds compiling 91 perception stages and 15.8 seconds compiling 64 planning stages, plus compiling Bethe free energy a second time in `Engine.bfe`). At 551 blocks, cold compilation took 35 seconds, and repeated structural edits pushed resident process memory toward 15 GB (+300 to +800 MiB per rebuild) even after Python garbage collection and `jax.clear_caches()`. Live JAX data buffers totaled only 14 MiB; the retained memory sat in C++ PJRT and LLVM executable pages created because `make_propagate` unrolls all stages in Python, `_batch_stage_fn` bakes NumPy index slices into fresh closures, and `CompiledIteration` binds `jax.jit` per instance. In addition, `build_schedule` colors the unclamped topology even when high-fan-out variables (`move` and `probe` in perception) are clamped to `DATA` ports, inflating a conditional tree into 91 stages.

The architectural cure is to pad arena and stage capacities to reusable size buckets, pass `gather`, `scatter`, parameters, and active-slot masks as dynamic JAX arrays into module-level `@jax.jit` kernels, fold repeated same-family stages into `jax.lax.fori_loop` instead of Python loop unrolling, share one compiled Bethe free energy kernel, cut fake schedule cycles at observed `DATA` ports, and expose optional compilation flags so fixed-graph control loops can opt out of padding when desired.

### Trade-offs to de-risk before production rollout

1. **Bucket-padding arithmetic overhead:** Rounding factor and edge counts up to bucket boundaries (and padding uneven stage widths to a common maximum width) executes neutral dummy rows, increasing per-sweep work right above a bucket boundary.
2. **Cross-stage XLA fusion loss on tiny graphs:** Replacing Python stage unrolling with `jax.lax.fori_loop` prevents XLA from fusing kernels across stage boundaries, which could slow warm execution on 2-to-4-stage models such as T-maze or D1.
3. **Reverse-mode autodiff tape memory:** Differentiating backward (`jax.vjp`) through a `fori_loop` checkpoints intermediate message arrays at every stage (`n_stages * arena_size`), which could raise peak RAM when the trust-region outer solver differentiates across stages.
4. **Dummy-slot contamination of status and free energy:** Neutral padded slots could trigger false exact-zero infeasibility (`NEG`), alter `_max_delta` convergence checks, shift `FailureIndex` attribution, or corrupt Bethe free energy sums if any reduction omits the active mask.
5. **Runtime missing observations on `DATA` ports:** `bind_data` permits `None` for missing observations at runtime; cutting cycles at a `DATA` variable is invalid unless schedules key on which `DATA` ports are actually bound to non-`None` values.

## Outcomes / Acceptance Criteria — WHAT

1.1 An in-repo deterministic benchmark generator under `tools/` reproduces the 51-block wide perception and planning topologies (matching the ~91-stage perception and ~64-stage, 50-GFE planning structure without external chatbot dependencies), a 500-block scale variant, tiny 2-to-4-stage controls (T-maze and D1), and a deterministic 20-edit structural sequence (adding and removing blocks, states, and parent dependencies). The tool records fresh-process cold wall time (`compile_template` + `Engine` construction + `jax.block_until_ready`-synchronized first `Engine.run` and `Engine.bfe`), blocked warm medians, peak autodiff memory, and 20-edit resident set size (RSS).
1.2 Before migrating default `Engine` execution, a de-risking benchmark note on this ticket establishes the initial default-policy bounds:
  1.2.1 Tiny `<= 4`-stage fixtures (T-maze, D1) incur at most `15%` warm-latency overhead versus unbucketed execution.
  1.2.2 Medium 50-to-90-stage models incur at most `1.75x` worst-case warm-latency overhead right above a bucket boundary (`B + 1` active rows).
  1.2.3 Net RSS drift across the 20-edit sequence inside an already-warmed bucket signature is at most `32 MiB`.
  1.2.4 Measure real checkpointed and unrolled `trust_region` fallbacks. The production fallback may use at most twice the unrolled temporary workspace on the same fixture. Use the faster unrolled derivative path when it fits the cap. Report complete fallback workspace and the delta from the unrolled baseline. Forward stages and the energy ledger remain bucketed by default.
1.3 The de-risking note verifies the runtime schedule-selection contract when an optional `DATA` port toggles between an observed value and `None` via `bind_data`.
2.1 Once a capacity and stage bucket signature has been compiled (warmed) once in a process, subsequent structural edits in the 20-edit sequence that remain within that warmed bucket signature trigger zero new XLA compilations on `Engine.run` and `Engine.bfe`.
2.2 Across 20 sequential within-bucket structural edits and `Engine` rebuilds on the 51-block synthetic wide benchmark, net resident memory (RSS) growth after initial bucket warm-up is at most `32 MiB`.
2.3 Fresh-process cold compilation and first-solve wall time on the 51-block synthetic perception + planning pair improves by at least `3x` over the unrolled baseline measured under criterion `1.1`'s timing boundary, and `CompiledIteration` and `Engine.bfe` share one compiled Bethe free energy executable.
2.4 Clamping high-fan-out `DATA` ports eliminates fake hub cycles when those observations are present, and clearing a `DATA` port back to `None` via `bind_data` dispatches to a sound unclamped (or observed-mask-keyed) schedule.
2.5 Optional modeler compilation/engine flags (such as `bucket_policy="auto" | "none"`, `stage_unroll_limit`, and `cut_observed_data: bool = True`) allow fixed-topology inner control loops to disable bucket padding for zero dummy-row overhead while editable/growing models default to bucketed reuse.
3.1.1 With a fixed schedule (comparing `bucket_policy="auto"` against `bucket_policy="none"` on the same schedule), beliefs, Bethe and Generalised free energies, exact iteration counts, `RunStatus`, and `FailureDiagnostic` values match unpadded execution within dtype-scaled tolerance in float32 and float64.
3.1.2 When `DATA`-conditioned cycle cutting simplifies the schedule (legitimately reducing stage or sweep count), converged beliefs, Bethe and Generalised free energies, and `RunStatus` match the unclamped-schedule solve within dtype-scaled tolerance, including after clearing that observation to `None` and re-binding it.
3.2 Dummy padded edges, factors, and stage rows contribute zero to node energy, zero to edge entropy, zero to `_max_delta`, no false `NEG` support failures, and no `FailureIndex` misattribution.
3.3 Hostile-input regressions pass under bucket padding for exact-zero sparse categorical support, vacuous incoming messages, float32 precision, and 10x-to-100x factor counts across multiple bucket transitions.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design once the `1.1`–`1.3` de-risking measurements confirm the trade-off envelope.

Move `@jax.jit` wrappers from instance methods on `CompiledIteration` and `Engine` to module-level functions keyed only on static bucket signatures (capacity bucket, domain sizes, dtype, semiring, and solver class). Because bucket step tables (for example powers of two versus `1.5x` steps `[32, 48, 64, 96, 128, ...]`) and `stage_unroll_limit` are purely in-memory compiler settings with zero serialized archive impact, benchmark candidate bucket steps during criterion `1.2` to meet the `<= 1.75x` boundary target cleanly. Pass `gather`, `scatter`, parameter buffers, and boolean active-slot masks as dynamic JAX array arguments, filling inactive padded slots with neutral identity parameters and vacuous messages. Fold consecutive same-group schedule stages into `(n_stages, max_rows, ...)` index tensors stepped with `jax.lax.fori_loop`, retaining Python unrolling up to `stage_unroll_limit` (such as 4 stages) for tiny graphs. Key `DATA`-cut schedules on the boolean tuple of present (non-`None`) `DATA` bindings so `bind_data(..., port=None)` automatically selects a valid schedule without invalid cuts. If production rollout after criterion `1` exceeds one session, split dynamic bucketed arenas and `DATA`-port schedule cutting into dependent child tickets before editing production code.

Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/schedule_program.py`, `src/cffg/compiled_iteration.py`, `src/cffg/schedule.py`, `src/cffg/assembly.py`, `src/cffg/ledger.py`, `src/cffg/engine.py`, and `src/cffg/estimate.py`).

Duplicated execution surfaces checked:
- `host/JIT`: host reference sweeps (`iteration.py`) and bucketed JIT kernels must agree on every active slot, free energy, and status.
- `flooding/scheduled`: synchronous sweeps (`make_sweep`) and colored/mixed/exact stage programs (`make_propagate`, `make_exact_unit`) must apply the same active-slot masks.
- `single-instance/vmap`: `Colony` batched execution (`vmap`) reuses module-level bucketed kernels and must match sequential runs.
- `current/legacy checkpoint`: structurally irrelevant (`N/A`) because bucketed arenas, optional compilation flags, and stage loops are transient in-memory runtime settings; template JSON and `.cffgz` formats do not change.

## Future work

In-place incremental `Arena` slot updates that skip Python `compile_template` host re-indexing for single-factor edits can build on bucketed dynamic arenas in a follow-up ticket if sub-millisecond edit latency is needed. Sibling ticket `cff-xo1s` addresses reverse-mode adjoint compilation in `outer.py`.

## Definitions

- **Capacity bucket:** A predetermined array length (such as `32, 48, 64, 96, 128, ...`) to which smaller factor and edge arrays are padded with neutral dummy entries so models of similar size share one warmed XLA executable signature.
- **`DATA` port:** A boundary port on a variable where an external observation is clamped at runtime via `bind_data` (or left unobserved as `None`).
- **d-separation:** Conditional independence induced by observing a variable, which blocks message flow through that variable and breaks loops that only pass through it.
- **`fori_loop`:** JAX's compiled fixed-shape loop primitive, which compiles the loop body once regardless of iteration count instead of duplicating it in the XLA program.
- **`jax.vjp`:** JAX's reverse-mode vector-Jacobian product transformation for computing gradients, which stores intermediate forward states along loops.
- **`NEG`:** The engine's dtype-scaled log-space representation of exact zero probability.
- **PJRT / LLVM executable memory:** Native C++ machine-code buffers allocated by XLA when compiling a new static computation graph, counted in operating-system resident set size (RSS) rather than JAX array buffers.
- **Vacuous message:** A neutral message that leaves combined beliefs unchanged.
- **`vmap`:** JAX's vectorizing transformation for running one compiled kernel across a batch of model instances.
- **Warmed bucket signature:** A static bucket key whose module-level `@jax.jit` executable has already been compiled once in the current process.
- **XLA (Accelerated Linear Algebra):** The compiler backend that translates traced JAX Python functions into native CPU or GPU machine code.

## Notes

**2026-12-09T16:21:59Z**

Pre-rollout prototype at 51 blocks. The deterministic fixture compiles to 90 perception and 65 planning stages (50 GFE composites); 500 blocks gives 94 and 72 stages (499 GFE composites). All 21 revisions compile in both modes. No neighboring planning stage shares the same group with its predecessor. The control-flow experiment therefore uses a switch inside fori_loop, keeping actual local rules, stage order, parameters, and status/ledger checks. It deliberately has no cross-edit bucket reuse. Full State is 2,439,968 bytes including parameters. The unrolled Steihaug executable used 33,482,328 XLA temporary bytes; checkpointing each stage reduced that to 23,890,144. Neither meets a 4,879,936-byte absolute workspace cap. Both budget-4 runs executed two real trust steps and 25,136 inner iterations with BFE 81.34806266453111, identical action probabilities and BUDGET_EXHAUSTED. XLA temporaries cover the full kernel, not only its AD tape. Process RSS includes compilation. Awaiting Cooper on the absolute whole-fallback versus additional-stage-storage interpretation. The generic loop is experimental and did not migrate any Engine execution. Raw results in ~/agent-share/pr285/trust-{memory,checkpointed}.json.

**2026-12-09T16:34:06Z**

Separated the derivative residuals from Steihaug workspace. For the first actual trust step on the same 51-block fixture, the distinct derived arrays captured by jax.linearize total 30,555,024 bytes unrolled and 11,311,074 bytes with per-stage checkpointing. The count excludes direct inputs, compile constants and duplicate JAX variables. These logical sizes precede XLA fusion and buffer reuse. Full XLA temporary storage remains 33,482,328 and 23,890,144 bytes respectively. Both proxies independently exceed the 4,879,936-byte absolute target. The benchmark now reports both. Checked the measurement against the known 32-byte saved derivative of an eight-entry sine. Pending Cooper’s choice on the memory requirement.

**2026-12-09T17:10:35Z**

Cooper clarified criterion 1.2.4. The cap is twice unrolled trust_region XLA temporary workspace, 66,964,656 bytes on this 51-block fixture. The checkpointed fallback used 23,890,144 bytes, a reduction of 9,592,184 from the unrolled 33,482,328 bytes. Full process peak RSS was 9.16 GiB vs 3.80 GiB unrolled, including tracing and compilation. The existing solver workspace need not be reduced.

**2026-12-09T17:11:32Z**

Production split after the memory decision. cff-w74u owns bucketed execution, energy reuse and edit costs. cff-4ybg owns DATA schedule selection and parity. Both are prerequisites for closing this parent.

**2026-12-09T17:22:15Z**

Verified the two small controls by counting the actual schedule stages. The full one-slice rollouts initially had eight apiece. For T-maze integrate the known start prior into its 8-by-4 controlled transition, retaining its 16-way P-substituted observation and four actions. For binary D1 integrate the ordinary terminal sensor into its uniform goal, retaining the learned-transition GFE with concentrations 15 and 1. Sources are models/tmaze.py and models/rollout.py. The derived fixtures converge with four stages and BFE 1.5067283858992018, and two stages and BFE 0.5844787125036004, respectively. The transformation is exact on these retained variables; confidence high. Source counts and synchronized public runs verified.

**2026-12-09T18:42:16Z**

Full compiler branch validation on code head 3bef9b6 passed all 3,605 selected tests in 642.473 s. The first complete run exposed standalone chart compatibility and misplaced registered-kernel ownership checks. Both fixes passed 78 focused tests and the new full gate. The seven added compiler/scheduler tests were included. The 51-block pair improved 3.52x, DATA-hub cutting qualified at 1.88 s, and the approved unrolled fallback measured 35.41 MiB complete XLA footprint, 31.93 MiB temporary, zero change from reference. Perception RSS across 20 edits (36.31 MiB vs 32 MiB target) and the 500-block cold/warm trade-off (13.12 vs 20.94 s cold, 6.82 vs 3.98 s warm) are pending Cooper’s release decision. See the measured tables in #292; #293 tests all five changes together.

**2026-12-09T18:55:44Z**

The combined five-ticket gate passed all 3,655 selected tests in 705.536 s at 4ef605b. Three additional serial fresh-process perception runs on the final code measured +46.77, +39.98, and +31.22 MiB RSS, with zero new compilations apiece. With the original idle measurement (+36.31 MiB), three of four exceeded the original 32 MiB cap. The observed excess reached 14.77 MiB. PR #292 and the combined draft #293 present both release decisions. Keep this ticket in progress pending Cooper’s preferred RSS limit and 500-block planning cold/warm disposition.

**2026-12-10T00:21:02Z**

The PR 293 dashboard on 23f3e50 passed all 3,660 non-slow cases in 591.867 s (four workers). Five opt-in wide cases also passed. Final default 500-block planning: 102 iterations, zero solver compilations, cold 20.495 s, warm median 3.971 s, against 3.98 s fixed-topology baseline. The stage-only planning harness with representative revisions 0 and 2 warmed recorded 2 further XLA compilations; earlier full-revision prewarming answered a different question. See benchmark_stage_edits.py and benchmark_wide_compiler.py.

**2026-12-10T00:25:42Z**

The review changes for native stages, root certification and warm fixed-topology planning are on PR 293. Rebuilt, same-signature graphs pass the whole-solve zero-compilation checks. The previous memory budget with two wide-model warmups is still open: cff-w74u has the first-pass and warmed replay measurements, plus the next affected surface. Keep this ticket in progress for the first encounter with new native shapes.
