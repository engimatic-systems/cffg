---
id: cff-w74u
status: in_progress
deps: []
links: []
created: 2026-12-09T17:11:32Z
type: task
priority: 2
assignee: coopwilliams
parent: cff-qj57
tags: [compiler, schedule, performance]
---
# Reuse bucketed categorical stage plans and energy across structural edits

## Background
Wren rebuilds engines as the graph changes. A closure over each set of factor and parameter addresses forces XLA to compile the same calculations again. The memory comparison approved by Cooper measures total temporary workspace relative to the unrolled trust-region fallback.

## Outcomes
Implement cff-qj57 criteria 1.2.1–1.2.4, 2.1–2.3, the bucket controls in 2.5, and 3.1.1–3.3. Compare 51- and 500-block public runs and the 20-edit sequence against unrolled execution. Record cold compile plus first solve and energy, warm costs at capacity boundaries, XLA counts, peak fallback workspace and steady process memory. Keep opt-out and tiny-graph behavior. Retain exact support, statuses, failure attribution, and energy under both precisions.

## Method
Architecture change path ‘Runtime numerical or status invariant.’ Compare host/JIT, flooding/scheduled, single/Colony; model serialization and learning checkpoints are unchanged. Exercise sparse and empty support, vacuous messages, dtype-scaled guards, and large cardinalities. Reuse shape-specific local rules and supply active indices and ranks at runtime. Evaluate padding and checkpointing in the benchmark before enabling migration by default.

## Definitions
A bucket is capacity reserved for a range of active row counts. XLA temporary workspace is the compiler's intermediate storage for one whole executable. Net RSS is the change in resident process memory after warm-up. DATA-conditioned scheduling is handled separately.


## Notes

**2026-12-09T17:11:44Z**

Side research: Wren has 15 GFE cardinality pairs and 50 active members, with the largest 17x32. The original planning edit sequence changes member counts within an already present set of cardinality pairs. Bucket rows first, retain exact GFE cardinality. Use normalized uniform dummy sensor columns/preferences and cavity before Newton, mask status and energy before reduction, drop inactive scatters, keep static result indices separate from failure ranks. The 504x56x9 deterministic transition has 504 supported entries out of 254,016, so universal table padding would greatly inflate work. The ordinary single-engine reference actually evaluates the dense path. Sources: rules.gfe_update_stats, gfe_energy_stats, execution/synchronous.py, execution/failures.py, execution/indexed_transition.py, and fixture group counts. High confidence in shape inventory and mathematical dummy row; wall time requires benchmark.

**2026-12-09T17:26:25Z**

Measured two candidate designs on the real 65-stage planning fixture before default migration. One groups stage dispatch by factor and row capacity, pads B+1 widths (including 17) to the next capacity and drops all inactive scatters and failures. A second derives three independent levels from read/write hazards, pools supported assignments across arities, and reduces them in indexed log space. Both match the reference 60 sweeps and physical BFE 87.34498239806976. Initial speed measurements while validation was active are exploratory; isolated cold and warm comparisons follow.

**2026-12-09T17:29:15Z**

Added a separate ledger experiment. Pooled categorical factors, interior-edge entropy, and fixed observation GFE terms use dynamic bucketed arrays; unused GFE members get a uniform proper channel and zero energy contribution. The original per-group GFE Newton and entropy cutoff are retained. The first wide trial matched physical free energy to 9e-14 and the reference sixty iterations. Final isolated comparisons include traditional and packed ledger modes; this tooling does not by itself migrate either public controller.

**2026-12-09T17:42:07Z**

Through the public trust solver, the final 20-edit diagnostic before adapter migration matched the original posteriors and statuses but grew 2894.69 MiB net and recompiled on every edit (three events on an identical return graph). The stage-only program needed zero new compilations inside two warmed perception signatures and one planning signature. Complete results at ~/agent-share/pr285/full-planning-edits.json. Idle benchmarks: packed trust 8.545 s cold/0.8001 s warm vs 15.512/0.8285 unrolled, identical 116 iterations, max action error 8.3e-17. The boundary row solver and both tiny controls met warm bounds. Cooper requires the observed path to beat 9.96 s cold, otherwise drop it. The production DATA implementation is moving into #291. Next migrate whole public forward/energy wrappers to dynamically supplied operands, then repeat all 20 edits and the cold pair.

**2026-12-09T17:55:39Z**

Whole-Engine production validation now uses shape-keyed BP, fixed GFE and physical energy executables. Actual build+first solve+energy for the 51-block pair provisionally fell to 7.47 s from 25.90 s (3.47x). First public planning edit series with representative warm signatures had zero execution compilations and 19.92 MiB net process RSS. Perception also had no execution recompilation but crossed the 32 MiB target. Live-array accounting after each collected Engine showed no live Engine, Arena or ForestData and one scalar JAX array. Investigating allocator workspace, support tables and setup. Numerical review: retain the native precision or use reference execution, keep exact latent and sensor cardinalities for the Newton stopping boundary, match stationary GFE summation and reject logits distinguishable from finite NEG. Sources: rules.gfe_stationary_stats, gfe_energy_stats, lifecycle.initial_parameters and runtime_checks. Mixed cases and zero support pass in float32/float64.

**2026-12-09T18:06:46Z**

Compiler packing now validates the transition axis directly, writes each log potential into its final contiguous group row at native precision, and gives the immutable arena ownership of fresh buffers from the three exact built-in packers. Overrides still receive separate snapshots. On joint/move/domain/before0 (9×504×56), the host packer peak fell from 6,354,957 to 2,289,184 bytes with bitwise-identical values. Removing the duplicate snapshot then reduced full 51-block resolve peak from 5,960,669 to 3,960,986 bytes. Sources: discrete_kernels._pack, kernels.packed_parameters, registered.packing.pack_discrete and FrozenArray. CPU RSS through 20 public perception edits cleared the 32 MiB limit at 31.61 MiB in the first post-packing run; repeating after narrowing the scheduled reductions.

**2026-12-09T18:07:04Z**

Cooper selected the faster unrolled derivative fallback when its complete XLA temporary workspace is within the 2× cap. The 51-block reference measured 33,482,328 B (31.93 MiB), versus 23,890,144 B (22.78 MiB) for per-stage checkpointing. The latter instrumented run took 500.5 s vs 116.6 s for 25,136 linear iterations. Public forward solves and energy remain bucketed. The production derivative dispatch now uses native unrolled stages; remeasuring its full footprint against the reference.

**2026-12-09T18:24:36Z**

Final CPU qualification, 51 blocks. The cold perception/planning pair took 7.36 s against 25.90 s original and 22.99 s on this head unrolled (3.52x and 3.12x). Perception took 1.88 s cold and 6.20 ms warm with the observed-DATA schedule, beating the 9.96 s cutoff. Planning took 5.48 s cold and 544.47 ms warm. The tiny T-maze and D1 warm ratios were 1.024 and 1.016; above the 52-block capacity boundary the warm ratio was 0.869. The real two-step Steihaug fallback used 31.93 MiB of XLA temporaries, 35.41 MiB total inputs+outputs+temporaries, each with zero delta from the original unrolled implementation, against the 63.86 MiB temporary limit. Rebuilding 20 Engines after signature warm-up recorded zero new solve or energy XLA compilations in both workloads. Idle-host RSS grew 21.88 MiB planning and 36.31 MiB perception; an earlier perception run grew 31.61 MiB. At 500 blocks, planning cold improved from 20.94 to 13.12 s and warm rose from 3.98 to 6.82 s, with identical status, iteration count and action probabilities to 1.87e-17. Cooper has been asked about the perception RSS exception and the 500-block warm trade-off. Numerical and timing receipts are linked by reproduction commands in PR #292.

**2026-12-09T23:32:31Z**

PR 293 requires registered, traceable bucketed stages. Architecture rows: new factor or rule family and runtime numerical or status invariant. Check exact, colored, mixed, observed DATA, single, vmap, candidate and reverse-mode paths. Flooding and mixed synchronous factors retain their shared local owners. Serialization N/A. Preserve native float32, exact log zeros, inactive writes and failure ranks. Perception RSS acceptance: Cooper accepts +31–47 MiB after 20 edits with zero new compilations.

**2026-12-09T23:44:24Z**

Research question: which compilation boundaries must share operands? ScheduleProgram stages, observed exact units, mixed iter_step/prime/reconstruction, native BFE, CompiledIteration and the OuterKernelProvider candidate wrappers. Each Colony member must retain its own parameters, observations and failure ranks. Sources: schedule_program.py, compiled_iteration.py, outer_kernels.py, colony.py. High confidence. PR 293 explicitly preserves short small-model numerical and Colony checks. The prior dashboard attributed 16.249 aggregate worker seconds to the three newly slow scale tests. Those marks alone cannot guarantee a 105-second wall reduction.

**2026-12-09T23:48:18Z**

Replaced the categorical interpreter with device scans calling ScheduledExecutors. The three family rewire tests compare native propagation with the unrolled schedule under jax.no_tracing. Changed active-row counts and batched parameter edits also run under no_tracing. 500-block CPU planning at the release settings (budget 256, tol 1e-8) converged in 102 iterations, cold 20.47 s, warm median 3.889 s over three runs, zero derivative compilations. The standalone planning-stage harness measured zero new compilations over its 20 warmed edits; this measures stages only. Artifact: /tmp/cffg-293-stage-edits.json.

**2026-12-10T00:10:07Z**

The native sweep, physical ledger and ordinary support predicate now receive incidence tables through their existing numerical owners. Public Engine.run plus Engine.bfe under jax.no_tracing reuse a warmed exact solve after an actual parent rewire for noisy_max, additive_logit, and gaussian_affine. A two-member loopy Colony reuses the vmapped executable across parent rewires for both discrete families. Eleven independent fixtures compared the bucketed sweep and BFE with their unpadded counterparts, including parameter-edge learning, EF, hybrid GFE and recurrence. Forced slow selection: all five wide multi-parent and 33-sensor cases passed.

**2026-12-10T00:21:52Z**

A fresh CPU process warmed one 3/5-parent additive_logit tree, then rebuilt it after each of 20 distinct parent permutations. All 21 public run+BFE evaluations converged with distinct physical energies. The edits caused zero new XLA compilations and +0.25 MiB net RSS. This measures new wiring at a fixed native signature. Receipt: ~/agent-share/pr285/pr293-parent-rewires.json.

**2026-12-10T00:25:42Z**

Final wide CPU validation at code head 23f3e50 used two consecutive public Engine.run + Engine.bfe edit series per process. With the same two representative warmups as the earlier PR receipt (perception 0/9 and planning 0/2), the first 20 edits compiled 24 executables across 12 perception edits, +7024.17 MiB RSS, and 11 across 3 planning edits, +2006.84 MiB. A second pass through all 20 edits in those processes compiled zero executables with +0.41 MiB perception and +8.45 MiB planning RSS. Every status and iteration count matched the original receipts; maximum absolute FE differences were 1.71e-13 and 3.42e-13. The earlier +31–47 MiB two-warmup result does not carry over to this native implementation. The outstanding work is to make changing member/parameter bank lengths and group signatures cheaper for the enclosing solver. Receipts are ~/agent-share/pr285/pr293-{perception,planning}-{first,replay}.json. Reproduce with tools/benchmark_wide_compiler.py CASE --stages bucketed --edits --warm-revisions 0 R --budget 256 --tol 1e-8 --warm 0 --output FILE, then invoke main again in the same process without --warm-revisions.
