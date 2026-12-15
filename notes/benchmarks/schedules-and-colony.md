# Long-Horizon Rollouts, Colony Throughput, and Schedule Benchmarks

Historical Apple M2 Max measurements extracted from `LIMITATIONS.md` (`S1g`, `S1j`).

## Receding-Horizon Depth & Colony Batching

**S1g. Long receding-horizon plans: measured envelope (2026-07-09).** On a
60-state aliased-corridor planning stack, GFE planning beat a QMDP baseline
(0.79 vs 0.64 success, median 13 vs 19 steps) at horizons 5–20 with
per-env-step planning time growing roughly linearly (0.6 s at H=5 → 1.9 s
at H=20, sweep-dominated), but success *dropped* to 0.57 at H=25 (2.5 s per
step). The degradation is DIAGNOSED: pure under-convergence — messages
travel ~one slice per sweep, and a fixed 120-sweep budget leaves the H=25
control posterior at residual 5.5 (vs 4.9e-4 at 400 sweeps). Fixes are
mechanical, not research: depth-aware/tol-driven sweep budgets in the agent
loop plus warm-started replanning (cff-5edo). Related measured limits:
on an M2 Max CPU (x64, JAX 0.10.2), the ordinary public-API benchmark
uses 32 distinct Hallway priors and 60 damped sweeps. From `51ae6a7` to
`8ae5bdb`, warm Colony time fell from 9.550 to 2.568 s and 32 sequential
Engine runs from 6.430 to 2.466 s. Colony reached 0.96× the throughput of
the compiled sequential runs, below the 8× target. The compiled group made
15 device submissions at both one and 60 sweeps. These medians use one warmup
and three repetitions per arm (`tools/benchmark_ordinary_iteration.py`).
The historical 1.54× CPU ratio used a handwritten batched sweep on a GFE graph. Exact-eligible colony members use
standalone propagation and certification per instance; this preserves exact
schedule semantics but does not yet provide vectorized exact execution.
The default mixed-GFE controller runs per instance. The optional
`outer_solver="compiled_trust_region"` batches deterministic GFE members
with matching chart layouts and support. The host handles hardening and root
certification. A support change or invalid auxiliary proposal can return the
remaining iterations to the host. Adaptive Gaussian and functional solves retain
their existing controllers. On a CPU/float64 32-member T-maze batch with a
10-step trust budget, the first host/compiled calls took 10.9/17.4 s and
the repeated calls took 2.58/0.50 s. Process peak RSS was 865/1,369 MiB.
Those measurements cover one first and one repeat call per mode. The GFE-TM curiosity composite
costs ~4× a plain act() in every slice and its novelty channel outcompetes
the goal channel while counts are near-uniform. After the cff-hp3y cavity and
ledger repair, the like-for-like 25-episode Hallway rerun scored 0.16 success
and 2.650 visitation-weighted transition KL versus 0.76 and 2.534 for the
learn-only/no-curiosity arm: the unannealed channel bought neither task return
nor faster early learning in that setting. Annealing or disabling it is
cff-2gev.
Until cff-5edo lands, require `RunStatus.CONVERGED` and inspect both FE and
message-delta traces before trusting a plan deeper than ~20 slices.
(Small-sample numbers: 14 episodes per horizon —
direction is reliable, third digits are not.)

## Two-Pass Schedules & Fused HMM Scan vs. Reference Smoothers

**S1j. Schedules: measured envelope (cff-d56d, revised 2026-07-27 after
review).** Two-pass schedules make tree and chain inference O(E) with
exact marginals and FE; loopy pure BP gets colored Gauss–Seidel sweeps;
models with iterative structures get block-phased mixed scheduling. Only δ
form constraints and models with nothing schedulable still flood (plus any
run with `damp>0` on an otherwise-exact model). Live matched-shape
reference (same machine, same timing protocol, M2 Max CPU/x64,
`uv sync --group bench` for the reference library; the benchmark asserts
posterior parity against the reference smoother, so both engines provably
solve the same model): hostile K=2 chains run status-bearing at 13-23x the
reference smoother through T=256 (kernel 9-13x; flooding was
1,400-6,500x) — the reference denominator is 14-40 µs, so a few µs of
run-to-run jitter swings that ratio several x; ordinary K=8 chains at
7-8x; LGSSM d=4/m=2 at 15-18x (kernel 13-17x). That straddles the
original 20x envelope with little margin. These July measurements used
the generic scheduled executor. The earlier recorded
minimal-output reference (0.0171-0.0198 ms at T=256) projected only the
requested smoother output inside JIT (and supplied precomputed HMM
likelihoods), allowing XLA to eliminate the rest of the posterior work; it
is ~1.5-2x faster and remains a useful strict kernel ceiling, but it is a
different output contract rather than machine variance. Honest residuals:
the exact certificate is elementwise,
`max(|new-old| / (1+|old|)) <= 64 eps`, so neither graph depth nor an
unrelated large-magnitude block can widen it. Gaussian readouts now group
same-dimension edges and allow a named subset. Quoted inference timings
above retain their original output contracts. The HMM slice lowering covers
one square transition and emission of the same cardinality with a ternary
equality in the recognized port order. Rectangular emissions, max-product,
other phase groupings, and Gaussian chains use the generic schedule.
On the M2 Max CPU in x64, the T=256, K=2 fused kernel took 0.263 ms
for all 4,100 message values, compared with 0.705 ms for the generic
kernel. The strict smoother took 0.0186 ms and the full-posterior smoother
0.0454 ms. The public CFFG solve including certification took 0.592 ms.
These are medians of 40 synchronized calls after 20 warmups.

Run `uv run --group bench python tools/benchmark_hmm_scan.py --output FILE`
to compare both propagation kernels and the two live Dynamax references.
