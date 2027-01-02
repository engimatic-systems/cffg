---
id: cw-azak
status: closed
deps: [cwp-h6o0]
links: []
created: 2026-12-30T19:36:14Z
type: task
priority: 2
assignee: coopwilliams
---
# Recover the warm suite budget while preserving Gaussian control coverage

The rolling sensing dashboard took 485 s. Adding conditional preferences and signed Gaussian projection brought a fresh run to 620 s and a repeat to 549 s (4404 pass). Study repeated work in the linear kernels and expensive control examples while retaining correctness checks.

## Design

Pre-code check — Runtime numerical or status invariant and tooling. Compare warm full dashboard and recurring focused timings, then reuse existing pure computations or remove redundant test variants where the same oracle and robustness contracts already run. Keep four workers, all hostile numerical checks, Studio selection, and strict suite exit. Check trace compatibility in JIT, vmap, both schedules, ordinary and bound active paths. No schema change.

## Acceptance Criteria

A complete passing dashboard meets the warm 500s target. No coverage trade or weakening assertions. Record any changed selection and measure affected kernels.


## Notes

**2026-12-30T19:41:56Z**

Seven warm cases under a fresh Python process (overlapping intervals, auto/flood one bound, switched bounded reversal, Kalman smoother, fixed separator growth, signed upstream feedback) took 43.27 s. An isolated trial with jax.jit on ordinary linear and mixture rules reused the shape-local traces in 31.27 s. SQL cache reads <0.2 s in cProfile. Keep the cache and suite selection unchanged. Include the corresponding mixture-linear energy boundary for dispatch symmetry. Verify both derivative and primal paths.

**2026-12-30T19:47:16Z**

The actual decorated kernels pass 324 related tests including slow variants, both schedules, bounded actions, partial rank, derivatives and f32/f64. First focused run 40.92 s, fresh-process repeat 31.54 s. Unchanged selection, same cache budget.

**2026-12-30T20:10:26Z**

Where is repeated work? Either form of Gaussian projection needed both mean and covariance and traced two independent guarded solves, and bounded actions reevaluated the same quadrature directly on each read. Reuse GAUSSIAN.from_natural and the lazy registered statistics adapter. Keep ledger and support checks. Sources gauss, mixture_evidence, mixg, gaussian_interval_kernels, IntervalSupport. High confidence. Local lower-level JIT probe took 30.05 s over the same 7 cases. No global state or command cache.

**2026-12-30T20:16:06Z**

Confirmed 415 related tests in 240 s including slow variants across extended exponential-family, mixture, bounded control, admission and import contracts. One guarded joint mean and covariance solve replaces separate calls. No tolerance or selection changes.

**2026-12-30T20:40:56Z**

Worker order and compilation — the standalone bounded reversal took 39s and then 15s with one stable XLA cache entry. After related tests it took 34s, with 21 extra lowered functions including 7 Cholesky bodies. Probe stable whole-file assignment in temporary tooling while keeping the same 4 workers, selection, verification and JAX cache. Secondary source review found duplicate differentiated propagation in schedule_program._native_mixed_step and repeated JVPs in outer_trust, strong source evidence though unmeasured speedup.

**2026-12-30T20:58:38Z**

Design refinement after the measured 552s dynamic and 572s/433s stable-order runs (4,404 passed, three skips). Keep xdist loadfile scheduling, group whole files deterministically by repository path across the requested worker count only for cache-enabled full dashboard runs. No persisted timing data or path lists. Preserve per-worker receipts, parallel and serial node IDs, uncached and direct runs, failure gates and 2 GiB maximum. Add a two-seed subprocess comparison.

**2026-12-30T21:15:41Z**

Closed with full dashboard 4,405 passed, 3 skipped after the final edit. First run 574.8 s and unchanged repeat 421.1 s vs 552.2 s dynamic. The temporary scheduler used a measured table. The committed hook needs only a file path and worker count. 59 focused tooling tests passed, including repeated two-worker collection and owner receipts under distinct PYTHONHASHSEED values. Direct pytest, serial, partial and --no-jax-cache commands retain existing dispatch. Keep all tests and status gates. Recheck balance as new files are added.
