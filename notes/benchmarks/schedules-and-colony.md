# Long-Horizon Rollouts, Colony Throughput & Schedule Benchmarks

[← Benchmarks Index](README.md)

Timings use an Apple M2 Max CPU and JAX 0.10.2, with `float64` unless specified.

## 1. Receding-Horizon Sweep Depth (60-State Aliased Corridor)
- **Horizons $H = 5..20$ (120 sweeps):** GFE planning outperformed QMDP (`0.79` vs. `0.64` success, median `13` vs. `19` steps), scaling linearly from `0.6 s` ($H=5$) to `1.9 s` ($H=20$) per step.
- **Horizon $H = 25$ under-convergence:** Fixed 120-sweep budgets dropped to `0.57` success because messages advance ~1 slice per flooding sweep (residual `5.5` at 120 sweeps vs. `4.9e-4` at 400 sweeps). Always scale `n_iters` with horizon depth and gate on `RunStatus.CONVERGED`.
- **Unannealed transition curiosity (`epistemic_b=True`):** Costs ~4× per slice and over-explores while Dirichlet counts are near-uniform (`0.16` vs. `0.76` task success over 25 Hallway episodes without annealing).

---

## 2. `Colony` Batching Latency (32 Instances)

| Workload | First Call (Host / Compiled) | Warm Repeat | Peak RSS |
|---|---:|---:|---:|
| **32 Hallway ordinary BP (60 damped sweeps)** | — | `2.57 s` (`Colony`) vs. `2.47 s` (32× `Engine`) | — |
| **32 T-maze mixed-GFE (10 trust steps)** | `10.9 s` / `17.4 s` | `2.58 s` (host) → **`0.50 s`** (`compiled_trust_region`, **5.2×**) | `865` / `1,369 MiB` |

---

## 3. Two-Pass Schedules & Fused HMM Scan (`T = 256, K = 2`)

Replacing flooding ($1{,}400\text{–}6{,}500\times$ slower than a specialized smoother) with two-pass tree schedules and fused scan lowering ([`tools/benchmark_hmm_scan.py`](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/benchmark_hmm_scan.py)):

| Executor | Median Warm Time (`T=256, K=2`) | Output Scope |
|---|---:|---|
| Generic two-pass scheduled kernel | `0.705 ms` | All 4,100 directed messages |
| **Fused HMM scan kernel** | **`0.263 ms`** | All 4,100 directed messages |
| Public `Engine.run` (incl. elementwise $64\epsilon$ certificate) | `0.592 ms` | Certified `RunResult` + all beliefs |
| Dynamax full-posterior reference smoother | `0.0454 ms` | Smoothed marginals |
| Dynamax minimal-projection smoother | `0.0186 ms` | Single projected marginal |


## 4. Composed binary sensors

Run `uv run pytest -q -s -m "slow or not slow" tests/test_component_topology.py`.
The public composition path scopes the same sensors as a disjoint union or a
tree. The neutral conditional repeats the branch prior in every column.
With informative links, condition on the root and eliminate leaves independently
to check every signed row, including the extra equality entropies and wires.

Measured on 2026-12-27. State bytes count persistent arrays including parameters,
excluding Python objects and compilation caches. Build includes `compile_template`
and Engine construction on assembled templates. The first public solve includes
binding, initialization and any JIT compilation. Each cell gives one observation,
so timings describe scale and cache reuse only.

| Components | Precision | Disjoint state bytes | Tree state bytes | Build ms, disjoint / neutral | First solve ms, disjoint / neutral | Same tree with informative points, first solve ms |
|---:|---|---:|---:|---:|---:|---:|
| 2 | f32 | 144 | 200 | 17.6 / 14.9 | 267 / 455 | 1.1 |
| 32 | f32 | 2,304 | 4,040 | 23.8 / 47.7 | 294 / 1,476 | 2.2 |
| 128 | f32 | 9,216 | 16,328 | 40.6 / 48.4 | 302 / 2,170 | 4.1 |
| 2 | f64 | 256 | 352 | 19.8 / 15.3 | 272 / 476 | 1.0 |
| 32 | f64 | 4,096 | 7,072 | 24.0 / 23.3 | 312 / 1,593 | 2.2 |
| 128 | f64 | 16,384 | 28,576 | 41.3 / 48.1 | 309 / 2,263 | 4.1 |

Disconnected scopes agree with independent Engine states and one vmapped Colony
batch. The tree has the same evidence and marginals at neutrality. A non-neutral
tree has one joint ledger. Scoring its parts independently loses the dependence.

An impossible measurement produced `INFEASIBLE` with `empty_support` at
initialization, `factor=None` and infinite FE on auto and flood. The failed
`run_tick` returned the previous cursor and state. `require_converged()` refused
a posterior. Separate runs and Colony members retained valid results for the
other sensors. Conflict localization remains in `cwp-a33l`.


## 5. Held decisions across components

The [executable comparison](../../tests/test_connected_decisions.py) uses a fixed
motor owner on a binary plant. The control predicts either persistence or reversal,
with a preference for state 0. Sensor clocks have periods 1–4, the command renews
every third transition and habit counts publish every second transition.
The caller submits the same physical packets and applies the controller's command,
with explicit overrides. No sensor votes or posterior messages pass between agents.

A positive cue on the second transition moves the informative model's root
probability for state 1 to 0.76925. A copied reading contributes no new likelihood.
At the third boundary the root is still at 0.73694 and the next request reverses.
The disconnected graph, its neutral counterpart and the changed cue retain the
previous command. A restart during the hold and another at renewal preserve the
uninterrupted trace. A four-transition path sum checks the evidence and belief.
The signed habit term uses the frozen expected log probability of the applied action.

### Loop calibration

A compatibility factor joins two leaves already connected through the root.
Use the difference between the clamped and empty ledgers because the added factor
also changes the empty partition function. Eight assignments suffice to enumerate
the three relevant states. Each solve starts cold. The other 29 leaves integrate
out exactly. In the 32-component graph, all four solves below converged.

| Precision | Schedule | Maximum undamped log-message change | Maximum marginal error | Signed Bethe FE | Conditional Bethe FE | Exact conditional FE |
|---|---|---:|---:|---:|---:|---:|
| f32 | auto | 4.05e-6 | .02357343 | 1.74107686 | 1.04792973 | 1.15527609 |
| f32 | flood | 6.68e-6 | .02357343 | 1.74107213 | 1.04792501 | 1.15527609 |
| f64 | auto | 5.48e-12 | .02357345 | 1.74107587 | 1.04792869 | 1.15527609 |
| f64 | flood | 8.05e-12 | .02357345 | 1.74107587 | 1.04792869 | 1.15527609 |

### Rolling cost

Reproduce with `uv run pytest -q -s -m slow tests/test_connected_decisions.py`.
On 2026-12-27 each run completed 100 ticks with zero engine or schedule rebuilds.
Steady times exclude four warm-up ticks, packet construction and test oracles.
Sampled bytes include both numerical states and parameters, the encoded cursor,
plant belief and habit counts at ticks 5, 50, 99 and 100. They exclude Python
overhead and JIT caches. One in-process run per row, with possible cache reuse.
Values in each pair are f32 / f64.

| Components | Wiring | Median ms | p95 ms | Max sampled bytes | Max belief error | Max absolute FE error (nats) |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Separate | 3.98 / 4.06 | 5.69 / 5.58 | 11,536 / 13,544 | 1.06e-7 / 2.11e-15 | 6.90e-6 / 2.13e-14 |
| 32 | Neutral | 4.52 / 4.62 | 6.23 / 6.25 | 13,272 / 16,520 | 1.06e-7 / 2.11e-15 | 2.96e-5 / 4.71e-14 |
| 32 | Informative | 4.86 / 4.94 | 6.48 / 6.60 | 13,272 / 16,520 | 1.05e-7 / 2.22e-15 | 3.06e-5 / 4.26e-14 |
| 320 | Separate | 10.34 / 10.37 | 11.87 / 11.55 | 108,470 / 126,606 | 1.06e-7 / 1.37e-14 | 9.63e-5 / 2.84e-13 |
| 320 | Neutral | 13.86 / 13.96 | 15.49 / 15.59 | 126,334 / 157,230 | 1.06e-7 / 1.37e-14 | 4.16e-4 / 7.39e-13 |
| 320 | Informative | 14.86 / 14.72 | 16.37 / 16.32 | 126,334 / 157,230 | 1.76e-7 / 3.23e-14 | 5.06e-4 / 1.65e-12 |

Separate here means a disjoint Template. A second check runs the isolated plant
beside 31 vmapped Colony members. Only their disjoint ledgers are additive.
Many signed entropy corrections cancel in the trees. For small score differences
inspect individual rows and the error at the chosen precision.
