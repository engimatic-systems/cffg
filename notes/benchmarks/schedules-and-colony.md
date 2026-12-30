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
