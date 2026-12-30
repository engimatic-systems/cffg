# Long-Horizon Rollouts, Colony Throughput & Schedule Benchmarks

[← Benchmarks Index](README.md)

All timings below were measured on an Apple M2 Max CPU (`float64`, JAX 0.10.2).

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
