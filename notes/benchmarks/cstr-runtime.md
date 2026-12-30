# CSTR Nonlinear Planning & Directed-Chain Speedups

[← Benchmarks Index](README.md)

## 1. Directed Taylor Chain Acceleration (`P4 / H15` Wide-Prior Reactor)

**Setup:** 4-history / 15-horizon CSTR reactor with 4 RK4 substeps (`P0 = diag(1, 1, 1e-4, 1)`, `Q = diag(1e-5, 1e-5, 4e-6, 0.25)`, `tol = 1e-6`, Apple M2 Max CPU, Python 3.12.13, JAX 0.10.2). Compares the coupled outer trust-region solver against the specialized CPU directed Taylor pass (`directed_chain_certified`).

| Workload | Coupled Baseline (s) | Directed Pass (s) | Speedup |
|---|---:|---:|---:|
| Cold first solve (incl. JAX compile) | 130.715 | 26.480 | **4.9×** |
| Warm repeated-base plan | 36.931 | 0.106 | **348.8×** |
| Warm changed-observation plan | 120.678 | 0.108 | **1,122.3×** |

**Accuracy parity:** Across all 9 test cases, maximum whitened mean/covariance discrepancies were $2.72 \times 10^{-5}$ / $1.14 \times 10^{-6}$, normalized FE difference was $8.32 \times 10^{-8}$, and planned coolant mean differed by $4.21 \times 10^{-6}\text{ K}$ with zero warm JIT retracing across mask changes. (Sigma-point startup fails explicitly on this wide prior with `improper_tilt`.)

---

## 2. Narrow-Prior `H2` Envelope & Actuator-Bound Tracking

- **Supported 2-step fixture (`examples/cstr_planning.py`):** `past=0, horizon=2`, `P0 = diag(0.01, 0.001, 1e-4, 0.1)`, current state `[0.8, 330 K]`, goals `[0.85, 298.5 K]`. Passes both Taylor and sigma-point checks in `float32` and `float64` across $Q_p \times \{0.01, 1, 100\}$ (`tests/test_cstr_envelope.py`).
- **Actuator box evaluation (`BoundedChainRegion`):** Conditioning the certified `H2` Taylor trajectory on $[295, 302]\text{ K}$ coolant bounds shifts the first command by $+0.672\text{ K}$ and changes one-step concentration tracking error by $+0.00106$ (`tools/cstr_bounded_comparison.py`).

## Reproducers
- Runtime benchmark at [revision bc4868af](https://github.com/engimatic-systems/cffg/blob/bc4868af9bf35e0521b7f39972894a383214920b/tools/benchmark_adaptive_runtime.py) uses `uv run python tools/benchmark_adaptive_runtime.py --output /tmp/cstr-runtime.json`
- Bounded comparison: `uv run python tools/cstr_bounded_comparison.py`
