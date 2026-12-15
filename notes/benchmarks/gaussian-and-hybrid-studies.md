# Gaussian Precision, Partial-Goal Cliques & MNIW Numerics

[← Benchmarks Index](README.md)

## 1. Float32 Equality Cavities & Kalman Parity (`P4 / H15` & `H150`)
- **Mechanism:** Computing Gaussian equality cavities by excluding the recipient before summing (rather than subtracting the recipient from the total precision) eliminated a `0.00061035` `float32` residual on the 3D PCGym first-order chain.
- **Accuracy gate (`tests/test_first_order_precision.py`):** Both `H=15` and `H=150` trees match dense conditioning within $\sqrt{\epsilon_{\text{dtype}}}$ ($\approx 3.45 \times 10^{-4}$ in `float32`) across uncertainty-scaled means, covariance spectral norms, and $|\operatorname{expm1}(F_{\text{ref}} - F)|$.

---

## 2. Partial-Goal Hybrid Planning Cliques ([D3](../../docs/derivations/D03-gaussian-mixtures.md))
When a goal constrains only position on a 2D `[pos, vel]` state, rank-1 backward mixture messages collapse to vacuous in `Engine.run`. `Engine.plan_hybrid` repairs this via exact path enumeration ($\le 64$ paths) or width-$w$ variational action cliques:

| Task | `Engine.run` (collapsed) | Width-2 Paired Clique | Width-3 Clique | Exact Enumeration |
|---|---:|---:|---:|---:|
| **2-step target switch (`0 -> 2`), $P(a_0 = 2)$** | 21.3% (unchanged) | **97.0%** | **97.0%** | **97.02%** |
| **3-step opposite endpoint pushes** | 50.0% | 50.0% | **83.7%** | **83.70%** |

Width-$w$ sweeps scale as $O(T K^w)$ at fixed continuous dimension, handling the 15-step shared-dynamics chain ($14.3\text{M}$ paths) without enumeration blowup.

---

## 3. Large-Offset `SquareRootMNIW` & Two-Word Checkpoints

| Numerical Stress Case | Standard / Compact Path | High-Precision Path |
|---|---|---|
| **Two unit-variance predictors offset at $2^{27}$** | Dense `MNIW` loses contrast diagonal and raises before commit | `SquareRootMNIW` (`R.T @ R`) retains contrast to $4 \times 10^{-15}$ |
| **1,024 `float32` updates at $10{,}001$ (prior mean $10{,}000$, true scale $950.2$)** | Compact checkpoint reload every tick drifts to `1154.78` ($21.5\%$ error); every 128 ticks gives `949.93` ($0.03\%$) | Uninterrupted or `exact=True` checkpoint reload gives `950.200012` |
| **Tiny `float32` `ComponentBank` merge ($\Delta \approx -8.9 \times 10^{-16}$)** | Device `propose_merge` flags `NUMERICAL_RANGE` | Host `propose_merge_exact` computes exact rational transfer |
