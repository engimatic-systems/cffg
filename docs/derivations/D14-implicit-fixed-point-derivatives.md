[← Back to Derivations Index](README.md)

# D14 — Total Derivatives of an Adaptive Neural Fixed Point

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `FixedPointDifferentiator` (`vm/implicit.py`), `RootProgram` (`vm/fixed_point.py`), `NeuralParameters` / `MeanTrainer` (`vm/trainable.py`), `GaussianAmortizer` |
| **Objective / Bound Contract** | Exact total implicit derivative $\frac{dE}{d\theta}$ of the converged surrogate ledger at a certified isolated root |
| **Code & Test Anchors** | `tests/test_fixed_point_gradients.py`, `tests/test_neural_training.py`, `tests/test_neural_gfe.py`, `tests/test_hybrid_gfe.py`, `tests/test_amortization.py` |

## Plain-English Intuition

When a neural network parameterizes the conditional mean $g_\theta(x)$ of a [D13](D13-adaptive-nonlinear-gaussian.md) nonlinear Gaussian factor, perturbing a weight $\theta$ alters the converged Bethe surrogate ledger $E(u^*(\theta), \theta)$ through three coupled pathways:
1. the direct dependence of the local conditional energy on $g_\theta$,
2. the induced shift in the converged graph messages $u^*(\theta)$, and
3. the induced shift in the adaptive Taylor or sigma-point linearization charts $c(u^*(\theta), \theta)$.

Because `D13` solves a coupled message-and-chart fixed point rather than minimizing $E$ with respect to chart movement, $\partial_u E(u^*, \theta)$ does **not** vanish at convergence — ruling out any frozen-factor envelope or `stop_gradient` shortcut. Differentiating the fixed-point equation $R(u, \theta) = T(u, \theta) - u = 0$ via the implicit function theorem captures all three pathways in a single transposed linear solve using matrix-free vector-Jacobian products (VJPs) and restarted GMRES, requiring neither solver unrolling nor a dense graph Jacobian.

## Formal Derivation & Update Rules

### 1. Implicit Adjoint System and Certification

Let $u$ denote the gauge-reduced whitened message coordinates, $\theta$ the unique serialized parameter blobs, $R(u, \theta) = T(u, \theta) - u$ the complete outer update residual, and $E(u, \theta)$ the full Bethe/GFE surrogate ledger (including adaptive chart coefficients and interior edge-entropy corrections). At a locally isolated differentiable root $R(u^*, \theta) = 0$ with nonsingular Jacobian $R_u = \partial_u R(u^*, \theta)$, implicit differentiation gives

$$
R_u \frac{du^*}{d\theta} + R_\theta = 0, \qquad
R_u^\top \lambda = E_u, \qquad
\frac{dE}{d\theta} = E_\theta - R_\theta^\top \lambda,
$$

where $E_u = (\partial_u E)^\top$ and $E_\theta = (\partial_\theta E)^\top$. Fixed Gaussian whitening matrices merely change the coordinate chart for $u$ and do not freeze adaptive coefficients.

**Architectural and numerical invariants:**
- **Single-source composition:** `fixed_point.RootProgram` supplies the identical belief reconstruction, message map $T(u, \theta)$, and ledger $E(u, \theta)$ to both the inference solver and the implicit differentiator. `trainable.NeuralParameters` routes each unique weight blob into all packed readers so reverse-mode VJPs automatically sum tied-parameter gradients.
- **Matrix-free adjoint certification:** `vm/implicit.py` verifies a fresh root residual and surrogate-stability certificate (`D13` §5, rejecting stale states after weight or data binds), solves $R_u^\top \lambda = E_u$ via JAX VJPs and restarted GMRES, recomputes the unpreconditioned transposed residual $\|R_u^\top \lambda - E_u\|$, and rejects non-finite iterates, exhausted Krylov budgets, or adjoint amplification exceeding working dtype resolution.

### 2. Qualification Benchmarks: Learning, Hybrid GFE, and Amortization

- **Noisy nonlinear regression (`tests/test_neural_training.py`):** 17 input centers $c \in [-1.6, 1.6]$ with input uncertainty $\sigma_x = 0.04$, true mean $\tanh(2x)$, and observation noise $\sigma_y = 0.08$ (Threefry keys `3101`, `3102`). Training a 7-parameter `1-2-1` $\tanh$ network (init key `71`) for 32 full-batch Adam steps ($\text{lr} = 0.03$, $\beta = (0.9, 0.999)$, $\epsilon_{\mathrm{adam}} = \sqrt{\epsilon_{\mathrm{dtype}}}$, objective scaled by $1/17$) via exact implicit gradients reduces held-out 16-midpoint mean-function RMSE from `0.1721923` to `0.04896684` (outperforming the exact uncertainty-aware affine optimum `0.2341921`, evaluated against the analytic fixed-cavity scalar loss $\operatorname{mean}_c\!\left[\tfrac{1}{2}\log(2\pi S_c) + \frac{(y_c - g(c))^2}{2 S_c}\right]$ with $S_c = 0.08^2 + 0.04^2 g'(c)^2$) while lowering mean surrogate energy from `0.6313725` to `-1.1958261`.
- **Sparse hybrid GFE derivatives (`tests/test_neural_gfe.py`, `tests/test_hybrid_gfe.py`):** Total implicit gradients match re-solved central finite differences when a neural mean drives a hybrid GFE composite containing active regimes alongside an exactly excluded zero-mass regime (keeping masked log operands finite without injecting epsilon mass), including float32 32-regime checks, zero-mass transition-mixture rows, and analytic occupied-label Gaussian overlap derivatives for the pairwise entropy bound.
- **Recognition amortization (`tests/test_amortization.py`):** `GaussianAmortizer` fits an affine initializer over powers $0, \dots, 7$ of a scaled observation average using 17 certified roots of two noisy $\tanh$ sensors sharing a latent Gaussian variable in a fixed central whitening chart. Across 32 held-out observation pairs (Threefry key `3201`; 10,000 paired bootstrap resamples with NumPy seed `3202`), warm-starting from the amortizer converges to identical Gaussian moments and energies while reducing outer map evaluations by a mean of `20.3125` (95% CI `[17.4375, 23.40625]`) and solver iterations by `1.4375`.

## Scope & Executable Anchors

- **Validity boundaries:** Requires a locally isolated differentiable fixed point with nonsingular $R_u$ (pointwise numerical certificates verify local residual tolerance, not global root uniqueness). Stochastic $\mu_3$ importance-sampling updates ([D6b](D06b-functional-mu3.md)) and discrete hard-argmax point decisions lie outside this differentiable contract.
- **Executable verification:**
  - `tests/test_fixed_point_gradients.py` — verifies Taylor and sigma-point implicit gradients against independently re-solved central finite differences (including step-halving convergence) on two coupled, weight-tied 4-parameter $\tanh$ sensors in float32 and float64, plus stale-state rejection, tied-reader accumulation, and GMRES budget exhaustion.
  - `tests/test_neural_training.py`, `tests/test_neural_gfe.py`, `tests/test_hybrid_gfe.py`, `tests/test_amortization.py` — pin the training, sparse hybrid GFE, and amortized initialization benchmarks above.
