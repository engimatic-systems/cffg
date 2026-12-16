[← Back to Derivations Index](README.md)

# D13 — Adaptive Nonlinear Gaussian Conditionals

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `gaussian_nonlinear` (`FunctionSpec` Taylor & scaled unscented charts), `gaussian_readiness`, outer residual solver |
| **Objective / Bound Contract** | Conditional frozen-chart Gaussian Bethe surrogate at certified adaptive root (no upper/lower bound direction on nonlinear $-\log Z$) |
| **Code & Test Anchors** | `tests/test_nonlinear_rules.py`, `tests/test_gaussian_readiness.py`, `tests/test_adaptive_startup.py`, `tests/test_nonlinear_engine.py`, `tests/test_cstr_planning.py`, `tools/benchmark_cstr_chain.py` |

## Plain-English Intuition

A nonlinear Gaussian factor models a smooth deterministic predictor $g_\theta(x)$ corrupted by additive Gaussian noise: $Y \mid X, \theta \sim \mathcal{N}(g_\theta(X), V)$ with $V \succ 0$ (serialized portably via a `FunctionSpec` plus parameter and noise blobs). Given a strictly proper Gaussian input cavity $\mathcal{N}(m, P)$, the engine approximates the curved conditional locally by an affine Gaussian chart $f_c(y \mid x) = \mathcal{N}(y; A x + b, \Omega)$ using either a first-order **Taylor** tangent at $m$ or **scaled unscented sigma-point** statistical regression across $m \pm \sqrt{d}\,\operatorname{chol}(P)$.

Because neighboring factors update the input cavity $(m, P)$ during message passing, the local affine coefficients $c = (A, b, \Omega)$ move with the messages. Inference is therefore a **coupled fixed-point problem** $R(s; \theta) = T(s; \theta) - s = 0$ over whitened message coordinates $s$, globalized via [D7](D07-mixed-gfe-stationarity.md)'s matrix-free trust-region residual solver rather than monotone free-energy descent.

Two operational subtleties shape the runtime:
1. **Partial-information startup on planning chains.** On a fresh multi-step chain, backward partial goal messages can reach a transition before its forward prior arrives. A positive-semidefinite precision with null directions represents an unnormalized flat potential along unanchored axes — *not* a zero-variance pseudoinverse Gaussian. A scale-invariant rank classifier (`input_readiness`) defers callback evaluation on neutral startup sites with consistent partial cavities until the forward sweep supplies a proper input.
2. **Exact single-pass fixed point on directed prefix chains.** Whenever removing each nonlinear transition disconnects upstream states and observations from downstream goals (as in open-loop CSTR trajectory windows), a single forward filter pass determines every Taylor Jacobian $A_t = D g_\theta(m_t)$ in causal order, and a single backward Gaussian likelihood pass completes the exact adaptive fixed point.

## Formal Derivation & Update Rules

### 1. Local Taylor and Sigma-Point Charts

Given a strictly proper input cavity $\mathcal{N}(m, P)$ ($m \in \mathbb{R}^d, P \succ 0$), construct the normalized affine conditional $f_c(y \mid x) = \mathcal{N}(y; A x + b, \Omega)$ with chart coefficients $c = (A, b, \Omega)$:

- **First-order Taylor chart:**
  $$
  A = D g_\theta(m), \qquad b = g_\theta(m) - A m, \qquad \Omega = V.
  $$

- **Scaled unscented sigma-point chart ($\alpha = 1, \beta = 2, \kappa = 0$):** Form $2d + 1$ points $x_0 = m$ and $x_k, x_{d+k} = m \pm \sqrt{d}\,\operatorname{chol}(P)_{:,k}$ for $k = 1, \dots, d$, with mean weights $w_0 = 0$, $w_i = \frac{1}{2d}$ ($i \ge 1$) and center covariance weight $2$. Letting $\bar{g} = \sum_{i=1}^{2d} w_i g_\theta(x_i)$, cross-covariance $C = \sum_{i=1}^{2d} w_i (x_i - m)(g_\theta(x_i) - \bar{g})^\top$, and regression residuals $r_i = g_\theta(x_i) - \bar{g} - A(x_i - m)$:
  $$
  A = C^\top P^{-1}, \qquad b = \bar{g} - A m, \qquad
  \Omega = V + \sum_{i=1}^{2d} w_i r_i r_i^\top + 2 r_0 r_0^\top.
  $$

Writing $\Omega - V$ as a nonnegative sum of residual outer products avoids subtracting two nearly equal covariance matrices without adding ridges or eigenvalue clips. If any perturbation $\pm\sqrt{d}\,\operatorname{chol}(P)_{:,k}$ vanishes under floating-point addition to $m$, the rule fails explicitly with `UNREPRESENTABLE_SIGMA_POINTS`. Both charts recover exact linear-Gaussian factors when $g_\theta$ is affine.

### 2. Scale-Balanced Input Readiness and Bounded Startup

`gaussian_readiness.input_readiness` classifies an incoming natural pair $(\eta, \Lambda)$ into `READY`, `PARTIAL`, or `INVALID` without returning moments or messages:
- **`READY`:** finite $\eta$ and strictly proper $\Lambda \succ 0$.
- **`PARTIAL` ($\eta \in \operatorname{Range}(\Lambda)$ within working resolution):** requires finite symmetric $\Lambda$ with nonnegative diagonals, exact signed zeros (rejecting subnormals via bit checks, since some JAX backends flush subnormals during scaling) on any zero-diagonal row/column and corresponding $\eta$ entry. Setting $D_{ii} = \sqrt{\Lambda_{ii}}$ on positive diagonals ($D_{ii} = 1$ on zero rows) gives scale-invariant $C = D^{-1}\Lambda D^{-1}$ and $z = D^{-1}\eta$. When non-structural null directions may exist, eigendecompose $C = V\operatorname{diag}(\lambda)V^\top$ and define the error envelope ($s = \|C\|_\infty$, $\epsilon = \operatorname{finfo}(\text{dtype}).\mathrm{eps}$):
  $$
  E = \|C V - V\operatorname{diag}(\lambda)\|_F + s\left(\|V^\top V - I\|_F + 8 d \epsilon\right).
  $$
  Retain eigenvalues $\lambda > E$; require $\lambda_{\min} \ge -E$, a nonempty retained subspace, spectral separation $\mathrm{gap} > 2E$ with $u = \frac{E}{\mathrm{gap} - 2E} \le \sqrt{\epsilon}$, and nullspace compatibility on every discarded axis $j$:
  $$
  |v_j^\top z| \le 16 d \epsilon\,(|V|^\top |z|)_j + (u + 4\epsilon)\|z\|_2.
  $$

**Bounded startup protocol.** Before waiting, startup validates noise $V \succ 0$, parameters, output finiteness/symmetry, and (for unobserved outputs) strict propriety of $V^{-1} + \Lambda_y \succ 0$ (necessary for Taylor and sufficient to rule out sigma-point rescue since $\Omega \succeq V \implies \Omega^{-1} \preceq V^{-1}$). A site may defer *only* if both outgoing roles held exact zeros at run entry, it has not yet latched admission in the current run, and its input is `PARTIAL`. Serial conditional mapping suppresses physical callback execution on waiting sites; every startup sweep counts toward `n_iters`, and loss of `READY` status after admission fails immediately.

### 3. Tilted Moments and Schur-Eliminated Replacement Sites

With incoming cavities $(\eta_x, \Lambda_x)$ and $(\eta_y, \Lambda_y)$ and $W = \Omega^{-1}$, an unobserved joint tilted Gaussian $\mathcal{N}(Q^{-1}h, Q^{-1})$ has natural parameters

$$
h = \begin{bmatrix} \eta_x - A^\top W b \\ \eta_y + W b \end{bmatrix}, \qquad
Q = \begin{bmatrix} \Lambda_x + A^\top W A & -A^\top W \\ -W A & \Lambda_y + W \end{bmatrix}.
$$

Outgoing replacement sites subtract the recipient's cavity (EP convention; individual sites may carry negative precision so long as tilted and aggregate edge beliefs remain proper). To prevent a strong input cavity $\Lambda_x$ from numerically swamping a weak backward site during marginal subtraction, the input replacement site is evaluated via Schur elimination with $S = W + \Lambda_y$:

$$
\Lambda_{\mathrm{site},x} = A^\top \operatorname{sym}(W S^{-1}\Lambda_y) A, \qquad
\eta_{\mathrm{site},x} = A^\top W S^{-1}(\eta_y - \Lambda_y b).
$$

The forward replacement site is the predictive Gaussian $\mathcal{N}(A m + b,\; \Omega + A P A^\top)$. When output $y$ is observed, the backward input site reduces to $\big(A^\top W(y - b),\; A^\top W A\big)$ with tilted input covariance $(\Lambda_x + A^\top W A)^{-1}$ (and the `DATA` predictive excludes its own observation).

### 4. Frozen-Chart Bethe Surrogate Energy

At held coefficients $c = (A, b, \Omega)$, the node free-energy term is $F_f(q_f; c) = \mathbb{E}_{q_f}[\log q_f - \log\mathcal{N}(y; A x + b, \Omega)]$. For an unobserved joint belief $q_f = \mathcal{N}(\mu, C_q)$ of dimension $n = d_i + d_o$ with residual operator $B = [-A,\; I]$:

$$
F_f(q_f; c) = \tfrac{1}{2}\left[-\log\det C_q - n(1 + \log 2\pi) + d_o\log(2\pi) + \log\det\Omega + (B\mu - b)^\top W(B\mu - b) + \operatorname{tr}(W B C_q B^\top)\right],
$$

while an observed output takes differential entropy over the latent input $x$ alone. Adding $+H(q_e)$ per interior Forney edge defines the global surrogate $F(q; c)$. Varying $F(q; c)$ at *frozen* $c$ subject to first/second-moment edge matching yields the tilted belief and replacement sites above. Because adaptive inference enforces $c_f = C_f(\text{cavity}_f)$ simultaneously, the total derivative $\frac{d}{dq}F(q; C(q))$ contains $\partial_c F \cdot \partial_q C \ne 0$ and does not vanish at the root — requiring the implicit adjoint system of [D14](D14-implicit-fixed-point-derivatives.md) for parameter learning.

### 5. Whitened Residual Globalization and Directed Prefix Chains

Over [D7](D07-mixed-gfe-stationarity.md)'s dimensionless whitened Gaussian message chart $s$, let $T(s; \theta)$ recompute all local charts $c_f$, rebuild attached exact islands, and return replacement sites:

$$
R(s; \theta) = T(s; \theta) - s = 0, \qquad \Phi(s) = \tfrac{1}{2}\|R(s; \theta)\|_2^2.
$$

Truncated-CG trust-region steps (using matrix-free JVPs/VJPs and Cauchy fallback) accept trial steps only when candidate beliefs are proper and actual-to-predicted reduction in $\Phi$ passes threshold; rejected proposals never enter acceleration history. Convergence is certified at $s$ — returning $s$ itself rather than the uncertified successor $T(s)$ — when both conditions hold for $\tau = \max(\text{requested\_tol},\; 64\epsilon)$:

$$
\max_i \frac{|R_i|}{1 + |s_i|} \le \tau, \qquad
|F(T(s)) - F(s)| \le \tau\left(1 + |F(s)|\right).
$$

**Directed prefix-chain solution.** When removing each transition $f_t$ disconnects upstream states and observations from downstream goals, forward filtering fixes every input cavity $(m_t, P_t)$ and outgoing predictive $\mathcal{N}(g_\theta(m_t), A_t P_t A_t^\top + V_t)$ ($A_t = D g_\theta(m_t)$) sequentially in one pass; a backward Gaussian likelihood sweep with frozen $\{A_t\}$ produces all remaining messages. Re-evaluating `D13` at the resulting cavities reproduces $\{A_t\}$ identically, and the surrogate Bethe energy equals the exact innovation negative log-likelihood of the linearized Gaussian chain.

## Scope & Executable Anchors

- **Physical function domain:** Message normalization cannot rescue an integrator (such as fixed-step RK4 on broad CSTR priors) whose physical callback returns `NaN`/`Inf` or overflows second moments; non-finite function/Jacobian evaluations surface explicit failure diagnostics.
- **Executable verification:**
  - `tests/test_nonlinear_rules.py` — affine parity in float32/float64, positive sigma residual covariance, negative replacement sites, Schur cancellation stability, `UNREPRESENTABLE_SIGMA_POINTS`, and dense-grid quadrature check on a cubic posterior (Hellinger bounds `0.16` Taylor, `0.10` sigma-point).
  - `tests/test_gaussian_readiness.py` & `tests/test_adaptive_startup.py` — structural zeros, rotated nullspaces, mixed coordinate scales, weak-gap and subnormal refusal, callback suppression under outer batching, admission latches, and startup budget exhaustion.
  - `tests/test_nonlinear_engine.py` — mutually coupled cubic sensors ($x \sim \mathcal{N}(0,1)$, two sensors $g(x) = x + 0.3x^3$ with variance $0.2$ and observations $\pm 0.3$, matching independent 4-site roots at latent variance `0.156421040551` Taylor and `0.139520070577` sigma-point), rejected-trial safety ($\pm 1.5$, variance $0.05$), and certified-point vs. expansive-successor handoff.
  - `tests/test_cstr_planning.py` & `tools/benchmark_cstr_chain.py` — fresh vs. seeded affine planning parity against dense Gaussian conditioning, and independent RK4 forward/backward innovation log-loss verification on the directed reactor chain.
