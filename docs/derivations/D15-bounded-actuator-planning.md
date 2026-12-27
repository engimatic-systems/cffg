[← Back to Derivations Index](README.md)

# D15 — Planning with Hard Actuator Bounds

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** (`v1` supports marginal action blocks of size $1$ or $2$; arbitrary nuisance state dimension) |
| **Target Factor / Surface** | `cffg.agents.bounded_actions`, reactor box comparison & H15 Cholesky oracle (`tools/cstr_box_oracle.py`) |
| **Objective / Bound Contract** | Exact sum-product truncated-Gaussian conditioning ($F_B = F_G - \log\alpha$) on a closed linear-Gaussian planning block |
| **Code & Test Anchors** | `tests/test_bounded_action_derivation.py`, `tests/test_bounded_action_numerics.py`, `tests/test_bounded_chain.py`, `tools/cstr_box_oracle.py`, `tools/cstr_bounded_comparison.py`, `examples/bounded_coolant.py` |

## Plain-English Intuition

An unconstrained Gaussian trajectory planner can propose a feasible action at $t = 0$ that quietly relies on an impossible, out-of-range corrective action at $t = 1$. Clipping today's command at the actuator limit does nothing to eliminate plans built on impossible futures. Imposing hard box constraints $l \le u \le h$ across the entire planning horizon prunes infeasible trajectories *before* selecting today's command: whenever actions at different steps are correlated, truncating future saturation shifts the distribution — and mean — of the very first command even when its unconstrained mean was already well inside $[l_0, h_0]$.

`D15` derives an exact **sum-product truncated-Gaussian decision rule** over a closed, frozen linear-Gaussian planning block. Conditioning the joint Gaussian $p_G(x, u)$ on the unit feasibility indicator $f_B(u) = \mathbf{1}\{l \le u \le h\}$ scales the partition function by the feasible probability mass $\alpha = \int_B p_G(u)\,du$, raises the exact Bethe free energy by $-\log\alpha$, and yields a feasible conditional mean $a = \mathbb{E}_{q_B}[u] \in B$ (by box convexity) minimizing conditional mean-squared action error. Because conditioning on $u \in B$ leaves the conditional state law $p_G(x \mid u)$ intact, exact truncated moments and entropies lift analytically back to every latent state in the graph.

## Formal Derivation & Update Rules

### 1. Hard-Box Factor, Partition Function, and Truncated Entropy

Let $u \in \mathbb{R}^d$ collect all bounded action coordinates and $x$ collect all remaining latent states and unconstrained actions in a closed linear-Gaussian block (with fixed observations, goals, and frozen [D13](D13-adaptive-nonlinear-gaussian.md) Taylor charts). Exact Gaussian elimination reduces the unnormalized block to $g(x, u) = Z_G\,p_G(x, u)$ with proper marginal $p_G(u) = \mathcal{N}(u; m, S)$, $S \succ 0$, and baseline free energy $F_G = -\log Z_G$.

Attach the unit feasibility indicator $f_B(u) = \mathbf{1}\{l \le u \le h\}$ ($-\infty < l_i < h_i < \infty$, unnormalized by box volume so it models conditioning on feasibility rather than a uniform box prior). With feasible probability mass $\alpha = \int_B p_G(u)\,du > 0$:

$$
q_B(x, u) = \frac{p_G(x, u)\,f_B(u)}{\alpha}, \qquad
Z_B = Z_G\,\alpha, \qquad
F_B = -\log Z_B = F_G - \log\alpha.
$$

**Cluster-tree Bethe verification.** Joining the Gaussian block and box node across a single joint separator $u$: the Gaussian block contributes $-\mathbb{E}_{q_B}[\log g] - H(q_B(x, u))$, the indicator node contributes $-H(q_B(u))$ (zero log-potential on $B$), and the interior separator $u$ adds $+H(q_B(u))$, cancelling the indicator entropy and recovering $F_B = F_G - \log\alpha$ without double-counting.

Letting $a = \mathbb{E}_{q_B}[u]$ and $V = \operatorname{Cov}_{q_B}(u)$, direct integration of $-q_B(u)\log q_B(u)$ gives the exact truncated differential entropy:

$$
H_B(u) = \tfrac{1}{2}\left[d\log(2\pi) + \log\det S + \operatorname{tr}(S^{-1} V) + (a - m)^\top S^{-1}(a - m)\right] + \log\alpha.
$$

Substituting the Gaussian entropy $\tfrac{1}{2}\log\det(2\pi e V)$ of a moment-matched Gaussian is invalid: any untruncated Gaussian assigns positive mass outside $B$ where $-\log f_B = +\infty$.

### 2. Truncated Moments and Exact State Lifting

Tilting $q_B(u)$ by $e^{t^\top u}$ and completing the square yields the cumulant generator ([Tallis, 1961](https://doi.org/10.1111/j.2517-6161.1961.tb00408.x); [Manjunath & Wilhelm, 2021](https://doi.org/10.35566/jbds/v1n1/p2)):

$$
K_B(t) = t^\top m + \tfrac{1}{2}t^\top S t + \log\alpha(m + S t, S) - \log\alpha(m, S),
\qquad a = m + S\nabla_m\log\alpha, \qquad V = S + S(\nabla_m^2\log\alpha)S.
$$

- **1-D action block ($s = \sqrt{S}$, $A = (l - m)/s$, $D = (h - m)/s$):** With standard normal density $\phi$ and CDF $\Phi$,
  $$
  \alpha = \Phi(D) - \Phi(A), \qquad r = \frac{\phi(A) - \phi(D)}{\alpha}, \qquad
  a = m + s r, \qquad
  V = s^2\left(1 + \frac{A\phi(A) - D\phi(D)}{\alpha} - r^2\right).
  $$
- **2-D correlated pair:** Condition $u_2 \mid u_1 \sim \mathcal{N}\!\left(m_2 + \frac{S_{21}}{S_{11}}(u_1 - m_1),\; S_{22} - \frac{S_{21}^2}{S_{11}}\right)$, evaluate the analytic 1-D interval mass and conditional moments on $[l_2, h_2]$ at each quadrature point $u_1 \in [l_1, h_1]$, and integrate against $p_G(u_1)$ for $\alpha, a, V$. When $S$ decomposes into independent $1\times 1$ and $2\times 2$ blocks, log-masses and entropies sum while means and block-diagonal covariances concatenate.

**Exact state lifting.** Because $p_G(x \mid u) = \mathcal{N}\!\left(m_x + L(u - m),\; C\right)$ with $L = \Sigma_{xu} S^{-1}$ and $C = \Sigma_{xx} - L\Sigma_{ux}$ is unaffected by truncating $u$, full state–action moments and joint entropy follow without approximation:

$$
\mathbb{E}_B[x] = m_x + L(a - m), \quad
\operatorname{Cov}_B(x) = C + L V L^\top, \quad
\operatorname{Cov}_B(x, u) = L V, \quad
H_B(x, u) = H_B(u) + \tfrac{1}{2}\log\det(2\pi e C).
$$

### 3. Two-Decision Analytical Oracle

Consider scalar actions $u_0, u_1 \in [-1, 1]$ with state transition $x_1 = u_0$ and quadratic cost

$$
J(u_0, u_1) = \tfrac{1}{2}\left[u_0^2 + (u_1 - 2)^2 + (u_1 - x_1 - 2)^2\right].
$$

The unconstrained density $\propto e^{-J}$ has mean $m = (0, 2)$ and precision $\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$. Comparing the three decision rules on the identical cost shows how future saturation reshapes $u_0$:

| Decision Rule | Planned Trajectory $(u_0, u_1)$ | First Command $u_0$ | Notes |
|---|---|---|---|
| **Clipped unconstrained mean** | $(0,\; 1)$ | $0$ | Quadratic cost $J = 1$; ignores $u_1 \le 1$ when choosing $u_0$ |
| **Box-constrained MAP mode** | $(-0.5,\; 1)$ | $-0.5$ | Quadratic cost $J = 3/4$ ($\partial_{u_0} J\big|_{u_1=1} = 2u_0 + 1 = 0$) |
| **Truncated sum-product mean (`D15`)** | $(-0.31785829,\; 0.65080977)$ | $-0.31785829$ | $\alpha = 0.072008064$, $-\log\alpha = 2.63097717\text{ nats}$ |

Even though $m_0 = 0$ lies strictly in the interior of $[-1, 1]$, truncating $u_1 \le 1$ pulls $u_0$ to $-0.31785829$ (and the MAP mode to $-0.5$).

### 4. High-Dimensional Cholesky Separation and Reactor H15 Audit

Across 50 archived 15-step CSTR planning windows (`tools/cstr_box_oracle.py`), independent reconstruction of the full 20-slice Gaussian precision confirms that adjacent coolant commands exhibit marginal correlations in $[0.01934, 0.52279]$, forming a single connected 15-dimensional block (which `v1` properly rejects rather than silently factoring).

To measure the exact 15-step truncation shift offline, apply sequential Cholesky separation ([Genz, 1992](https://doi.org/10.1080/10618600.1992.10477010)): factor $S = L L^\top$, set $u = m + L z$, compute conditional interval bounds $A_i(z_{<i}), D_i(z_{<i}) = \big(\text{bound}_i - m_i - \sum_{j<i} L_{ij} z_j\big) / L_{ii}$ and conditional probabilities $p_i = \Phi(D_i) - \Phi(A_i)$, map unit-cube coordinates $v_i \in (0, 1)$ via $z_i = \Phi^{-1}(\Phi(A_i) + v_i p_i)$, and weight draws by $w = \prod_{i=1}^{15} p_i$ so $\alpha = \mathbb{E}[w]$ and $a_0 = \mathbb{E}[u_0 w] / \mathbb{E}[w]$. On Seed 1, Decision 0 (12 scrambled Sobol replicates of $131{,}072$ points after $16{,}384$-point refinement, archived in `h15-oracle.json`), joint box feasibility is $\alpha \approx 5.8 \times 10^{-7}$ ($-\log\alpha \approx 14.36\text{ nats}$), shifting the first coolant command from unbounded `296.45972 K` to `296.14214 K` (forward ordering, replicate SE `0.000012 K`) and `296.14453 K` (reverse ordering, SE `0.00147 K`).

## Scope & Executable Anchors

| Input / Structural Case | Required `v1` Behavior |
|---|---|
| **Marginal block structure** | Admits arbitrary nuisance state dimension iff *marginal* action covariance $S$ decomposes into exact structural $1\times 1$ and $2\times 2$ blocks (diagonal process noise or sparse joint precision does not imply marginal independence; thresholding small correlations is forbidden; blocks of size $\ge 3$ reject cleanly). |
| **Reversed or zero-width $[l_i, h_i]$** | Zero Lebesgue mass ($\alpha = 0$, infeasible); returns no action (point equality requires an explicit clamped observation). |
| **Flat unit cavity on $[l, h]$** | Uniform belief with mean $(l + h)/2$, variance $(h - l)^2 / 12$, entropy $\log(h - l)$, and unit-gauge integral $h - l$ (no baseline $F_G$). |
| **Deep tails / narrow intervals** | Evaluates log-mass differences and centered moments relative to interval peak; rejects collapsed distinct endpoints or unresolved quadrature in target dtype without ridges or post-hoc clipping. |
| **Closed-region boundary** | Because open-separator quotients $p_G(x) P_G(B \mid x) / m_{\mathrm{in}}(x)$ are non-Gaussian, `v1` operates on closed Gaussian regions rather than injecting projected sites into outer loopy/adaptive relinearization loops. |

- **Executable verification:**
  - `tests/test_bounded_action_derivation.py` — two-step LQ oracle (comparing tensor quadrature, conditional integration, and box-constrained QP), cluster-tree Bethe energy/entropy identities, joint partition-derivative state lifting, 15-action structural admission (7 pairs + 1 singleton), and rejection of connected size-$\ge 3$ blocks.
  - `tests/test_bounded_action_numerics.py` — mirrored deep tails, narrow intervals, $\alpha \approx 1$, vacuous/improper inputs, float32/float64 resolution limits, and additive log-domain horizon scaling.
  - `tests/test_bounded_chain.py`, `tools/cstr_bounded_comparison.py`, `examples/bounded_coolant.py` — independent P4/H2 reactor precision assembly, live `DATA` rebinding, matched RK4 closed-loop comparison, and runnable two-command coolant example.
