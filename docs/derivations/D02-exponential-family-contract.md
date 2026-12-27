[← Back to Derivations Index](README.md)

# D02 — Exponential-Family Message Contract

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | Minimal exponential-family arena (`ef_eta`), conjugate priors (`gamma`, `beta`), conditioned likelihoods (`poisson_obs`, `bernoulli_obs`), and shared log-partition algebra across discrete and Gaussian families. |
| **Approximation / Exactness** | Exact conjugate belief propagation and exact closed-form log-partition moments ($\nabla A(\eta) = \mathbb{E}[T(x)]$). |
| **Bound Direction** | Exact ($F_{\mathrm{Bethe}} = -\log Z$ on acyclic conjugate graphs; $+\infty$ on improper beliefs). |
| **Code & Test Anchors** | `src/cffg/kernels/ef.py`, `src/cffg/kernels/efrules.py`, `tests/test_ef.py`, `tests/test_ef_engine.py` |

## Plain-English Intuition

Every message-passing arena in CFFG relies on one algebraic structure. Discrete messages store log-probability vectors, so multiplying densities means adding vectors. Multivariate Gaussian messages store $(\eta, \Lambda)$ information pairs, so multiplying densities means adding pairs. Both are instances of minimal exponential families $p(x \mid \eta) = h(x)\exp(\eta^\top T(x) - A(\eta))$, where density multiplication reduces universally to natural-parameter addition $\eta_1 + \eta_2$.

Once a distribution's sufficient statistics $T(x)$, base measure $h(x)$, log-partition $A(\eta)$, and proper domain $\mathrm{dom}(A)$ are tabulated, every operation required by belief propagation, Variational Message Passing (VMP), and the Bethe free-energy ledger becomes pure algebra on $A(\eta)$:
- Expected sufficient statistics needed by VMP rules are the gradient $\nabla A(\eta) = \mathbb{E}[T(x)]$.
- Entropy and KL divergence are closed-form linear combinations of $A(\eta)$ and $\nabla A(\eta)$.
- Conditioned observations (`poisson_obs`, `bernoulli_obs`) never inject singular $\delta$-clamps; instead, an observed datum contributes a constant conjugate natural-parameter increment to the latent edge and a closed-form log-likelihood constant to the free-energy ledger.

Adding a conjugate distribution to the engine therefore requires a table entry in `src/cffg/kernels/ef.py` rather than bespoke solver loops.

## Formal Derivation & Update Rules

### D02.1 Canonical Exponential-Family Algebra

Let a minimal exponential family have density or probability mass function

$$p(x \mid \eta) = h(x)\exp\!\big(\eta^\top T(x) - A(\eta)\big), \qquad \eta \in \mathrm{dom}(A)$$

where $A(\eta) = \log \int h(x)\exp(\eta^\top T(x))\,dx$ is strictly convex and smooth on the interior of $\mathrm{dom}(A)$. All message and ledger primitives follow from $(T, h, A)$:

| Operation | Formula | Invariant |
| :--- | :--- | :--- |
| **Vacuous Message** | $\eta_{\mathrm{vac}} = 0$ | Multiplicative identity ($p \propto 1$) |
| **Message Product** | $\eta = \eta_1 + \eta_2$ | Aggregate edge belief from facing cavities |
| **Propriety Predicate** | $\eta \in \mathrm{int}\,\mathrm{dom}(A)$ | Improper aggregate beliefs score $+\infty$ energy (never `NaN`) |
| **Expected Statistics** | $\mathbb{E}_\eta[T(x)] = \nabla A(\eta)$ | Exact moment readout for VMP and ledger cross-terms |
| **Entropy** | $H(\eta) = A(\eta) - \eta^\top \nabla A(\eta) - \mathbb{E}_\eta[\log h(x)]$ | Interior Forney edge $+H$ correction |
| **KL Divergence** | $\mathrm{KL}(\eta_1 \parallel \eta_2) = (\eta_1 - \eta_2)^\top \nabla A(\eta_1) - A(\eta_1) + A(\eta_2)$ | Prior-to-posterior node free energy |

### D02.2 Family Table and Conditioned Observation Rules

| Family | Domain of $x$ | Sufficient Statistics $T(x)$ | Natural Parameter $\eta$ | Log-Partition $A(\eta)$ | Propriety $\mathrm{dom}(A)$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gamma** $(\alpha, \beta)$ | $(0, \infty)$ | $(\log x,\; x)$ | $(\alpha - 1,\; -\beta)$ | $\ln\Gamma(\alpha) - \alpha\ln\beta$ | $\eta_1 > -1,\; \eta_2 < 0$ |
| **Beta** $(a, b)$ | $(0, 1)$ | $(\log x,\; \log(1-x))$ | $(a - 1,\; b - 1)$ | $\ln B(a, b)$ | $\eta_1 > -1,\; \eta_2 > -1$ |
| **Dirichlet** $(\alpha)$ | $\Delta^{K-1}$ | $(\log x_1, \dots, \log x_K)$ | $\alpha - \mathbf{1}$ | $\sum_k \ln\Gamma(\alpha_k) - \ln\Gamma(\sum_k \alpha_k)$ | $\eta_k > -1\;\forall k$ |
| **Categorical** $(\pi)$ | $\{0, \dots, K-1\}$ | $(e_0, \dots, e_{K-1})$ (gauge-fixed) | $\log \pi + c\mathbf{1}$ | $\mathrm{logsumexp}(\eta)$ | $\mathrm{logsumexp}(\eta) < \infty$ |
| **Gaussian** $(\mu, \Sigma)$ | $\mathbb{R}^d$ | $(x,\; -\frac{1}{2}x x^\top)$ | $(\Sigma^{-1}\mu,\; \Sigma^{-1})$ | $\frac{1}{2}\eta_1^\top \Lambda^{-1}\eta_1 - \frac{1}{2}\ln|\Lambda| + \frac{d}{2}\ln(2\pi)$ | $\Lambda \succ 0$ |

*Note on base measure:* For Gamma, Beta, Dirichlet, and Gaussian in the canonical parametrizations above, $h(x) = 1$, so $\mathbb{E}_\eta[\log h(x)] = 0$.

**Conditioned Observation Factors (`OBS_FAMILIES`).** Unobserved predictive marginals for Poisson (Gamma-mixed $\to$ Negative Binomial) and Bernoulli (Beta-mixed $\to$ Beta-Bernoulli) leave the exponential family, so their output edges exist strictly as conditioned `DATA` ports:

1. **Poisson observation** $y \sim \mathrm{Poisson}(\lambda)$ with $\lambda$ on an `ef:gamma` edge:
   - Factor-to-$\lambda$ natural increment: $\Delta\eta = (y,\; -1)$ (updating $(\alpha, \beta) \mapsto (\alpha + y, \beta + 1)$).
   - Node energy under $q(\lambda) = \mathrm{Gamma}(\alpha, \beta)$: $F_{\mathrm{obs}} = -H[q(\lambda)] - \mathbb{E}_q[y\log\lambda - \lambda - \ln(y!)] = -H[q(\lambda)] - y\big(\psi(\alpha) - \ln\beta\big) + \frac{\alpha}{\beta} + \ln\Gamma(y + 1)$.
2. **Bernoulli observation** $y \in \{0, 1\}$ with $\theta$ on an `ef:beta` edge:
   - Factor-to-$\theta$ natural increment: $\Delta\eta = (y,\; 1 - y)$ (updating $(a, b) \mapsto (a + y, b + 1 - y)$).
   - Node energy under $q(\theta) = \mathrm{Beta}(a, b)$: $F_{\mathrm{obs}} = -H[q(\theta)] - y\big(\psi(a) - \psi(a + b)\big) - (1 - y)\big(\psi(b) - \psi(a + b)\big)$.

When each interior edge adds its $+H[q]$ overcounting correction, a prior leaf $\eta_0$ paired with $N$ independent observations collapses by telescoping to the exact marginal negative log-evidence:

$$F_{\mathrm{Bethe}} = A(\eta_0) - A\!\left(\eta_0 + \sum_{n=1}^N \Delta\eta_n\right) - \sum_{n=1}^N \ln h_{\mathrm{obs}}(y_n) = -\ln p(y_{1:N})$$

## Scope & Executable Anchors

- **Arena & Compilation (`src/cffg/kernels/ef.py`, `src/cffg/kernels/efrules.py`):**
  - Two-parameter scalar families (`gamma`, `beta`) execute in the `ef_eta` arena (`[n_efslots, 2]`, tagged per `EfGroupPlan`), while Categorical, Dirichlet, and Gaussian retain their dedicated shape-specialized arenas backed by the shared `kernels/ef.py` log-partition algebra.
  - Prior propriety ($\alpha, \beta > 0$ or $a, b > 0$) is enforced at compile time. Missing runtime data on a `DATA` port omits the observation factor cleanly (sending $\Delta\eta = 0$ and zero observation energy).
  - Equality nodes sum incoming natural parameters from all other legs, so conjugate trees converge in one sweep per graph diameter.
  - Mixed continuous VMP (a scalar Gaussian whose precision lives on an `ef:gamma` edge via `gaussian_prec`) is derived in [D04](D04-gaussian-conjugate-learning.md).
- **Executable Tests:**
  - `tests/test_ef.py` verifies $\nabla A(\eta)$, entropy, and KL divergence against numerical quadrature, conjugate Beta-Bernoulli and Gamma-Poisson natural addition, and observation energy formulas.
  - `tests/test_ef_engine.py` pins compiled Bethe free energy against exact Negative-Binomial and Beta-Bernoulli marginal log-evidence to $10^{-12}$, missing-data omission, and $+\infty$ loudness on improper beliefs.
