[← Back to Derivations Index](README.md)

# D06d — Static Nonlinear Parameter Inference via SMC with MCMC Rejuvenation

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | Sequential Monte Carlo (SMC) with unconditional Metropolis rejuvenation over bounded continuous physical parameters $\theta \in \prod_j (l_j, u_j)$ under nonlinear Gaussian observations. |
| **Approximation / Exactness** | $N$-particle empirical approximation to continuous posterior $\pi_t(\theta) = \gamma_t(\theta)/Z_t$; exact detailed balance on the logit-transformed target $\gamma_t(\theta(z))\prod_j |d\theta_j/dz_j|$ by re-evaluating the retained observation history. |
| **Bound Direction** | Incremental evidence product $\hat{Z}_t = \prod_{s=1}^t c_s$ is **unbiased** ($\mathbb{E}[\hat{Z}_t] = Z_t$); log-evidence is a **conservative lower bound in expectation** ($\mathbb{E}[\log \hat{Z}_t] \le \log Z_t$ by Jensen's inequality). |
| **Code & Test Anchors** | `tests/test_static_particle_derivation.py` |

## Plain-English Intuition

When sensors depend nonlinearly on unknown physical parameters, `FiniteHypotheses` computes exact Bayesian posteriors over a discrete candidate bank. When the unknown parameter vector $\theta$ lives on a continuous box $\prod_j (l_j, u_j)$, Sequential Monte Carlo approximates that continuum with $N$ weighted particles drawn from the prior: each incoming reading reweights particles by their predictive likelihood, adaptive stratified resampling duplicates high-weight particles when Effective Sample Size (ESS) drops, and a random-walk Metropolis move diversifies the population.

Preserving an **unbiased marginal evidence estimator** $\mathbb{E}[\hat{Z}_t] = Z_t$ across steps imposes two strict rules that naive particle-jitter heuristics violate:
1. **Full-history Metropolis target:** Any proposed move $\theta \to \theta'$ at event $t$ must re-evaluate the likelihood of *all* readings $1, \dots, t$ acquired so far (or an exact finite-dimensional sufficient statistic), never a truncated window or cached prior score, and stratified resampling must never reserve a deterministic "elite" slot that skews expected offspring counts away from $N W_i$.
2. **Unconditional rejuvenation across ESS branches:** Even an exact $\pi_t$-reversible Metropolis kernel biases $\mathbb{E}[\hat{Z}_t]$ if it is executed *only* when ESS falls below the resampling threshold, because conditioning the Markov move on a sample-dependent ESS event breaks the martingale tower identity. Running the identical pre-configured Metropolis kernel after *both* the resampled and non-resampled branches keeps $\hat{Z}_t$ strictly unbiased at every finite $N$.

## Formal Derivation & Update Rules

### D06d.1 Target Posterior and Logit Coordinate Chart

Let each physical coordinate $\theta_j \in (l_j, u_j)$ ($u_j > l_j$) carry an independent proper $\mathrm{Beta}(a_j, b_j)$ prior on its unit fraction $\frac{\theta_j - l_j}{u_j - l_j}$, and let a deterministic, versioned forward model $f(\theta, x_t)$ map parameters and conditioned inputs $x_t$ to Gaussian observations with known covariance $R_t \succ 0$:

$$L_t(\theta) = \mathcal{N}\big(y_t \mid f(\theta, x_t), R_t\big), \qquad \gamma_t(\theta) = p_0(\theta)\prod_{s=1}^t L_s(\theta), \qquad Z_t = \int \gamma_t(\theta)\,d\theta, \qquad \pi_t(\theta) = \frac{\gamma_t(\theta)}{Z_t}$$

Full Gaussian normalizers $(2\pi)^{-d/2}|R_t|^{-1/2}$ are retained in $L_t(\theta)$ so $Z_t$ scores true marginal data evidence (missing observations contribute likelihood $1$ and consume no event counter or PRNG key). Mapping unconstrained coordinates $z \in \mathbb{R}^D$ via $\theta_j(z_j) = l_j + (u_j - l_j)\sigma(z_j)$ cancels the Jacobian factor $(u_j - l_j)$ against the physical prior's $(u_j - l_j)^{-1}$ density scale, yielding the exact unconstrained log-prior-plus-Jacobian on the open box (with no external clipping):

$$\log \tilde{p}_0(z) = \log\!\left(p_0(\theta(z))\prod_{j=1}^D \left|\frac{d\theta_j}{dz_j}\right|\right) = \sum_{j=1}^D \Big[a_j \log\sigma(z_j) + b_j \log\sigma(-z_j) - \log B(a_j, b_j)\Big]$$

### D06d.2 One-Observation SMC + Unconditional Metropolis Step

Initialize $z_i \stackrel{\mathrm{iid}}{\sim} \tilde{p}_0$ ($i = 1, \dots, N$) with uniform weights $W_i = 1/N$ and $\log \hat{Z}_0 = 0$. At observation $t$:

1. **Incremental evidence and reweighting:** Evaluate $L_t(\theta(z_i))$ and compute via log-sum-exp:
   $$c_t = \sum_{i=1}^N W_i\, L_t\big(\theta(z_i)\big), \qquad \log \hat{Z}_t = \log \hat{Z}_{t-1} + \log c_t, \qquad W_i' = \frac{W_i\, L_t(\theta(z_i))}{c_t}$$
2. **Adaptive stratified resampling:** Compute $\mathrm{ESS} = 1 / \sum_{i=1}^N (W_i')^2$. If $\mathrm{ESS} < \tau N$ (for declared threshold $\tau \in (0, 1)$), draw independent uniforms $u_j \sim \mathrm{Uniform}\big[\frac{j}{N}, \frac{j+1}{N}\big)$ for $j = 0, \dots, N-1$, select ancestors by cumulative-weight inversion (giving conditional expected offspring count $N W_i'$ with no reserved elite slot), and set $\tilde{W}_i = 1/N$; otherwise keep current particles with $\tilde{W}_i = W_i'$.
3. **Unconditional Metropolis rejuvenation:** In **both** branches, apply the same pre-configured symmetric Gaussian random-walk kernel ($K_{\mathrm{mcmc}}$ proposals $z' \sim \mathcal{N}(z, \Sigma_{\mathrm{rw}})$ per particle, scale fixed prior to observing the population), keeping incoming weight $\tilde{W}_i$ on both accept and reject and accepting with probability:
   $$\alpha(z \to z') = \min\!\left(1,\; \frac{\gamma_t(\theta(z'))\prod_j |d\theta_j'/dz_j'|}{\gamma_t(\theta(z))\prod_j |d\theta_j/dz_j|}\right) = \min\!\left(1,\; \frac{\tilde{p}_0(z')\prod_{s=1}^t L_s(\theta(z'))}{\tilde{p}_0(z)\prod_{s=1}^t L_s(\theta(z))}\right)$$
   Without a finite-dimensional sufficient statistic, each rejuvenation step requires $O(N t)$ forward-model evaluations.

### D06d.3 Unbiased Evidence Theorem and ESS-Gated Counterexample

**Theorem (Unbiased Marginal Evidence).** Let $M_t$ denote the Markov transition operator of Step 3 ($\pi_t M_t = \pi_t$ by detailed balance) and $\eta_t^N = \sum_{i=1}^N \tilde{W}_i \delta_{z_i}$ the post-move weighted empirical measure. Conditional on step $t - 1$, in *both* resampling branches, any integrable test function $g$ satisfies:

$$\mathbb{E}\big[\hat{Z}_t\, \eta_t^N(g) \;\big|\; \mathcal{F}_{t-1}\big] = \hat{Z}_{t-1}\, \eta_{t-1}^N\big[L_t\, (M_t g)\big]$$

By induction from independent prior draws at $t = 0$ together with $\pi_t M_t = \pi_t$ (so $M_t \mathbf{1} = \mathbf{1}$), $\mathbb{E}[\hat{Z}_t\, \eta_t^N(g)] = \int \gamma_t(\theta)\, g(\theta)\, d\theta$. Taking $g \equiv 1$ proves $\mathbb{E}[\hat{Z}_t] = Z_t$ in exact arithmetic, and Jensen's inequality gives $\mathbb{E}[\log \hat{Z}_t] \le \log Z_t$. $\square$

**Counterexample to ESS-Gated Rejuvenation.** Take $N = 2$ particles on binary $\theta \in \{0, 1\}$ with prior $P(1) = 1/4$, step-1 likelihood potentials $(L_1(0), L_1(1)) = (1, 2)$, and step-2 potentials $(L_2(0), L_2(1)) = (0, 1)$, so $Z_2 = \frac{3}{4}(1)(0) + \frac{1}{4}(2)(1) = \frac{1}{2}$. A symmetric flip kernel at $t = 1$ is $\pi_1$-reversible (accepting $0 \to 1$ with probability $2/3$ and $1 \to 0$ with probability $1$). Applying that flip unconditionally yields $\mathbb{E}[\hat{Z}_2] = 1/2$; gating the flip on $\mathrm{ESS} < 1.9$ (which fires solely on mixed initial draws $\{0, 1\}$ and skips homogeneous draws $\{0, 0\}$ and $\{1, 1\}$) biases the expected evidence down to $\mathbb{E}[\hat{Z}_2] = 1/4$.

## Scope & Executable Anchors

- **Failure, Zero-Support, and Checkpoint Invariants:**
  - Exact $-\infty$ log-likelihoods denote excluded support; if all $N$ particle likelihoods vanish at step $t$, $\hat{Z}_t = 0$ (retained in ensemble evidence averages as lack of sample support). Any `NaN`, $+\infty$, malformed $R_t$, or unrepresentable finite log-density fails atomically while preserving the last committed state and exposing the failure step/reason.
  - Checkpoints bind prior parameters, interval bounds, versioned forward-model ID, observation covariance/dtype, $N$, kernel config, full input/observation history, $z$-particles, normalized log-weights, $\log \hat{Z}_t$, event counter, and an explicit PRNG key (split into four dedicated subkeys per step: prior draws, stratified uniforms, RW proposals, and MH acceptance uniforms for bitwise backend replay).
- **Executable Tests (`tests/test_static_particle_derivation.py`):** Verifies nonlinear Gaussian evidence against numerical quadrature and `FiniteHypotheses`, checks the bimodal $4\theta(1 - \theta)$ exact polynomial oracle at $N \in \{128, 1280\}$ (logit density, posterior moments, and unbiased $\hat{Z}_t$), and validates rank calibration across 128 prior-predictive datasets.
