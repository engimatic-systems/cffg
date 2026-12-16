[← Back to Derivations Index](README.md)

# D06b — Functional Planning Message $\mu_3(A)$ and Importance Sampling

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | P-substituted observation composite $p(x \mid z, A) = \mathrm{Cat}(x \mid A z)$ with uncertain Dirichlet observation matrix $A$ (`cffg.mu3_is.v1`, `parameter_message=mu3_is_v1`), `RollingAgent`. |
| **Approximation / Exactness** | Exact LAIF Part II functional message $\log \mu_3(A; \bar{A}, \bar{z}, c)$ evaluated via self-normalized importance sampling from the proper Dirichlet base $q_0(A)$ using common random numbers across sweeps. |
| **Bound Direction** | Monte Carlo importance estimate of the exact P-substituted functional parameter ledger $-\log Z = \mathrm{KL}(q^* \parallel q_0) - \mathbb{E}_{q^*}[\Phi(A; \bar{A})]$ (satisfying the exact empirical identity $\widehat{\mathrm{KL}} - \sum_s \hat{w}_s \ell_s = -\log \hat{Z}$). |
| **Code & Test Anchors** | `test_mu3_log_density_matches_expanded_formula_and_is_not_dirichlet`, `test_mu3_importance_sampling_matches_binary_quadrature`, `test_mu3_replays_from_explicit_key_and_combines_slices`, `test_mu3_hostile_support_weight_collapse_float32_and_scale`, `test_rolling_agent_two_plans_match_binary_quadrature_and_parameter_ledger`, `test_trial_loop_matches_direct_engines_and_checkpoint_replays` |

## Plain-English Intuition

During perception ([D06a](D06a-vmp-dirichlet-edges.md)), an observed outcome sends soft categorical counts to the observation matrix $A$, keeping its posterior inside the conjugate Dirichlet family. During *future planning* under P-substitution, however, the planning message $\mu_3(A)$ back to $A$ scores how informative and goal-aligned each candidate matrix $A$ would be across future observations. Because that score contains $A_{xk}\log A_{xk}$ conditional-entropy terms alongside linear predictive terms, $\mu_3(A)$ is a non-conjugate **functional tilt** rather than a Dirichlet distribution.

CFFG evaluates this tilted parameter belief by self-normalized importance sampling against the proper Dirichlet posterior $q_0(A)$ learned from perception:
1. Draw $S$ matrix particles $A_s \sim q_0(A)$ from an explicit JAX PRNG key, evaluate every future slice's functional log-score $\varphi_t(A_s; \bar{A}, \bar{z}_t, c_t)$ on the **same** particle $A_s$, sum the log-scores across slices, and normalize weights in log space. Sharing particles across slices forms one coherent joint posterior rather than pretending each slice contributed an independent conjugate count.
2. Reuse that fixed particle set across all deterministic message-passing sweeps of an inference attempt (common random numbers) until the self-consistent mean $\bar{A} = \mathbb{E}_{q^*}[A]$ and structural messages reach stationarity. If effective sample size (ESS) falls below the configured fraction of $S$, the solver reports `budget_exhausted` loudly rather than hiding weight collapse behind bootstrap resampling.
3. Keep serialization closure-free: templates store the registered evaluator ID (`cffg.mu3_is.v1`) and graph references to $(A, z, c)$, while particles and weights exist purely as replayable runtime state.

## Formal Derivation & Update Rules

### D06b.1 Functional Message Definition and Non-Closure

Let $A \in [0, 1]^{M \times K}$ be column-stochastic, $\bar{z} \in \Delta^{K-1}$ the state belief, $c \in \Delta^{M-1}$ the facing categorical goal, $\bar{A} = \mathbb{E}_{q(A)}[A]$ the current marginal matrix mean, and $\bar{p} = \bar{A}\bar{z}$ the marginal posterior-predictive observation distribution. Following LAIF Part II (§5.2, Fig. 5, Appendix C.6), define:

$$h(A) := -\mathrm{diag}(A^\top \log A), \qquad r(\bar{A}, \bar{z}, c) := \log c - \log(\bar{A}\bar{z}), \qquad \xi(A; \bar{A}, \bar{z}, c) := A^\top r(\bar{A}, \bar{z}, c) - h(A)$$

$$\varphi(A; \bar{A}, \bar{z}, c) := \log \mu_3(A; \bar{A}, \bar{z}, c) = \bar{z}^\top \xi(A; \bar{A}, \bar{z}, c) = \sum_{x=0}^{M-1}\sum_{k=0}^{K-1} \bar{z}_k A_{xk}\log A_{xk} + \sum_{x=0}^{M-1} (A\bar{z})_x \big[\log c_x - \log \bar{p}_x\big]$$

*Overbar & boundary invariants:*
- The log-ratio denominator uses the marginal predictive $\bar{p} = \bar{A}\bar{z}$ (held fixed during one coordinate weight evaluation and brought to self-consistency by outer iteration), *not* the particle-specific predictive $A\bar{z}$.
- Exact zero conventions apply with zero probability floors: $0\log 0 = 0$, and whenever $(A\bar{z})_x = 0$, coordinate $x$ contributes $0$ even at a support boundary. If $(A\bar{z})_x > 0$ while $c_x = 0$, $\varphi = -\infty$ (assigning exact zero weight). If $(A\bar{z})_x > 0$ while $\bar{p}_x = 0$, $\varphi = +\infty$ (exposing an incoherent cavity and triggering `diverged`).
- **Dirichlet non-closure:** Because $\varphi$ combines linear $A_{xk}$ and entropic $A_{xk}\log A_{xk}$ terms, its Hessian with respect to $\log A$ varies across the simplex and cannot match an affine Dirichlet log-density $\sum_{x,k}\eta_{xk}\log A_{xk} + \mathrm{const}$ on any open set (except the vacuous case $\bar{z} = 0$).

### D06b.2 Multi-Slice Tilted Posterior and Parameter Ledger

Across planning slices $t = 1, \dots, T$ sharing $A$ under a strictly proper Dirichlet base $q_0(A) = \prod_{k=0}^{K-1} \mathrm{Dir}(A_{\cdot k} \mid \alpha_{\cdot k})$ ($\alpha_{xk} > 0$ finite):

$$\Phi(A; \bar{A}) := \sum_{t=1}^T \varphi(A; \bar{A}, \bar{z}_t, c_t), \qquad q^*(A) := \frac{q_0(A)\exp\Phi(A; \bar{A})}{Z}, \qquad Z := \mathbb{E}_{q_0}\big[\exp\Phi(A; \bar{A})\big], \qquad \bar{A} = \mathbb{E}_{q^*}[A]$$

Two weighted moments from $q^*(A)$ drive all state-side GFE updates and slice energies $U_{x,t} = -\mathbb{E}\varphi_t$:

$$\bar{A} = \mathbb{E}_{q^*}[A], \qquad \bar{h} = -\mathbb{E}_{q^*}\big[\mathrm{diag}(A^\top \log A)\big], \qquad \bar{\rho}_t = \bar{A}^\top\big(\log c_t - \log(\bar{A}\bar{z}_t)\big) - \bar{h}, \qquad \mathbb{E}\varphi_t = \bar{z}_t^\top \bar{\rho}_t$$

Because $q^*(A)$ is coordinate-optimal for the held cavity $\Phi(\cdot; \bar{A})$, its KL divergence from $q_0$ combines with the slice functional expectations $\mathbb{E}_{q^*}[\Phi(A; \bar{A})] = \sum_t \mathbb{E}\varphi_t$ into one exact parameter ledger contribution:

$$\mathrm{KL}(q^* \parallel q_0) = \mathbb{E}_{q^*}[\Phi(A; \bar{A})] - \log Z \implies F_{\mathrm{param}} = \mathrm{KL}(q^* \parallel q_0) - \mathbb{E}_{q^*}[\Phi(A; \bar{A})] = -\log Z$$

### D06b.3 Self-Normalized Importance Sampling, ESS, and PRNG Contract

**Estimator.** Draw $S$ independent particles $A_s \sim q_0(A)$ ($s = 1, \dots, S$). Because the proposal equals the base $q_0$, proposal densities cancel identically:

$$\ell_s = \Phi(A_s; \bar{A}), \qquad \log \hat{w}_s = \ell_s - \mathrm{logsumexp}(\ell_1, \dots, \ell_S), \qquad \hat{w}_s = \exp(\log \hat{w}_s), \qquad \log \hat{Z} = \mathrm{logsumexp}(\ell_1, \dots, \ell_S) - \log S$$

Weighted sums $\bar{A} = \sum_s \hat{w}_s A_s$ and $\bar{h} = -\sum_s \hat{w}_s \mathrm{diag}(A_s^\top \log A_s)$ supply the next fixed-point iterate, while $\widehat{\mathrm{KL}} = \sum_s \hat{w}_s \ell_s - \log \hat{Z}$ preserves the exact ledger identity $\widehat{\mathrm{KL}} - \sum_s \hat{w}_s \ell_s = -\log \hat{Z}$ on the empirical measure.

**ESS Collapse and Termination Status.** Define effective sample size:

$$\mathrm{ESS} := \frac{1}{\sum_{s=1}^S \hat{w}_s^2}, \qquad \text{ESS fraction} := \frac{\mathrm{ESS}}{S}$$

| Status | Condition |
| :--- | :--- |
| **`converged`** | Fixed-particle outer message/FE stationarity holds, all moments and FE terms are finite, and $\mathrm{ESS}/S$ meets the configured threshold. |
| **`budget_exhausted`** | Sweep budget ends before stationarity, or weights are finite but $\mathrm{ESS}/S$ falls below the threshold (no hidden SIR resampling). |
| **`diverged`** | Improper base $q_0$, non-finite inputs/deltas/FE, any $\ell_s$ is `NaN` or $+\infty$, or all $\ell_s = -\infty$. |

Multi-epoch policy scoring may discard a configured burn-in prefix and average $-\log \hat{Z}$ / complete GFE across independent **converged** refresh epochs; any `diverged` or `budget_exhausted` epoch propagates its non-converged status.

**Deterministic PRNG and `RollingAgent` Lifecycle.** Each refresh splits `next_key, sample_key = jax.random.split(key)`, then `jax.random.split(sample_key, K)` across the $K$ columns in canonical order to draw $S$ Dirichlet samples per column, returning `next_key`. Particles are reused across all sweeps of one attempt for bitwise replay. In `RollingAgent`, perception folds observed $A$-counts once into `Learnables` and invalidates planning: under the `trial` policy a fresh split draws new particles at the episode boundary, whereas under the `posterior` policy a context-only rollover reuses stored particles when `base_alpha` is unchanged. Runtime checkpoints serialize the prepared particle state directly for backend-independent continuation.

## Scope & Executable Anchors

- **Reference-Implementation Boundary:** Unlike the original LAIF Julia prototype (which represented $\mu_3$ as an unserializable closure with 20 linear-space particles, global RNG state, and silent $\mathrm{ESS} < S/10$ bootstrap resampling), CFFG uses registered evaluator metadata (`cffg.mu3_is.v1`), log-space normalization, explicit JAX keys, and loud ESS collapse reporting.
- **Executable Tests:**
  - `test_mu3_log_density_matches_expanded_formula_and_is_not_dirichlet` verifies $\varphi$ and Dirichlet non-closure.
  - `test_mu3_importance_sampling_matches_binary_quadrature` and `test_rolling_agent_two_plans_match_binary_quadrature_and_parameter_ledger` check IS expectations and $-\log \hat{Z}$ against exact 2D quadrature.
  - `test_mu3_replays_from_explicit_key_and_combines_slices`, `test_metadata_key_and_fixed_epoch_are_explicit`, and `test_trial_loop_matches_direct_engines_and_checkpoint_replays` pin multi-slice pooling, PRNG replay, and checkpointing.
  - `test_mu3_hostile_support_weight_collapse_float32_and_scale` and `test_float32_ten_slice_agent_keeps_one_shared_evaluator_finite` verify boundary zeros, ESS collapse, `float32`, and $10$–$100\times$ dimension scaling.
