[← Back to Derivations Index](README.md)

# D06c — Conjugate Learned-Goal Message $\mu_1(c)$

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | P-substituted observation composites facing a Dirichlet-uncertain categorical goal prior (`goal_uncertainty=dirichlet`, `GoalParameterPlan` in `src/cffg/compiler/goal_parameters.py`). |
| **Approximation / Exactness** | Exact coordinate-ascent VMP Dirichlet update pooling soft predicted observation counts $n_t = \bar{A}_t \bar{z}_t$ across all composites tied to the same serialized prior blob. |
| **Bound Direction** | Exact parameter VFE ledger contribution $\mathrm{KL}[\mathrm{Dir}(\alpha) \parallel \mathrm{Dir}(\alpha_0)] - n^\top \ell$ (cancelling digamma terms identically at the coordinate optimum $\alpha = \alpha_0 + n$). |
| **Code & Test Anchors** | `src/cffg/compiler/goal_parameters.py`, `tests/test_shared_goals.py`, `test_mu1_shared_goal_posterior_and_complete_fe_match_direct_algebra`, `test_sweeps_replace_mu1_and_explicit_rollover_adds_one_new_trial`, `test_float32_sparse_zero_mass_and_uncomfortable_observation_scale` |

## Plain-English Intuition

A fixed categorical goal vector $c$ specifies known preferences over future observations. When the preference distribution itself is uncertain and learned across episodes, $c$ carries a proper Dirichlet prior $q_0(c) = \mathrm{Dir}(\alpha_0)$. Under P-substitution, each future observation composite predicts a soft observation distribution $n_t = \bar{A}_t \bar{z}_t$, which acts as a single fractional categorical count sent to the goal ($\mu_{1,t}(c)$). Composites sharing the same serialized goal-prior blob pool their soft counts into one posterior $q(c) = \mathrm{Dir}(\alpha_0 + \sum_t n_t)$ and read back the expected log preference $\ell = \mathbb{E}_{q(c)}[\log c]$ (not $\log \mathbb{E}_{q(c)}[c]$).

Within a single planning call, message-passing sweeps sharpen that trial's prediction rather than accumulating new episodes: every sweep *replaces* the pooled count $n$ while holding $\alpha_0$ fixed. Promoting the converged posterior $\alpha$ to become the next episode's prior occurs strictly at an explicit trial boundary (`Engine.with_goal_priors` / `RollingAgent.reset_episode`), keeping predicted-goal rollover cleanly separated from [D06a](D06a-vmp-dirichlet-edges.md)'s observed-outcome learning.

## Formal Derivation & Update Rules

### D06c.1 Conjugate Goal Message, Cross-Group Pooling, and State Update

For future slice $t$, let the posterior-predictive observation distribution be $n_t := \bar{A}_t \bar{z}_t \in \Delta^{M-1}$ ($\sum_x n_{t,x} = 1$). By LAIF Part II (Fig. 5, Appendix C.3), the composite-to-goal message is:

$$\log \mu_{1,t}(c) = n_t^\top \log c + \mathrm{const}, \qquad \mu_{1,t}(c) \propto \mathrm{Dir}(c \mid n_t + \mathbf{1})$$

Here $+\mathbf{1}$ merely shifts natural parameters $n_t$ to standard concentration notation for the isolated message density. Multiplying $\prod_t \mu_{1,t}(c)$ against the proper prior $q_0(c) = \mathrm{Dir}(\alpha_0)$ ($\alpha_{0,x} > 0$ finite) adds natural parameters across all slices sharing that goal prior:

$$n := \sum_{t=1}^T n_t, \qquad q(c) = \mathrm{Dir}(\alpha), \qquad \alpha = \alpha_0 + n$$

(with no extra $+\mathbf{1}$ in $\alpha$). Each facing GFE state solver consumes the digamma expectation $\ell = \mathbb{E}_{q(c)}[\log c]$:

$$\ell := \psi(\alpha) - \psi\!\left(\sum_x \alpha_x\right), \qquad \rho_t = \bar{A}_t^\top\big[\ell - \log(\bar{A}_t \bar{z}_t)\big] - \bar{h}_t$$

*Serialization & pooling invariants (`src/cffg/compiler/goal_parameters.py`):*
- Each uncertain categorical goal connects its `statistic` role via a parameter edge to a Dirichlet prior, carries an explicit mean-field bead, and faces a P-substitution composite declaring `goal_uncertainty=dirichlet`.
- Tying is determined strictly by **shared prior blob name** (pooling across composites even when differing hidden-state cardinalities place them in separate execution shape groups; equal numeric arrays under distinct blob names remain independent).
- Within a sweep, every local composite solve reads the pre-sweep shared coordinate; `GoalParameterPlan` pools raw predictive counts after all local solves and before damping, and assigns one reduced coordinate per shared goal side in the [D07](D07-mixed-gfe-stationarity.md) trust-region chart (broadcasting to all carrier aliases in trial states).

### D06c.2 Complete Goal Ledger and Trial Rollover Boundary

Combining goal likelihood energy, prior cross-entropy, posterior negative entropy, and parameter-edge entropy correction yields one shared goal contribution (`shared_goal_energy`, charged once per tied goal across shape groups):

$$F_{\mathrm{goal}}(\alpha, n) = \mathrm{KL}\big[\mathrm{Dir}(\alpha) \parallel \mathrm{Dir}(\alpha_0)\big] - n^\top \ell = \log B(\alpha_0) - \log B(\alpha) + (\alpha - \alpha_0 - n)^\top \ell$$

- **On-coordinate cancellation:** At the coordinate update $\alpha = \alpha_0 + n$, the coefficient $(\alpha - \alpha_0 - n)$ vanishes identically, reducing $F_{\mathrm{goal}}$ to $\log B(\alpha_0) - \log B(\alpha_0 + n)$ and avoiding digamma cancellation loss on sparse `float32` priors. Per-slice structural ledgers retain predictive entropy, $\bar{h}_t$, and state entropy without double-counting $-n_t^\top \ell$.
- **Off-coordinate evaluation:** On damped iterates or trust-region trial points where $\alpha \ne \alpha_0 + n$, `shared_goal_energy` holds the evaluated state's $\alpha$ fixed, recomputes fresh local predictions $n = \sum_t \bar{A}_t \bar{z}_t$ (rather than reading damped count messages), and retains the full $(\alpha - \alpha_0 - n)^\top \ell$ term.
- **Explicit rollover boundary:** `Engine.goal_prior_updates` extracts converged posteriors keyed by prior blob name, and `Engine.with_goal_priors` installs them strictly on a fresh inference state (refusing mid-trial accumulation). `RollingAgent` stages the latest converged goal posterior and rolls it once in `reset_episode`, preserving both active and staged concentrations in checkpoints. *(Whereas LAIF Part II §7.2 rolls an observed terminal outcome into preferences—handled in CFFG by [D06a](D06a-vmp-dirichlet-edges.md)—this API implements the unobserved Fig. 5 predicted-goal rollover explicitly.)*

For a Dirichlet sensor held at its current concentrations, use
$\bar A=E[A]$ and $\bar h_j=E[H(A_{:j})]$. The local structural contribution
is $-H(n_t)+\bar z_t^\top\bar h-H(\bar z_t)$. Evaluating it directly avoids
subtracting two large goal costs. The remaining goal charge above is pooled once.
Only observed outcomes update the held sensor, and the functional $\mu_3$
tilt still requires a fixed preference.

## Scope & Executable Anchors

- **Numerical & Compile-Time Contract:** Missing or non-positive $\alpha_0$ fails at compile time. Exact-zero predicted observation mass ($n_{t,x} = 0$) contributes an exact zero count with no probability floors, remaining finite in `float32` and at observation cardinalities $10$–$100\times$ the analytical oracles.
- **Executable Tests:**
  - `tests/test_goal_learning.py` compares separate and joint updates against analytic policy weights, signed energy, overrides and trial restarts.
  - `test_mu1_shared_goal_posterior_and_complete_fe_match_direct_algebra`, `test_sweeps_replace_mu1_and_explicit_rollover_adds_one_new_trial`, and `test_float32_sparse_zero_mass_and_uncomfortable_observation_scale` verify (D06c.1–D06c.2) and trial rollover.
  - `tests/test_shared_goals.py` (`test_mixed_shape_step_pools_one_shared_goal`, `test_off_coordinate_energy_charges_one_shared_parameter_term`, `test_outer_trial_coordinates_keep_goal_aliases_equal`, `test_float32_sparse_support_with_32_shared_composites`) pins cross-group pooling, off-coordinate ledger evaluation, and trust-region alias consistency.
