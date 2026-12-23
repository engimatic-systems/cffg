[← Back to Derivations Index](README.md)

# D05 — Hybrid GFE Epistemics: Continuous Curiosity via Discrete Regimes

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | Hybrid P-substituted observation composite (`src/cffg/hybrid_gfe.py`): $f(x \mid z, s) = \mathcal{N}(x; A_s z + b_s, V_s)$ facing an absorbed Gaussian goal $\tilde{p}(x) = \mathcal{N}(g, \Gamma)$. |
| **Approximation / Exactness** | Exact conditional state information and quadratic risk. Shared-covariance binary information uses the softplus enclosure below. Other mixtures use Gaussian collapse. |
| **Bound Direction** | Two-sided at fixed components for the binary rule. The general collapse gives an optimistic lower bound on local GFE. |
| **Code & Test Anchors** | `src/cffg/hybrid_gfe.py`, `src/cffg/experiments/hybrid_epistemics.py`, `tests/test_hybrid_epistemics.py` |

## Plain-English Intuition

In a purely linear-Gaussian state-space model (LGSSM) with additive controls, expected and generalised free energy generate **zero policy-dependent curiosity**: Kalman state and predictive covariances evolve independently of deterministic controls, so every entropy and mutual-information term takes the exact same value across all candidate policies (Koudahl, Kouw & de Vries, *Entropy* 23:1565, 2021). This is a mathematical theorem of the linear-Gaussian model class (re-proved in Proposition 5 below), not a missing message rule.

Continuous active exploration emerges as soon as uncertainty or control enters *multiplicatively* through discrete operating modes, sensor choices, or switching dynamics—exactly the discrete selector variables $s \in \{0, \dots, K-1\}$ carried by CFFG's switching-Gaussian factors ([D03](D03-gaussian-mixtures.md)). Attaching LAIF's P-substitution constraint to a hybrid Gaussian-mixture emission $f(x \mid z, s) = \mathcal{N}(x; A_s z + b_s, V_s)$ splits the node's Generalised Free Energy into three interpretable pieces:

1. **Regime epistemics $I(x; s)$:** Information gained about *which discrete mode governs the world*—the channel that makes active probing and sensing valuable even at short-term pragmatic cost.
2. **Conditional state epistemics $\sum_s \rho_s I(x; z \mid s)$:** Exact closed-form log-determinant ratios pricing continuous sensor precision within each regime (reducing to a policy-independent constant in the $K = 1$ additive-LGSSM limit).
3. **Pragmatic goal cross-entropy $C(q_w, \tilde{p})$:** Exact closed-form quadratic risk plus variance penalty against the Gaussian goal $\mathcal{N}(g, \Gamma)$.

Unlike transition curiosity ([D01](D01-dynamics-curiosity.md)), $x$ is the observed variable itself, so there is **no data-processing gap**. The general fallback is scoring the non-elementary differential entropy $H[q_w]$ of the Gaussian predictive mixture via the moment-matched collapsed Gaussian $\mathcal{N}(\bar{\bar{x}}, \bar{P})$. Because a Gaussian maximizes entropy for given second moments, $\hat{I}(x; s) \ge I(x; s)$ and $\hat{G} \le G$ (optimistic lower bound), becoming exact ($0 = 0$) whenever regime predictions coincide.

## Formal Derivation & Update Rules

### D05.1 Substituted Hybrid Objective and Epistemic Channels

**Setting.** Consider a hybrid observation factor $f(x \mid z, s) = \mathcal{N}(x; A_s z + b_s, V_s)$ with discrete selector $s \in \{0, \dots, K-1\}$, continuous state $z \in \mathbb{R}^{d_z}$, and substituted future observation $x \in \mathbb{R}^{d_x}$ facing an exterior Gaussian goal $\tilde{p}(x) = \mathcal{N}(g, \Gamma)$. Under the [D03](D03-gaussian-mixtures.md) labelled-mixture belief $q(z, s) = \rho_s\, \mathcal{N}(z; m_s, S_s)$, each regime's predictive Gaussian has mean $\bar{x}_s = A_s m_s + b_s$ and covariance $P_s = A_s S_s A_s^\top + V_s$, yielding the substituted mixture marginal:

$$q_w(x) = \sum_{s=0}^{K-1} \rho_s\, \mathcal{N}(x; \bar{x}_s, P_s)$$

Write $\mathcal{N}H(P) := \frac{1}{2}\log|2\pi e P|$ for Gaussian differential entropy and $h_s := \mathcal{N}H(V_s)$. P-substitution on $\{x\}$ constrains $\tilde{q}(x, z, s) = q(z, s) f(x \mid z, s)$ and substitutes $\log q_w(x)$ for the $x$-marginal inside the node objective:

$$G[q] = \mathbb{E}_{\tilde{q}}\big[\log q_w(x) + \log q(z, s) - \log f(x \mid z, s) - \log \tilde{p}(x)\big]$$

**Proposition 1 (Semi-Closed-Form Node GFE).**

$$G[q] = -H[q_w] + \sum_s \rho_s h_s - H(\rho) - \sum_s \rho_s \mathcal{N}H(S_s) + C(q_w, \tilde{p})$$

$$C(q_w, \tilde{p}) = \frac{1}{2}\log|2\pi\Gamma| + \frac{1}{2}\sum_s \rho_s\Big[(\bar{x}_s - g)^\top \Gamma^{-1}(\bar{x}_s - g) + \mathrm{tr}(\Gamma^{-1} P_s)\Big]$$

*Proof.* The $x$-marginal of $\tilde{q}$ is $q_w$, giving $-H[q_w]$. Because Gaussian noise entropy is mean-independent, $-\mathbb{E}_{\tilde{q}}[\log f] = \sum_s \rho_s h_s$. Joint belief entropy splits as $\mathbb{E}[\log q(z, s)] = -H(\rho) - \sum_s \rho_s \mathcal{N}H(S_s)$, and $-\mathbb{E}_{q_w}[\log \tilde{p}]$ integrates a quadratic against each Gaussian component in closed form. Every term except $H[q_w]$ is elementary. $\square$

**Proposition 2 (Two Epistemic Channels).**

$$G[q] = -I_{\tilde{q}}(x; z, s) - H\big[q(z, s)\big] + C(q_w, \tilde{p}), \qquad I(x; z, s) = I(x; s) + \sum_s \rho_s I(x; z \mid s)$$

$$I(x; z \mid s) = \frac{1}{2}\big(\log|P_s| - \log|V_s|\big) \quad \text{(exact)}, \qquad I(x; s) = H[q_w] - \sum_s \rho_s \mathcal{N}H(P_s)$$

*Proof.* Substitute $I(x; z, s) = H[q_w] - \mathbb{E}_{q(z,s)}[H[f]] = H[q_w] - \sum_s \rho_s h_s$ into Proposition 1 and apply the mutual-information chain rule. $\square$

### D05.2 Mixture-Entropy Sandwich and Regime-Simplex Stationarity

**Proposition 3 (Entropy Sandwich and Optimistic Collapse Surrogate).** Let $\bar{\bar{x}} = \sum_s \rho_s \bar{x}_s$ and $\bar{P} = \sum_s \rho_s [P_s + (\bar{x}_s - \bar{\bar{x}})(\bar{x}_s - \bar{\bar{x}})^\top]$ be the moment-matched predictive collapse, and define $\hat{H} := \mathcal{N}H(\bar{P})$. Then $H[q_w]$ is sandwiched between closed-form bounds:

$$\max\!\left(\sum_s \rho_s \mathcal{N}H(P_s),\; -\sum_s \rho_s \log \sum_t \rho_t \mathcal{N}(\bar{x}_s; \bar{x}_t, P_s + P_t)\right) \le H[q_w] \le \min\!\left(\hat{H},\; H(\rho) + \sum_s \rho_s \mathcal{N}H(P_s)\right)$$

Consequently, the collapse surrogate $\hat{I}(x; s) := \hat{H} - \sum_s \rho_s \mathcal{N}H(P_s)$ and surrogate objective $\hat{G}[q]$ satisfy:

$$0 \le I(x; s) \le \hat{I}(x; s), \qquad I(x; s) \le H(\rho) \le \log K, \qquad \hat{G}[q] \le G[q]$$

with equality $\hat{I} = I = 0$ and $\hat{G} = G$ if and only if all supported components $(\bar{x}_s, P_s)$ coincide.

*Proof.* Upper bounds follow from maximum entropy of the Gaussian at fixed moments and $H[x] \le H[x, s] = H(\rho) + \sum_s \rho_s H[x \mid s]$. Lower bounds follow from conditioning ($H[x] \ge H[x \mid s]$) and Jensen's inequality inside each component (Hershey–Olsen). Nonnegativity $\hat{I} \ge 0$ holds because $\bar{P} \succeq \sum_s \rho_s P_s$ and $\log|\cdot|$ is Loewner-monotone and concave. $\square$

*(Diagnostic note: For widely separated regimes, $\hat{I}(x; s)$ can exceed $\log K$, so diagnostics report the discrete cap $H(\rho)$ alongside $\hat{I}$.)*

**Proposition 4 (Stationarity over the Regime Simplex).** Holding the continuous conditional moments $(m_s, S_s)$ at their [D03](D03-gaussian-mixtures.md) message-passing values and coupling the incoming selector log-message $\mu_e(s)$, stationarity of $\hat{G}[\rho] - \sum_s \rho_s \mu_e(s)$ on $\Delta^{K-1}$ yields the $K$-logit fixed point ($O(K^3)$ Newton per sweep; Brouwer existence holds by continuity on $\Delta^{K-1}$):

$$\bar{\rho} = \mathrm{softmax}\big(r(\bar{\rho}) + \mu_e\big), \qquad r_s(\rho) = \frac{\partial \hat{H}}{\partial \rho_s} - h_s + \mathcal{N}H(S_s) - c_s$$

$$\frac{\partial \hat{H}}{\partial \rho_s} = \frac{1}{2}\mathrm{tr}\!\Big(\bar{P}^{-1}\big[P_s + \bar{x}_s \bar{x}_s^\top - \bar{x}_s \bar{\bar{x}}^\top - \bar{\bar{x}} \bar{x}_s^\top\big]\Big), \qquad c_s = \frac{1}{2}\Big[(\bar{x}_s - g)^\top \Gamma^{-1}(\bar{x}_s - g) + \mathrm{tr}(\Gamma^{-1} P_s)\Big]$$

- **Outgoing selector message:** $\mu_{\to\mathrm{sel}}(s) = r_s(\bar{\rho})$ (dropping own incoming $\mu_e$).
- **Node GFE ledger:** $\hat{G}(\bar{\rho})$ evaluated directly from Proposition 1 with $\hat{H}$ (never the stationary Lagrangian value, which includes $-\bar{\rho}^\top \mu_e$).
- **Exterior vs. interior $x$-edge:** In the exterior absorbed-goal composite, $x$ terminates at $\tilde{p}(x)$; an interior variant facing downstream $\mu_{\mathrm{down}}$ sends the collapsed Gaussian cavity $\mathrm{collapse}(q_w) \oslash \mu_{\mathrm{down}}$ in information form.

#### Binary shared-covariance information

For two supported components let $d^2=(m_1-m_2)^T P^{-1}(m_1-m_2)$
and $l=\log(\rho_1/\rho_2)$. Whitening reduces the competitor log ratio
under each component to a Gaussian with mean $\mp l-d^2/2$ and variance
$d^2$. Thus $D_i=\mathrm{KL}(f_i\Vert q_w)=-\log\rho_i-B_i$,
$I=\sum_i\rho_i D_i$, and $H(q_w)=H(N(0,P))+I$.
A single live component has zero information. The implementation checks
$\|L^{-1}(P_2-P_1)L^{-T}\|_\infty\le8\epsilon$ with $LL^T=P_1$.
The enclosure concerns the resulting common-covariance model at fixed moments.

[Li §3](https://arxiv.org/pdf/2611.32270v3) gives the positive mixture
$\sum_i w_i\Phi(s_i t)$ with uniform sigmoid error $\delta=1.26\,10^{-11}$
([coefficients](https://github.com/li-ruijie/LogisNormIntegral/tree/v0.3.3/inst/certs)).
Integrate from zero, anchor at $\log 2$, then average over $T\sim N(\mu,v)$.
With $r_i=\sqrt{v+s_i^{-2}}$, $z_i=|\mu|/r_i$ this yields

$$B=\mu_++\log2-\phi(0)\sum_i w_i/s_i+
\sum_i w_i r_i[\phi(z_i)-z_i\Phi(-z_i)].$$

The error is at most $\delta E|T|\le\delta\sqrt{\mu^2+v}$.
Differentiating gives $B_\mu=\sum_i w_i\Phi(\mu/r_i)$ and
$B_{\mu\mu}=2B_v=\sum_i w_i\phi(\mu/r_i)/r_i$. At zero variance use
ordinary softplus and its derivatives directly.

For $F(z)=\phi(z)-z\Phi(-z)$, $|zF'|\le\phi(0)$ and
$\partial_r(rF)=\phi(z)$. A CPU check against SciPy over float32 values
from $2^{-27}$ through 16 gave maximum absolute error below $0.86\epsilon$
in $F$. Smaller arguments have negligible variation and larger tails are
below float32 range. Allowing $2\epsilon$ absolute error in $F$,
$4\epsilon$ relative error in $r$, the rounded coefficients, products and
eleven summands with $\sum w_i r_i\le\sqrt v+1.738$ gives the conservative
allowance $16\epsilon(2+\sqrt v+\mu_+)$. This assumes CPU special-function
accuracy, without a guarantee for other device libraries.

Include the recipient's prior odds only in the stationarity equation.
For effective cost difference $\Delta c$ (including negative incoming odds),
$R=2l+\Delta c+B_1-B_2$. Its derivative in $l$ lies in $[1,2]$ by
monotonicity and reflection. Newton steps stay between $-\Delta c$ and
$-\Delta c/2$ with bisection fallback. Since $d l/dp\ge4$, the absolute
residual plus both error radii divided by four bounds probability error.
The outgoing odds subtract incoming odds. The ledger uses $-I$ without
the incoming odds. Compare cost against both information endpoints, leaving
overlap unresolved. At $d=4$ and equal weights $I=0.63272019$ nats, so the
0.66-nat probe loses by 0.02728 nats.

#### Live downstream factors and edge entropy

Write $y$ for the substituted output, $z$ for its input and $m$ for the
downstream message. The substituted node owns only

$$G_a=-H_*(q_y)+E_q H[f(y|z,s)]-H(q_{z,s}).$$

Stationarity varies $G_a-E\log m-E\log\mu_{in}-E\log\mu_e$.
Consequently the output sends $q_y/m$ on common support, or the difference
of Gaussian natural parameters after projection. The edge uses the entropy
of the belief actually represented on the wire. A terminal factor $c$
contributes $-H(q_y)-E\log c$, so its first term cancels the edge correction
$+H(q_y)$. The remaining cost is exactly the absorbed risk, including the
Gaussian normalizer. This cancellation works for either choice of $H_*$.
For unit component variance and means $\pm2$ versus zero, a goal variance
$2/0.66$ adds 0.66 nats. Collapse subtracts 0.80471896 nats with diagnostic
bounds [0.52157080, 0.69314718]. The shared rule subtracts 0.63272019 nats.
The two representations therefore agree on each approximation's decision.

For a categorical channel $A$, $q_y=\bar A q_z$ and the backward log message
is $\bar A^T(\log m-\log q_y)-h$. A positive column entry at an excluded
outcome excludes the whole state. Solve on the remaining face. With identity
channel, parent prior $a$, conditional $C$ and input prior $d$, the optimum is
$q_z=q_y=\sqrt{d\odot Ca}/Z$. The parent marginal is
$a\odot C^T(q_y/(Ca))$ and total energy is $-2\log Z$.

For a Gaussian mixture, write $\log m=k+e^Ty-y^TDy/2$. Proposition 4 uses
$c_s=D:(P_s+m_s m_s^T)/2-e^Tm_s$ and never requires $D^{-1}$.
Keep the D05 held continuous input coordinate and send the selector update
extrinsically. If the downstream model is $g\sim N(g_0,U)$,
$y|g\sim N(Bg+c,R)$, put $v=Bg_0+c$, $C=R+BUB^T$, $K=UB^TC^{-1}$.
Conditioning then averaging over projected $q_y=N(b,P)$ gives
$q_g=N(g_0+K(b-v),U-KCK^T+KPK^T)$. The joint conditional entropy cancels,
leaving exactly $-E\log N(y;v,C)$. The backward linear integral needs
$R^{-1}+P^{-1}-C^{-1}\succ0$ even when $P^{-1}-C^{-1}$ is signed.
For $B=U=R=1$ and $P=5$, outgoing precision is $-0.3$ and parent variance 1.75.

### D05.3 LGSSM Policy Independence and Parameter Novelty

**Proposition 5 (LGSSM Policy-Independence Theorem — Koudahl et al., 2021).** Consider an additive-control LGSSM ($K = 1$) with $z_t = F z_{t-1} + B u_t + w_t$ ($w_t \sim \mathcal{N}(0, Q)$), $x_t = C z_t + e_t$ ($e_t \sim \mathcal{N}(0, R)$), prior $\mathcal{N}(m_0, S_0)$, and deterministic policy $u_{1:T}$. Because $S_t = F S_{t-1} F^\top + Q$ and $P_t = C S_t C^\top + R$ are independent of $u_{1:T}$, every slice has

$$I(x_t; z_t) = \frac{1}{2}\big(\log|C S_t C^\top + R| - \log|R|\big), \qquad I(x_t; s_t) = 0$$

and all state entropies plus $\mathrm{tr}(\Gamma^{-1} P_t)$ are identical across policies; only the pragmatic quadratic $(C m_t(u) - g)^\top \Gamma^{-1}(C m_t(u) - g)$ varies. Thus $\arg\min_u G(u)$ equals the KL-control optimum at every horizon. *(If stochastic controls $q(u)$ are injected into state covariance, $\mathrm{Var}(u)$ inflates $S_t$, rewarding control noise rather than world information.)* Making any of $(C_s, R_s, F_s, Q_s)$ depend on a discrete regime or sensing action $s$ re-opens $I(x; s) > 0$ and restores purposeful exploration.

**Proposition 6 (Continuous Parameter Novelty).** If regime $s$ has uncertain emission mean $p(x \mid s, \mu_s) = \mathcal{N}(x; \mu_s, V_s)$ under a conjugate Gaussian belief $q(\mu_s) = \mathcal{N}(n_s, U_s)$, P-substitution adds the exact parameter-novelty channel:

$$I(x; \mu_s \mid s) = \frac{1}{2}\big(\log|V_s + U_s| - \log|V_s|\big) = \mathbb{E}_x\!\Big[\mathrm{KL}\big(q(\mu_s \mid x) \parallel q(\mu_s)\big)\Big] \ge 0$$

which vanishes smoothly as $U_s \to 0$ (and remains closed-form via Student-$t$ and digamma entropies under full NIW uncertainty).

## Scope & Executable Anchors

- **Architectural Scope:** Continuous exploration in CFFG attaches P-substitution composites (`src/cffg/hybrid_gfe.py`) to hybrid mixture factors while continuous edges retain exact/collapsed Gaussian BP messages; no pure-Gaussian GFE message arena exists because Proposition 5 proves its epistemic differential is identically zero.
- **Probe-Then-Commit Benchmark (`src/cffg/experiments/hybrid_epistemics.py`):** Binary unknown regime ($\frac{1}{2}/\frac{1}{2}$ prior) with scalar state $z \sim \mathcal{N}(0, 0.25)$; step 1 chooses between `PROBE` ($x = 0.3z \pm 1, \sigma = 0.05$, slightly higher pragmatic risk) and `IDLE` (regime-blind), followed by a step-2 commit. Across 200 episodes, the hybrid GFE scorer probes $100\%$ of the time, collapses post-probe $\hat{I} < 10^{-5}$ (satiation), and succeeds $100\%$ of the time ($\hat{I} = 1.857$ nats vs. exact $\log 2 \approx 0.693$ inside sandwich $[0.540, 0.693]$), whereas the KL-control ablation (dropping MI terms) probes $0\%$ and succeeds $44.5\%$.
- **Executable Tests (`tests/test_hybrid_epistemics.py`):**
  - `test_entropy_sandwich_against_quadrature`, `test_sandwich_strict_when_separated_tight_when_coincident`, and `test_gfe_hat_lower_bounds_exact_objective` verify Proposition 3.
  - `test_collapse_entropy_gradient_matches_finite_differences`, `test_fixed_point_satisfies_its_equation`, and `test_fixed_point_is_constrained_minimum` verify Proposition 4.
  - `test_additive_lgssm_epistemics_constant_across_policies` and `test_switching_emission_restores_policy_dependent_epistemics` verify Proposition 5 through the general hybrid code path.
  - `test_probe_experiment_gfe_explores_and_wins`, `test_probe_experiment_ablation_never_explores`, plus `float32`, degenerate-belief, and improper-covariance contract checks.
