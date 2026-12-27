[← Back to Derivations Index](README.md)

# D04 — Gaussian Conjugate Learning: NIW, Square-Root MNIW, Mixed Scoring, and Precision VMP

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | In-graph scalar precision VMP (`gaussian_prec`), between-trial conjugate learners (`NIW`, `MNIW`, `SquareRootMNIW`, `Gamma`), mixed Gaussian–categorical responsibility scoring, and frame-local spatial/appearance regression. |
| **Approximation / Exactness** | Exact in-graph mean-field VFE for `gaussian_prec` ($q(x)q(\tau)$); exact conjugate posteriors from soft node-belief moments (`Engine.gaussian_node_stats`), rolled forward via expected natural precision $\mathbb{E}[W] = \nu_n \Psi_n^{-1}$. |
| **Bound Direction** | `gaussian_prec` optimizes the exact mean-field VFE upper bound on $-\log Z$ (monotonically non-increasing across sweeps); empirical-Bayes rollover omits the within-sweep coefficient-covariance trace and constant $\mathbb{E}[\log|W|] - \log|\mathbb{E}[W]|$. |
| **Code & Test Anchors** | `tests/test_conj.py`, `tests/test_gauss_vmp.py`, `tests/test_square_root_mniw.py`, `tests/test_hybrid_readouts.py`, `tests/test_mixed_scoring.py`, `tests/test_mixed_learning.py`, `tests/test_frame_regression.py`, `tests/test_axiom_spatial.py` |

## Plain-English Intuition

Gaussian conjugate learning in CFFG mirrors discrete Dirichlet learning: run message passing to convergence, extract soft sufficient statistics directly from each factor's Gaussian joint belief $(\eta_J, \Lambda_J)$, fold those moments into conjugate priors (Normal-Inverse-Wishart for Gaussian priors, Matrix-Normal-Inverse-Wishart for linear transitions and emissions, Gamma for scalar precisions), and roll the updated expected natural parameters into the next trial. Just as Dirichlet learning rolls forward $\mathbb{E}[\log A]$ rather than $\log \mathbb{E}[A]$, Gaussian learning rolls forward the expected precision $\mathbb{E}[W] = \nu_n \Psi_n^{-1}$ (with mean $M_n$), not the inverse of the point covariance $\Psi_n / (\nu_n - d - 1)$. Messages constructed from $\mathbb{E}[W]$ match geometric-mean VMP messages up to the omitted parameter-covariance trace term.

Naive textbook sufficient-statistic formulas compute scatter matrices by subtracting large outer products ($\sum \mathbb{E}[\tilde{x}\tilde{x}^\top] - M_n \Lambda_n M_n^\top$). When predictors sit far from the origin, floating-point cancellation corrupts both the residual scale $\Psi_n$ and column precision $\Lambda_n$—for instance, at center $c = 2^{27}$, `float64` rounds $c^2 + 2$ to $c^2$, erasing within-observation contrast precision in the dense Gram matrix. Formulating NIW updates around translation-invariant centered spreads (`NIW.update_centered`) and storing MNIW column precision directly as a row-pivoted upper-triangular QR factor $R$ with $\Lambda_n = R^\top R$ (`SquareRootMNIW`) eliminates Gram-matrix rounding entirely.

For scalar Gaussian factors whose precision is unknown *within* an inference trial, `gaussian_prec` connects a scalar Gaussian edge $x$ directly to an `ef:gamma` precision edge $\tau$ ([D02](D02-exponential-family-contract.md)). Under mean-field factorization $q(x)q(\tau)$, both VMP messages and the node energy are closed form, so coordinate sweeps monotonically decrease the exact mean-field VFE without needing a trial-boundary rollover loop.

## Formal Derivation & Update Rules

### D04.1 In-Graph Scalar Precision VMP (`gaussian_prec`)

Consider $f(x; m, \tau) = \mathcal{N}(x; m, \tau^{-1})$ with scalar Gaussian edge $x$, `ef:gamma` precision edge $\tau$ carrying natural parameters $\eta_\tau = (\alpha - 1, -\beta)$, and location parameter $m$. Given current edge marginals $q(x) = \mathcal{N}(\bar{x}, v)$ and $q(\tau) = \mathrm{Gamma}(\alpha, \beta)$ with $\mathbb{E}_q[\tau] = \alpha/\beta$ and expected squared residual $s := \mathbb{E}_q[(x - m)^2] = (\bar{x} - m)^2 + v$:

| Target | VMP Rule / Term | Formula |
| :--- | :--- | :--- |
| **Message $\to x$** | $\exp(\mathbb{E}_{q(\tau)}[\log f])$ (information form) | $\big(\mathbb{E}[\tau]\, m,\; \mathbb{E}[\tau]\big) = \left(\frac{\alpha}{\beta} m,\; \frac{\alpha}{\beta}\right)$ |
| **Message $\to \tau$** | $\exp(\mathbb{E}_{q(x)}[\log f]) \propto \tau^{1/2} e^{-\tau s / 2}$ (`ef:gamma` natural) | $\Delta\eta_\tau = \left(\frac{1}{2},\; -\frac{s}{2}\right)$ |
| **Node VFE Term** | $-\mathbb{E}_{q(x)q(\tau)}[\log f(x; m, \tau)]$ | $-\frac{1}{2}\big(\psi(\alpha) - \ln\beta\big) + \frac{1}{2}\ln(2\pi) + \frac{1}{2}\frac{\alpha}{\beta} s$ |

Both messages read complete edge marginals rather than cavities (the VMP convention). Improper $q(x)$ or $q(\tau)$ emits vacuous messages and $+\infty$ node energy. Across $n$ `gaussian_prec` factors sharing one $\tau$ edge with prior $\mathrm{Gamma}(\alpha_0, \beta_0)$, the VMP fixed point automatically realizes the conjugate Gamma update $\alpha_n = \alpha_0 + \frac{n}{2}$, $\beta_n = \beta_0 + \frac{1}{2}\sum_{t=1}^n s_t$.

### D04.2 NIW Conjugate Updates and Mixed-Observation Scoring

**Uncentered and Centered NIW Updates.** Given prior $(\mu_0, \kappa_0, \Psi_0, \nu_0)$ and $n$ soft observations with means $\bar{x}_t$ and second moments $S_t = \mathbb{E}_q[x x^\top]_t$ (within-observation covariance $C_t = S_t - \bar{x}_t \bar{x}_t^\top$), the conjugate posterior $(\mu_n, \kappa_n, \Psi_n, \nu_n)$ satisfies $\kappa_n = \kappa_0 + n$, $\nu_n = \nu_0 + n$, $\mu_n = (\kappa_0 \mu_0 + \sum_t \bar{x}_t)/\kappa_n$, and $\Psi_n = \Psi_0 + \sum_t C_t + \sum_t \bar{x}_t \bar{x}_t^\top + \kappa_0 \mu_0 \mu_0^\top - \kappa_n \mu_n \mu_n^\top$.

For fractional responsibilities $w_t \ge 0$, write $n = \sum_t w_t$ and weighted mean $m = \frac{1}{n}\sum_t w_t m_t$ over conditional means $m_t$ and covariances $C_t$. Grouping sums around $m$ yields the translation-invariant `NIW.update_centered` update (returning the exact prior when $n = 0$):

$$\kappa_n = \kappa_0 + n, \qquad \nu_n = \nu_0 + n, \qquad \mu_n = \mu_0 + \frac{n}{\kappa_n}(m - \mu_0)$$

$$\Psi_n = \Psi_0 + \sum_t w_t\Big[C_t + (m_t - m)(m_t - m)^\top\Big] + \frac{\kappa_0 n}{\kappa_n}(m - \mu_0)(m - \mu_0)^\top$$

**Rollover:** $\mu_{\mathrm{next}} = \mu_n$, $W_{\mathrm{next}} = \mathbb{E}[W] = \nu_n \Psi_n^{-1}$.

**Shared Responsibilities for Mixed Gaussian–Categorical Records.** For mixture component $k$ carrying NIW parameters $(m, \kappa, \Psi, \nu)$ on $\mathbb{R}^d$ and Dirichlet concentrations $a_h$ for each categorical field $h$, an uncertain continuous observation $(x, V)$ and observed category $c_h$ contribute expected log-likelihoods:

$$\mathbb{E}[\log|\Lambda|] = \sum_{i=1}^d \psi\!\left(\frac{\nu + 1 - i}{2}\right) + d\log 2 - \log|\Psi|$$

$$L_G = \frac{1}{2}\!\left(\mathbb{E}[\log|\Lambda|] - d\log(2\pi) - \frac{d}{\kappa} - \nu\Big[(x - m)^\top \Psi^{-1}(x - m) + \mathrm{tr}(\Psi^{-1} V)\Big]\right), \qquad L_{\mathrm{cat},h} = \psi(a_{h,c_h}) - \psi\!\left(\sum_j a_{h,j}\right)$$

Missing fields contribute $0$. Softmaxing $L_G + \sum_h L_{\mathrm{cat},h}$ (plus optional expected log mixing weights, while retaining the unnormalized total score for absolute-fit diagnostics) produces a single shared responsibility per informative record: it increments the mixing count once, weights `NIW.update_centered` on the continuous head, and adds a weighted one-hot vector to each observed categorical head.

### D04.3 Frame-Local Appearance Regression and Spatial Inference

The [frame regression](../../tools/axiom/axiom_models/frame_regression.py) and
[spatial update](../../tools/axiom/axiom_models/axiom_spatial.py) are a repository-only
application of the conjugate rules. The independent checks live in
[the regression tests](../../tests/test_frame_regression.py) and [spatial tests](../../tests/test_axiom_spatial.py).

When pixels partly assigned to a slot share an uncertain spatial input $(x, C)$ with $S = C + x x^\top$ and each output channel models coefficients $w \sim \mathcal{N}(m, P^{-1}/\tau)$ with noise precision $\tau \sim \mathrm{Gamma}(a, b)$:

- **Expected pixel log-likelihood (per channel):**
  $$\ell_{\mathrm{px}} = \frac{1}{2}\!\left[\psi(a) - \log(2\pi b) - \frac{a}{b}\big((y - m x)^2 + m C m^\top\big) - \mathrm{tr}(P^{-1} S)\right]$$
- **Channel parameter update** (for total slot pixel weight $h = \sum_{\mathrm{px}} w_{\mathrm{px}}$; bias terms append a unit input with zero variance):
  $$P' = P + h S, \qquad a' = a + \frac{h}{2}, \qquad b' = b + \frac{1}{2}\!\left[\sum_{\mathrm{px}} w_{\mathrm{px}}(y_{\mathrm{px}} - m' x)^2 + h\, m' C m'^\top + (m' - m) P (m' - m)^\top\right]$$
  where $m'$ solves the weighted normal equations. Every increment in $b'$ is a non-negative squared distance, preserving fine within-frame variance around large predictions.
- **Reverse spatial inference** across $O$ channels with stacked coefficient means $M$ partitioned into spatial indices $u$ and bias index $c$: define $G = O P^{-1} + M^\top \mathrm{diag}(a/b) M$. Starting from the frame prior on each sweep, a pixel of weight $w$ adds $w G_{uu}$ to spatial precision and $w\big(M_u^\top \mathrm{diag}(a/b)\, y - G_{uc}\big)$ to the spatial information vector. The released AXIOM model couples axes with rank-one precision $C=10^{-8}\mathbf{1}\mathbf{1}^\top$ once per position solve in both precisions. This fixed model coefficient adds $-C\mu_0$ to the gradient centered at the prior mean $\mu_0$. With base precision $2I$, the cross covariance is $-10^{-8}/(4+4\cdot10^{-8})$. Unused slots keep their previous coordinates.

### D04.4 MNIW and `SquareRootMNIW` Regression Learning

**Raw Sufficient-Statistic Form.** For `gaussian_linear` ($y \sim \mathcal{N}(A x + b, W^{-1})$) with augmented input $\tilde{x} = [x; 1]$, prior $(M_0 \in \mathbb{R}^{d_y \times (d_x+1)}, \Lambda_0 \in \mathbb{R}^{(d_x+1)\times(d_x+1)}, \Psi_0, \nu_0)$, and summed trial moments $S_{yy} = \sum \mathbb{E}[y y^\top]$, $S_{y\tilde{x}} = \sum \mathbb{E}[y \tilde{x}^\top]$, $S_{\tilde{x}\tilde{x}} = \sum \mathbb{E}[\tilde{x}\tilde{x}^\top]$ over $n$ occurrences:

$$\Lambda_n = \Lambda_0 + S_{\tilde{x}\tilde{x}}, \qquad M_n = \big(M_0 \Lambda_0 + S_{y\tilde{x}}\big)\Lambda_n^{-1}, \qquad \nu_n = \nu_0 + n, \qquad \Psi_n = \Psi_0 + S_{yy} + M_0 \Lambda_0 M_0^\top - M_n \Lambda_n M_n^\top$$

with rollover $[\bar{A}\;\bar{b}] = M_n$ and $\mathbb{E}[W] = \nu_n \Psi_n^{-1}$ ($\Psi_n \succ 0$ is guaranteed by the Schur complement and asserted directly without ridging).

**Centered QR and `SquareRootMNIW`.** Given conditional joint moments over $(y, x)$ per occurrence, factor the joint covariance as $F F^\top$ (preserving input–output correlation even when singular; clamped outputs have zero deviation) and scale mean and deviation rows by $\sqrt{w}$. Stack input deviations (with $0$ intercept), mean inputs (with $1$ intercept), and the prior upper root $R_0$ ($\Lambda_0 = R_0^\top R_0$) into design $D$, with paired output residuals relative to $M_0$ ($0$ on the prior rows) in $E$. Let $P$ permute rows of $D$ in descending order of maximum absolute entry, compute thin QR $P D = Q R$ (enforcing positive diagonal signs on upper-triangular $R$), and solve $P D T \approx P E$:

$$M_n = M_0 + T^\top, \qquad \Lambda_n = R^\top R, \qquad \Psi_n = \Psi_0 + (E - D T)^\top (E - D T)$$

Storing $R$ directly as the next trial's prior block avoids ever forming $D^\top D$: predictor contrast precision is $\|R v\|_2^2$ and conditional matrix-normal column noise is $Z R^{-\top}$. For two predictors with identical large center $c = 2^{27}$, unit covariance, and identity prior, `SquareRootMNIW` preserves exact contrast precision $\|R v\|_2^2 = 4$ (after one update) and $6$ (after two) on $v = [1, -1, 0]^\top$, whereas dense Gram arithmetic collapses because `float64` rounds $c^2 + 2$ to $c^2$.

### D04.5 Exact Joint NIW and MNIW Sampling

To sample full generative parameters from an NIW or MNIW posterior via the reversed Bartlett decomposition ([Axen, 2023](https://arxiv.org/abs/2310.15884)), factor $\Psi = L L^\top$ and construct lower-triangular $T \in \mathbb{R}^{d \times d}$ with $T_{ij} \sim \mathcal{N}(0, 1)$ for $i > j$ and $T_{ii} = \sqrt{\chi^2(\nu - d + 1 + i)}$ for $i \in \{0, \dots, d-1\}$. Since $T^\top T \sim \mathrm{Wishart}(I, \nu)$, solving $S = L T^{-1}$ yields $\Sigma = S S^\top \sim \mathrm{IW}(\Psi, \nu)$. With independent standard normal $z \in \mathbb{R}^d$ or $Z \in \mathbb{R}^{d_y \times (d_x+1)}$ and $\Lambda = C C^\top$ (or $C = R^\top$ in `SquareRootMNIW`):

$$\mu_{\mathrm{draw}} = \mu + \frac{1}{\sqrt{\kappa}} S z, \qquad M_{\mathrm{draw}} = M + S Z C^{-1}$$

## Scope & Executable Anchors

- **Precision VMP & Conjugate Learners:** `tests/test_gauss_vmp.py` (`gaussian_prec` VFE monotonicity and exact Gamma posterior parity when $x$ is observed), `tests/test_conj.py` (`NIW`, `NIW.update_centered`, `MNIW`, LGSSM parameter recovery from soft beliefs, and stratified NIW/MNIW Bartlett sampling moments), `tests/test_hybrid_readouts.py` (component covariance extraction).
- **Numerical & Mixed Extensions:** `tests/test_square_root_mniw.py` ($c = 2^{27}$ rational contrast oracle, correlated centered QR updates, and reversed centers), `tests/test_mixed_scoring.py` & `tests/test_mixed_learning.py` (mixed NIW–Dirichlet responsibilities and additive updates), `tests/test_frame_regression.py` & `tests/test_axiom_spatial.py` (appearance normal equations and spatial reverse inference).
