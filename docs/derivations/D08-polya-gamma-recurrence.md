[← Back to Derivations Index](README.md)

# D08 — Recurrent Stick-Breaking and Binary-Tree Transitions via Pólya–Gamma VMP

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | State-dependent discrete regime transition `recurrence_link` ($p(j \mid i, x)$) driven by continuous Gaussian state $x \in \mathbb{R}^d$ over stick-breaking lists and rooted binary logistic trees, plus between-trial weight learner `conj.PGWeights`. |
| **Approximation / Exactness** | Exact Pólya–Gamma integral augmentation reduced under mean-field $q(i)q(j)q(x)\prod q(\omega)$ (or structured pair $\rho_{ij}$ in [D09](D09-structured-categorical-recurrence.md)) to the closed-form Jaakkola–Jordan quadratic bound; exact conditional Gaussian weight posterior at held PG tilts. |
| **Bound Direction** | **Conservative upper bound** on exact variational free energy at held beliefs ($F_{\mathrm{rec}}^{\mathrm{JJ}} \ge F_{\mathrm{rec}}^{\mathrm{exact}}$ because $L_{\mathrm{rec}}^{\mathrm{JJ}} \le \mathbb{E}_q[\log p(\mathrm{out} \mid \mathrm{in}, x)]$, opposite to [D05](D05-hybrid-gfe-epistemics.md)'s optimistic GFE bound; exact when $\mathrm{Cov}_q(x) = 0$). |
| **Code & Test Anchors** | `tests/test_recurrence_link.py`, `tests/test_conj.py`, `tests/tree_recurrence_oracle.py`, `tests/test_tree_recurrence.py`, `tests/test_tree_recurrence_runtime.py`, `tests/test_tree_recurrence_posterior.py` |

## Plain-English Intuition

In a recurrent switching linear dynamical system (rSLDS), continuous latent states $x \in \mathbb{R}^d$ steer discrete regime transitions—for example, crossing a position threshold switches the active linear dynamics. Representing that dependence requires mapping $x$ into $K$-way transition probabilities $p(j \mid i, x)$ via logistic gates: either a sequential stick-breaking list (reject sticks $0, \dots, j-1$ and accept stick $j$, leaving residual mass to $K - 1$) or a general rooted binary decision tree of $K - 1$ internal logistic gates.

Because logistic sigmoids are non-conjugate to Gaussian state messages, exact message integrals have no closed form. Applying [Polson, Scott & Windle (2013)](https://arxiv.org/abs/1205.0310)'s **Pólya–Gamma (PG) augmentation** introduces one auxiliary scale variable $\omega$ per visited logistic gate, rendering each gate's log-likelihood quadratic in the affine drive $\psi(x) = R^\top x + r$. Optimizing and analytically eliminating independent $q(\omega)$ factors recovers the closed-form **Jaakkola–Jordan (JJ) lower bound** on expected log transition probabilities:
- Categorical messages read an $O(K^2)$ bounded transition table built by prefix or root-to-leaf path sums (never allocating a $K^3$ tensor).
- The continuous drive receives a closed-form Gaussian information message $(\eta_x, \Lambda_x)$ weighted by soft gate exposure and PG precision $\bar{\omega} = \frac{\tanh(\xi/2)}{2\xi}$.
- Between trials, the exact same quadratic augmentation makes the gate weights $\theta = [R; r]$ conjugate to a Gaussian prior (`conj.PGWeights`).
- Because the JJ score lower-bounds $\mathbb{E}_q[\log p(j \mid i, x)]$, the resulting node free energy **upper-bounds** the exact variational energy at the same beliefs.

## Formal Derivation & Update Rules

### D08.1 Stick-Breaking Model and Pólya–Gamma / Jaakkola–Jordan Bound

Let source regime $i \in \{0, \dots, K-1\}$, destination regime $j \in \{0, \dots, K-1\}$, and stick $l \in \{0, \dots, K-2\}$ have affine drive $\psi_{il}(x) = R_{il}^\top x + r_{il}$, with exposure indicator $b_{jl} = \mathbf{1}[j \ge l]$, acceptance indicator $a_{jl} = \mathbf{1}[j = l]$, and signed outcome $\kappa_{jl} = a_{jl} - \frac{1}{2}b_{jl}$:

$$\log p(j \mid i, x) = \sum_{l=0}^{K-2} b_{jl}\log\sigma\!\big((2a_{jl} - 1)\psi_{il}(x)\big)$$

By Theorem 1 of [Polson, Scott & Windle (2013)](https://arxiv.org/abs/1205.0310), each factor admits the exact Gaussian-scale mixture representation:

$$\frac{\exp(a_{jl}\psi_{il})}{\big(1 + \exp(\psi_{il})\big)^{b_{jl}}} = 2^{-b_{jl}}\exp(\kappa_{jl}\psi_{il})\int_0^\infty \exp\!\left(-\frac{1}{2}\omega \psi_{il}^2\right) p_{\mathrm{PG}}(\omega \mid b_{jl}, 0)\,d\omega$$

Under the mean-field family $q(i)q(j)q(x)\prod_{i,l} q(\omega_{il})$ with $\alpha_i = q(i)$, $\beta_j = q(j)$, and $q(x) = \mathcal{N}(m, S)$, define:

$$\mu_{il} = R_{il}^\top m + r_{il}, \qquad \xi_{il}^2 = \mathbb{E}_{q(x)}[\psi_{il}^2] = \mu_{il}^2 + R_{il}^\top S R_{il}, \qquad \bar{\omega}_{il} = \frac{\tanh(\xi_{il}/2)}{2\xi_{il}} \quad \left(\lim_{\xi \to 0}\bar{\omega} = \frac{1}{4}\right)$$

where $\bar{\omega}_{il}$ is the mean of the coordinate-optimal tilted auxiliary $\mathrm{PG}(1, \xi_{il})$ per at-risk trial. Eliminating $q(\omega_{il})$ gives the Jaakkola–Jordan stick success and failure scores:

$$s_{il}^+ = \log\sigma(\xi_{il}) + \frac{\mu_{il} - \xi_{il}}{2} = \frac{\mu_{il}}{2} - \log\!\big(2\cosh(\xi_{il}/2)\big), \qquad s_{il}^- = \log\sigma(\xi_{il}) + \frac{-\mu_{il} - \xi_{il}}{2} = -\frac{\mu_{il}}{2} - \log\!\big(2\cosh(\xi_{il}/2)\big)$$

Accumulating failure prefix sums gives the $O(K^2)$ bounded transition score $T_{ij} = \sum_{l < j} s_{il}^- + \mathbf{1}[j < K - 1]\,s_{ij}^+ \le \mathbb{E}_{q(x)}[\log p(j \mid i, x)]$.

### D08.2 VMP Coordinate Messages, Ledger Bound, and Weight Learning

With destination at-risk mass $B_l = \sum_{j \ge l} \beta_j$ and expected signed success $\bar{\kappa}_l = \beta_l - \frac{1}{2}B_l$, one coordinate-ascent VMP update emits:

$$\log m_{\to\mathrm{out}}(j) = \sum_{i=0}^{K-1} \alpha_i T_{ij} + \mathrm{const}, \qquad \log m_{\to\mathrm{in}}(i) = \sum_{j=0}^{K-1} \beta_j T_{ij} + \mathrm{const}$$

$$\Lambda_x = \sum_{i=0}^{K-1}\sum_{l=0}^{K-2} \alpha_i B_l \bar{\omega}_{il}\, R_{il} R_{il}^\top, \qquad \eta_x = \sum_{i=0}^{K-1}\sum_{l=0}^{K-2} \alpha_i\big(\bar{\kappa}_l - B_l \bar{\omega}_{il} r_{il}\big) R_{il}$$

**Node Free-Energy Ledger.** Writing $L_{\mathrm{rec}}^{\mathrm{JJ}} = \sum_{i,j} \alpha_i \beta_j T_{ij} \le \mathbb{E}_q[\log p(\mathrm{out} \mid \mathrm{in}, x)]$, the node Bethe contribution satisfies:

$$F_{\mathrm{rec}}^{\mathrm{JJ}} = -H\big[q(\mathrm{out})\big] - H\big[q(\mathrm{in})\big] - H\big[q(x)\big] - L_{\mathrm{rec}}^{\mathrm{JJ}} \ge F_{\mathrm{rec}}^{\mathrm{exact}}$$

(Standard interior-edge $+H$ corrections cancel duplicated entropies globally; this inequality compares objectives at held beliefs rather than claiming identical optimizers.)

**Between-Trial Gaussian Weight Learning (`Engine.recurrence_weight_stats`, `conj.PGWeights`).** Augment features $\phi = [x; 1]$ and stick parameters $\theta_{il} = [R_{il}; r_{il}]$ with moments $h = \mathbb{E}_q[\phi] = [m; 1]$ and $M = \mathbb{E}_q[\phi\phi^\top] = \begin{pmatrix} S + m m^\top & m \\ m^\top & 1 \end{pmatrix}$. At the converged factor beliefs (with no argmax hard-assignment; zero-mass regimes contribute exact zero):

$$\Delta\eta_{il} = \alpha_i \bar{\kappa}_l h, \qquad \Delta\Lambda_{il} = \alpha_i B_l \bar{\omega}_{il} M$$

Folding occurrences $t$ into a proper Gaussian prior $\mathcal{N}(\theta_{il}; \Lambda_0^{-1}\eta_0, \Lambda_0^{-1})$ gives the exact conditional posterior $\Lambda_n = \Lambda_0 + \sum_t \Delta\Lambda_t$, $\eta_n = \eta_0 + \sum_t \Delta\eta_t$, rolling forward the posterior mean $\mathbb{E}[\theta_{il}] = \Lambda_n^{-1}\eta_n \mapsto (R_{il}, r_{il})$ as an empirical-Bayes point estimate (as in [D04](D04-gaussian-conjugate-learning.md)).

### D08.3 Generalization to Rooted Binary Logistic Trees

Fix a rooted full binary tree with $K \ge 2$ leaves (bijectively labelled $0, \dots, K - 1$) and $G = K - 1$ internal gates ordered `(accept, reject)` in preorder, with coefficients $R \in \mathbb{R}^{K \times (K-1) \times d}$ and $r \in \mathbb{R}^{K \times (K-1)}$. Along the unique root-to-leaf path $P(j)$, set branch sign $s_{jg} = +1$ (accept), $-1$ (reject), or $0$ ($g \notin P(j)$), exposure $b_{jg} = |s_{jg}|$, acceptance $a_{jg} = \mathbf{1}[s_{jg} = +1]$, and $k_{jg} = a_{jg} - \frac{1}{2}b_{jg} = \frac{1}{2}s_{jg}$:

$$p(j \mid i, x) = \prod_{g \in P(j)} \sigma\!\big(s_{jg}\psi_{ig}(x)\big), \qquad \psi_{ig}(x) = R_{ig}^\top x + r_{ig}$$

- The right-leaning list `(0, (1, (..., (K-2, K-1))))` recovers stick-breaking (`D08.1`) identically.
- A balanced tree caps path depth at $\lceil \log_2 K \rceil$ entries per leaf (following [pypolyagamma's tree constructor](https://github.com/slinderman/pypolyagamma/blob/0003d1be823972505427c1532adb8c71f5192e99/pypolyagamma/binary_trees.py#L29-L43) and [branch probabilities](https://github.com/slinderman/pypolyagamma/blob/0003d1be823972505427c1532adb8c71f5192e99/pypolyagamma/distributions.py#L356-L425), odd splits place the smaller subtree on the left).

**Tree Pair Potential and Unified D08/D09 Rules.** Because $\log\sigma(s\psi) \ge \frac{1}{2}s\psi - \log(2\cosh(c/2)) - \frac{1}{2}w(c)(\psi^2 - c^2)$ for every tilt $c \ge 0$, evaluating at $c = \xi_{ig} = \sqrt{\mu_{ig}^2 + R_{ig}^\top S R_{ig}}$ with $w_{ig} = \frac{\tanh(\xi_{ig}/2)}{2\xi_{ig}}$ yields the bounded pair potential:

$$L_{ij} = \sum_{g \in P(j)} \!\left[\frac{1}{2}s_{jg}\mu_{ig} - \log\!\big(2\cosh(\xi_{ig}/2)\big)\right] \le \mathbb{E}_{q(x)}\big[\log p(j \mid i, x)\big]$$

(Row-normalizing $\exp(L_{ij})$ is forbidden as it alters both messages and the variational bound.) Let $\rho_{ij}$ denote either the native [D09](D09-structured-categorical-recurrence.md) structured pair belief $\rho_{ij} = \exp(l_i + L_{ij} + d_j - \log Z)$ (with sum-product messages $\log m_{\mathrm{out}}(j) = \mathrm{logsumexp}_i(l_i + L_{ij})$ and $\log m_{\mathrm{in}}(i) = \mathrm{logsumexp}_j(L_{ij} + d_j)$) or the D08 product $\rho_{ij} = \alpha_i \beta_j$. Gate exposure $B_{ig} = \sum_j \rho_{ij} b_{jg}$ and signed successes $C_{ig} = \frac{1}{2}\sum_j \rho_{ij} s_{jg}$ drive all continuous, learning, and energy formulas uniformly:

$$\Lambda_x = \sum_{i,g} B_{ig} w_{ig} R_{ig} R_{ig}^\top, \qquad \eta_x = \sum_{i,g}\big(C_{ig} - B_{ig} w_{ig} r_{ig}\big) R_{ig}, \qquad \Delta\eta_{ig} = C_{ig} h, \qquad \Delta\Lambda_{ig} = B_{ig} w_{ig} M$$

$$F_{\mathrm{node}} = -\sum_{i,j} \rho_{ij} L_{ij} - H(\rho) - H\big[\mathcal{N}(m, S)\big]$$

(Tied parameter owners pool $(\Delta\eta, \Delta\Lambda)$ across occurrences before adding the prior once; internal tree gates and eliminated PG auxiliaries add no graph edge entropies.)

## Scope & Executable Anchors

- **Numerical & Complexity Contract:** Plans store $O(P K^2 d)$ parameters and execute in $O(P K^2 d^2)$ per sweep with zero $K^3$ or source-by-destination-by-gate tensors. Exact categorical log-zeros remain masked ($0\log 0 = 0$); $\bar{\omega}(\xi)$ uses a dtype-scaled Taylor series near $\xi = 0$; vacuous Gaussian drives are neutral solely during initial transient flooding and diverge if unresolved or indefinite at termination. P-substitution, max-product, and GFE semantics on recurrence trees are unsupported.
- **Executable Tests:**
  - `tests/test_recurrence_link.py` (`test_rule_matches_independent_numpy_coordinates`, `test_jj_expected_log_is_a_lower_bound`, `test_engine_tracks_dense_quadrature_and_upper_bounds_evidence`, `test_exact_zero_support_is_preserved`, `test_vacuous_and_improper_drive_are_loud_after_transient_flooding`, `test_float32_k32_d16_converges_without_cubic_plan_storage`, `test_engine_weight_stats_match_independent_soft_belief_algebra`) and `tests/test_conj.py` (`PGWeights`).
  - `tests/tree_recurrence_oracle.py`, `tests/test_tree_recurrence.py`, `tests/test_tree_recurrence_runtime.py`, and `tests/test_tree_recurrence_posterior.py` verify all tree topologies/permutations for $K \in \{2, 3, 4\}$, `pypolyagamma` 5-leaf parity $(0.24, 0.56, 0.12, 0.016, 0.064)$, balanced $K = 32, d = 16$ scaling, and fixed-drive exactness vs. uncertain-drive variational gaps.
- **References:** Polson, Scott & Windle (2013); Linderman, Johnson & Adams (2015); Durante & Rigon (2019).
