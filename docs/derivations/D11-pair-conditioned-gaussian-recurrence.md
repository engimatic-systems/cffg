[← Back to Derivations Index](README.md)

# D11 — Pair-Conditioned Gaussian Recurrence Regions

| Field | Summary |
|---|---|
| **Status** | **Research / Negative Result** (unregistered prototype; `D9` remains shipped runtime) |
| **Target Factor / Surface** | `cffg.experiments.regime_pair` (candidate expectation-consistent replacement for `recurrence_link`) |
| **Objective / Bound Contract** | Pointwise Jaakkola–Jordan upper bound on moment-matched EC objective ($F_{\mathrm{EC}}^{\mathrm{JJ}} \ge F_{\mathrm{EC}}^{\mathrm{literal}}$); no global bound on $-\log Z$ |
| **Code & Test Anchors** | `cffg.experiments.regime_pair`, `tests/regime_trajectory_reference.py`, `tests/test_regime_pair_derivation.py`, `tests/test_recurrence_gate_owners.py` |

## Plain-English Intuition

In recurrent switching models, `D9` tracks pairwise categorical transition responsibilities $\rho_{t,ij} = q(z_t = i, z_{t+1} = j)$ while keeping a single unconditional Gaussian belief $q(x_t)$ over the continuous drive. Whenever two equally likely source regimes prefer opposite regions of continuous state space — say $+a$ and $-a$ — the unconditional state mean collapses to zero. Multiplying each regime pair's responsibility by that zero mean erases both source-specific learning signals.

Can we repair this loss purely *inside* the recurrence factor without changing the rest of the factor graph? This derivation tests the smallest factor-local candidate: an expectation-consistent (EC) recurrence region ([Part I §5.4, Eq. 31](https://biaslab.github.io/pdf/arxiv/2306.08014.pdf); [Opper & Winther, 2005](https://www.jmlr.org/papers/volume6/opper05a/opper05a.pdf)) that maintains a distinct Gaussian $\mathcal{N}(x_t; m_{t,ij}, S_{t,ij})$ for every source–destination pair $(i, j)$ internally, while matching collapsed first and second moments $(\mu, V)$ on its ordinary Gaussian port and marginal probabilities on its categorical ports.

Although this local region has closed-form stationary equations and captures state–regime correlations generated *by its own recurrence weights*, a decisive swapped-prior counterexample proves that **ordinary singleton boundaries choke off externally inferred source–state associations**. Two models whose priors associate opposite state means with the two source regimes present identical uniform categorical cavities and identical $(0, 5)$ Gaussian moments to the recurrence port, forcing any factor-local rule to output zero conditional means for both. Because repairing source-conditioned learning requires carrying regime-indexed continuous moments across factor boundaries, this local candidate was rejected for production in favor of the hybrid separator analysis in [D12](D12-hybrid-separators.md).

## Formal Derivation & Update Rules

### 1. Missing Cross-Moments in D9 and Candidate Scope

Consider $T$ time slices ($T - 1$ transitions), $K$ discrete regimes, drive $x_t \in \mathbb{R}^d$, augmented feature $h_t = [x_t^\top, 1]^\top$, and installed stick-breaking parameters $\theta_{il} = [R_{il}^\top, r_{il}]^\top$ for sticks $l \in \{0, \dots, K - 2\}$. With at-risk indicator $b_{jl} = \mathbf{1}(j \ge l)$ and signed outcome $k_{jl} = \mathbf{1}(j = l) - \tfrac{1}{2}b_{jl}$, Pólya-Gamma weight learning requires the joint cross-moments

$$
A_{t,il} = \sum_{j=0}^{K-1} k_{jl}\,\mathbb{E}\!\left[\mathbf{1}(z_t = i, z_{t+1} = j)\,h_t\right], \qquad
B_{t,il} = \omega_{t,il} \sum_{j=0}^{K-1} b_{jl}\,\mathbb{E}\!\left[\mathbf{1}(z_t = i, z_{t+1} = j)\,h_t h_t^\top\right].
$$

`D9` factors these expectations into $\rho_{t,ij}\mathbb{E}_{q_G}[h_t]$ and $\rho_{t,ij}\mathbb{E}_{q_G}[h_t h_t^\top]$, setting both $\operatorname{Cov}(\mathbf{1}_{ij}, h_t)$ and $\operatorname{Cov}(\mathbf{1}_{ij}, h_t h_t^\top)$ to zero.

> [!NOTE]
> **Shared gate-owner accumulation in shipped D8/D9 (`tests/test_recurrence_gate_owners.py`).** Under `D9`'s factorized moment $M_t = \mathbb{E}_{q_G}[h_t h_t^\top]$, exposure $E_{t,il}$, signed count $\kappa_{t,il}$, and expected PG auxiliary $\bar{\omega}_{t,il}$, a serialized owner map $o(i, l) = u$ sums natural parameters across tied source/gate slots once per trial into each owner's prior:
> $$\eta_u = \eta_{\mathrm{prior},u} + \sum_t \sum_{(i,l):\,o(i,l)=u} \kappa_{t,il}\,\mathbb{E}_t[h_t], \qquad \Lambda_u = \Lambda_{\mathrm{prior},u} + \sum_t \sum_{(i,l):\,o(i,l)=u} E_{t,il}\bar{\omega}_{t,il}\,M_t.$$
> When $o(i, l) = l$ depends only on the gate, summing over source regimes recovers the exact gate-wise conditional of a source-free decision list (`InputOnlyHMMTransitions` at `recurrent-slds` `383ddac2` / `pypolyagamma` 1.2.2 `0003d1be`).

To restore pair-conditioned cross-moments locally, equip each recurrence factor with the hybrid region density

$$
b_t(i, j, x) = \rho_{t,ij}\,\mathcal{N}(x; m_{t,ij}, S_{t,ij}), \qquad \rho_{t,ij} \ge 0, \quad \sum_{i,j} \rho_{t,ij} = 1, \quad S_{t,ij} \succ 0 \text{ on active pairs},
$$

with derived moments $h_{ij} = [m_{ij}^\top, 1]^\top$ and $M_{ij} = \begin{bmatrix} S_{ij} + m_{ij}m_{ij}^\top & m_{ij} \\ m_{ij}^\top & 1 \end{bmatrix}$, and one tied Jaakkola–Jordan (JJ) auxiliary $\xi_{il} = c_{il}^2 \ge 0$ per source and stick. Edge beliefs $\gamma_L(i) = \sum_j \rho_{ij}$, $\gamma_R(j) = \sum_i \rho_{ij}$, and $q_x(x) = \mathcal{N}(x; \mu, V)$ satisfy the expectation-consistency constraints

$$
\mu = \sum_{i,j} \rho_{ij} m_{ij}, \qquad V + \mu\mu^\top = \sum_{i,j} \rho_{ij}\left(S_{ij} + m_{ij}m_{ij}^\top\right).
$$

| Candidate Region Scope | Structural Property | Verdict |
|---|---|---|
| `D9` pair $\rho_{ij} \times$ unconditional $q(x)$ | Zeroes out both $\operatorname{Cov}(\mathbf{1}_{ij}, x)$ and $\operatorname{Cov}(\mathbf{1}_{ij}, xx^\top)$ | Shipped baseline; loses state–pair covariance |
| Source-only $q(x \mid i, j) = q(x \mid i)$ | Cannot separate accepting vs. rejecting drive positions when source $i$ is clamped | Insufficient even locally |
| **Pair-conditioned $\rho_{ij}\mathcal{N}(m_{ij}, S_{ij})$** | Minimal factor-local scope with unrestricted conditional moments | **Tested here; fails singleton-port twins (§5)** |
| Per-destination auxiliaries $c_{ijl}$ | Tightens JJ slightly at $O(K^3)$ auxiliary inventory without adding cross-moments | Unnecessary |
| Hybrid separator $(z_t, x_t)$ | Transmits $(\pi_i, \mu_i, V_i)$ across factor boundaries | Required fix; derived in [D12](D12-hybrid-separators.md) |
| Whole-trajectory dense mixture | $O(K^T)$ paths or $O(T^2 d^2)$ dense trajectory covariance | Violates polynomial horizon scaling |

### 2. Jaakkola–Jordan Quadratic Tilt and EC Free-Energy Ledger

For stick logit $\psi_{il}(x) = R_{il}^\top x + r_{il}$ and JJ slope $w_{il} = \frac{\tanh(c_{il}/2)}{2 c_{il}}$ (with $w(0) = \tfrac{1}{4}$), the quadratic lower bound on the log stick-breaking factor is

$$
L_{il}(x) = \log\!\left(2\cosh\tfrac{c_{il}}{2}\right) + \tfrac{1}{2}w_{il}\left(\psi_{il}(x)^2 - c_{il}^2\right),
$$

$$
\log f_t^{\mathrm{JJ}}(i, j, x) = \sum_{l=0}^{K-2} \left[k_{jl}\psi_{il}(x) - b_{jl}L_{il}(x)\right] = a_{ij} + (h_{ij}^{\mathrm{nat}})^\top x - \tfrac{1}{2}x^\top P_{ij} x,
$$

with explicit natural coefficients

$$
P_{ij} = \sum_{l=0}^{K-2} b_{jl} w_{il} R_{il} R_{il}^\top, \qquad
h_{ij}^{\mathrm{nat}} = \sum_{l=0}^{K-2} (k_{jl} - b_{jl} w_{il} r_{il}) R_{il},
$$

$$
a_{ij} = \sum_{l=0}^{K-2} \left\{ k_{jl} r_{il} - b_{jl}\left[\log\!\left(2\cosh\tfrac{c_{il}}{2}\right) + \tfrac{1}{2}w_{il}(r_{il}^2 - c_{il}^2)\right] \right\}.
$$

With Gaussian differential entropy $G(S) = \tfrac{d}{2}(1 + \log 2\pi) + \tfrac{1}{2}\log\det S$, the recurrence region entropy and local node free energy are

$$
H(b_t) = H(\rho_t) + \sum_{i,j} \rho_{t,ij} G(S_{t,ij}), \qquad
F_t = -H(b_t) - \sum_{i,j} \rho_{t,ij}\left[a_{ij} + (h_{ij}^{\mathrm{nat}})^\top m_{ij} - \tfrac{1}{2}\operatorname{tr}\!\left(P_{ij}(S_{ij} + m_{ij}m_{ij}^\top)\right)\right].
$$

Across a graph with variable incidences $d_v$ (so Forney internal edges have $d_v = 2$ and dangling edges $d_v = 1$), the global EC-JJ objective is

$$
F_{\mathrm{EC}}^{\mathrm{JJ}} = \sum_f \left\{ -H(b_f) - \mathbb{E}_{b_f}[\log f_f^{\mathrm{JJ}}] \right\} + \sum_v (d_v - 1) H(q_v).
$$

At any matched feasible beliefs and auxiliaries, $F_{\mathrm{EC}}^{\mathrm{JJ}} - F_{\mathrm{EC}}^{\mathrm{literal}} = \sum_t \mathbb{E}_{b_t}[\log f_t - \log f_t^{\mathrm{JJ}}] \ge 0$ (and likewise between infima). For an isolated node facing categorical log-cavities $\lambda_L, \lambda_R$ and Gaussian cavity $\log m_c(x) = \eta_c^\top x - \tfrac{1}{2}x^\top J_c x$, minimizing $F_{\mathrm{local}} = F_t - \mathbb{E}_b[\lambda_L(i) + \lambda_R(j) + \log m_c(x)]$ at fixed $c$ achieves $-\log Z_{\mathrm{JJ}} \ge -\log Z_{\mathrm{literal}}$. On general coupled graphs, moment consistency does not define a global joint density, so $F_{\mathrm{EC}}$ carries no guaranteed inequality direction against true $-\log Z$.

### 3. Stationary Coordinates, Signed Quotient Messages, and Residuals

Holding cavities and $c_{il}$ fixed, each active pair's tilted precision $J_{ij} = J_c + P_{ij} \succ 0$ and linear parameter $\eta_{ij} = \eta_c + h_{ij}^{\mathrm{nat}}$ yield $S_{ij} = J_{ij}^{-1}$, $m_{ij} = S_{ij}\eta_{ij}$, and integrated log-mass

$$
\log I_{ij} = a_{ij} + \tfrac{d}{2}\log(2\pi) - \tfrac{1}{2}\log\det J_{ij} + \tfrac{1}{2}\eta_{ij}^\top m_{ij},
$$

$$
\log \rho_{ij} = \lambda_L(i) + \lambda_R(j) + \log I_{ij} - \log Z, \qquad
\log Z = \operatorname{logsumexp}_{i,j}\!\left[\lambda_L(i) + \lambda_R(j) + \log I_{ij}\right].
$$

Differentiating in $\xi_{il} = c_{il}^2 \ge 0$ (rather than $c_{il}$, which introduces a spurious derivative zero at $c_{il} = 0$ since $\frac{\partial F}{\partial \xi_{il}} = \frac{e_{il}}{2}\frac{dw}{d\xi}\big(\mathbb{E}[\psi_{il}^2 \mid \text{at risk}] - \xi_{il}\big)$ with $\left.\frac{dw}{d\xi}\right|_0 = -\frac{1}{48}$) gives the exact auxiliary update

$$
e_{il} = \sum_{j=0}^{K-1} b_{jl}\rho_{ij}, \qquad
\xi_{il} = \frac{1}{e_{il}} \sum_{j=0}^{K-1} b_{jl}\rho_{ij}\,\theta_{il}^\top M_{ij}\theta_{il}, \qquad
c_{il} = \sqrt{\xi_{il}},
$$

with $\xi_{il} = 0$ whenever $e_{il} = 0$. Using the collapsed moments $(\mu, V)$ from $b_t$, the outgoing messages are

$$
\log m_{\to L}(i) = \operatorname{logsumexp}_j[\lambda_R(j) + \log I_{ij}] + C_L, \qquad
\log m_{\to R}(j) = \operatorname{logsumexp}_i[\lambda_L(i) + \log I_{ij}] + C_R,
$$

$$
J_{\to x} = V^{-1} - J_c, \qquad \eta_{\to x} = V^{-1}\mu - \eta_c.
$$

**Signed Gaussian quotient.** Because multimodal mixture spread increases $V$ beyond individual component variances, $J_{\to x}$ can be strictly negative and must never be clamped. With unit cavity $\mathcal{N}(0, 1)$, equal source weights, observed $j = 0$, and logits $4x - 4$ and $-4x - 4$, the converged pair moments are $m_{i0} \approx \pm 1.25954$, $S_{i0} \approx 0.25954$, collapsed variance $V \approx 1.84599$, and required outgoing precision $J_{\to x} \approx -0.45828$.

Letting $\theta_{fv}$ denote directed natural messages, $\chi_{fv} = \sum_{g \ne f}\theta_{gv}$, and $\operatorname{nat}(q_v) = \sum_f \theta_{fv}$, the complete gauge-reduced graph stationarity system is

$$
R_{fv} = \mathbb{E}_{b_f}[\phi_v] - \mathbb{E}_{q_v}[\phi_v] = 0, \qquad
R_{il} = \xi_{il} - \frac{1}{e_{il}}\sum_j b_{jl}\rho_{ij}\,\theta_{il}^\top M_{ij}\theta_{il} = 0,
$$

for sufficient statistics $\phi_v = \mathbf{1}_i$ (dropping one active category per simplex) on categorical ports and $\phi_v = (x, \operatorname{vech}(xx^\top))$ on Gaussian ports.

### 4. Switching-Gaussian EC Companion vs. D3 Collapse-First

Shipped `D3` collapses outgoing Gaussian mixtures *before* multiplying by the receiving Gaussian cavity, leaving a nonzero EC moment residual (for example, prior $0.5\mathcal{N}(-2, 1) + 0.5\mathcal{N}(2, 1)$ facing $\mathcal{N}(0, 1)$ yields variance $5/6$ under collapse-first messaging vs. $3/2$ under full tilted EC $0.5\mathcal{N}(-1, 1/2) + 0.5\mathcal{N}(1, 1/2)$, whose quotient precision is $-1/3$). A consistent EC companion over full tilted blocks $b(s, y, x) = \rho_s\mathcal{N}([y; x]; m_s, S_s)$ projects each Gaussian role $v$ *after* tilting:

$$
\mu_v = \sum_s \rho_s m_{s,v}, \quad
V_v = \sum_s \rho_s\left[S_{s,vv} + (m_{s,v} - \mu_v)(m_{s,v} - \mu_v)^\top\right], \quad
J_{\to v} = V_v^{-1} - J_{\mathrm{cav},v}, \quad
\eta_{\to v} = V_v^{-1}\mu_v - \eta_{\mathrm{cav},v}.
$$

Even with this companion installed, however, singleton ports still fail the external association test below.

### 5. Decisive Singleton-Boundary Counterexample

Consider two source regimes with prior $p(i) = \tfrac{1}{2}$, $p(x \mid i) = \mathcal{N}(a_i, 1)$ for $a = (2, -2)$, observed destination $j = 0$, and zero recurrence weights $R = r = 0$ (making JJ exact at $c = 0$). Exact joint integration yields

$$
\rho_{i0} = \tfrac{1}{2}, \qquad \mathbb{E}[x] = 0, \qquad \mathbb{E}[x^2] = 5, \qquad
\mathbb{E}[\mathbf{1}(i=0, j=0)x] = +1, \qquad \mathbb{E}[\mathbf{1}(i=1, j=0)x] = -1, \qquad
\Delta\eta_{\mathrm{weight}} = \left(+\tfrac{1}{2},\; -\tfrac{1}{2}\right).
$$

Now swap the prior means to $a' = (-2, 2)$. Both singleton cavities entering the recurrence factor remain **bit-for-bit identical** — uniform source mass $(1/2, 1/2)$ and marginal Gaussian moments $(\mu = 0, \mathbb{E}[x^2] = 5)$ — while the true source-conditioned moments $\mathbb{E}[\mathbf{1}_{i0} x]$ and learning increments $\Delta\eta_{\mathrm{weight}}$ flip sign. Receiving identical inputs, our local rule returns $m_{i0} = 0$ with zero local residual for both twins. Swapping source-dependent variances produces the analogous second-moment erasure. Therefore, **no factor-local function of separate categorical and Gaussian cavities can recover externally coupled source–state moments**.

## Scope & Executable Anchors

- **Complexity & storage:** Prefix/suffix accumulation of $(a_{ij}, h_{ij}^{\mathrm{nat}}, P_{ij})$ and stick moments costs $O(K^2 d^2)$ with no $K \times K \times (K-1)$ tensor; $K^2$ dense Cholesky solves cost $O(K^2 d^3)$ per region. Across $T - 1$ transitions, persistent storage is $O(T K^2 d^2)$ and transient streamed workspace is $O(K^2 d^2)$.
- **Numerical & hostile-input guards ($\epsilon = \operatorname{finfo}(\text{dtype}).\mathrm{eps}$):**
  - *Sparse categorical support:* restrict updates to the active face; fix off-face log messages to $-\infty$ without $-\infty - (-\infty)$; rebuild active coordinates if support expands; error on empty support.
  - *Spectral resolution & signed cavities:* accept vacuous/signed Gaussian cavities iff every active tilted $J_{ij}$ and projected $V^{-1}$ has $\lambda_{\min} > 32 d \epsilon \max|\lambda|$ (no ridges or absolute floors).
  - *Small-$c$ roundoff:* evaluate $w(c) = \tfrac{1}{4} - c^2/48$ for $c < \sqrt{\epsilon}$; clip only negative quadratic roundoff within $32\epsilon$ of summed absolute quadratic terms.
  - *Reductions to `D9`:* exact when drive $x$ is clamped with $c_{il} = |\psi_{il}(x)|$, and locally equal to `D9` when $R_{il} = 0$ (though identical nonzero rows $R_{il} = R_l \ne 0$ retain destination–drive coupling and do *not* reduce to `D9`).
- **Executable verification:**
  - `tests/regime_trajectory_reference.py` — zero-CFFG-import float64 oracle using exhaustive $K=2, d=1, 2 \le T \le 6$ path enumeration, dense Gaussian completion, and adaptive quadrature (`2e-11` tolerance).
  - `tests/test_regime_pair_derivation.py` — verifies local messages/moments/energy against quadrature, $T=5$ chain objective against path enumeration, $\xi$-stationarity gradients, signed quotients, EC vs. `D3` collapse mismatch, $T=100, K=8, d=10$ float32/float64 scaling, and both swapped-mean and swapped-variance singleton-boundary counterexamples.
  - `tests/test_recurrence_gate_owners.py` — verifies tied gate-owner natural-parameter accumulation against enumerated branches and `pypolyagamma` 1.2.2 decision-list conditionals.
