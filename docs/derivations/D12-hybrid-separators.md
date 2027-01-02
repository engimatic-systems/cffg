[← Back to Derivations Index](README.md)

# D12 — Hybrid Regime/State Separators

| Field | Summary |
|---|---|
| **Status** | **Standalone kernel** (`hybrid-regime-ec-v1`). Ordinary recurrence uses D9. |
| **Target Factor / Surface** | [`vm.separator.solve_hybrid`](../architecture/arenas-and-hybrid.md#hybrid-separator-kernel) (coupled recurrence and switching affine dynamics) |
| **Objective / Bound Contract** | Expectation-consistent (EC) objective over regime-indexed Gaussian separators ($F_{\mathrm{EC}}^{\mathrm{JJ}} \ge F_{\mathrm{EC}}^{\mathrm{literal}}$; no global bound on $-\log Z$) |
| **Code & Test Anchors** | `kernels/hybrid_chain.py`, `kernels/hybrid_separator.py`, `tests/test_hybrid_chain.py`, `tests/oracles/hybrid_separator.py`, `tests/hybrid_separator_reference.py`, `tests/test_hybrid_separator_derivation.py` |

## Plain-English Intuition

[D11](D11-pair-conditioned-gaussian-recurrence.md) proved that splitting a factor boundary into one categorical message $q(z_t)$ and one unconditional Gaussian message $q(x_t)$ erases external correlations between discrete regimes and continuous positions. To transmit those correlations without materializing $K^T$ discrete histories or $Td \times Td$ dense trajectory covariances, `D12` enlarges the boundary into a **hybrid separator** $Y_t = (z_t, x_t)$ carrying a probability, mean, and covariance $(\pi_i, \mu_i, V_i)$ *for each active regime* $i$.

Across this hybrid boundary, `D11`'s swapped-prior twins immediately separate: source regime $0$ carries mean $+2$ while source regime $1$ carries mean $-2$ (and vice versa under reflection), delivering opposite signed moments to the recurrence learner. Moreover, when switching dynamics depend only on the destination regime $z_{t+1} = j$, the intermediate dynamics cluster can be eliminated analytically into a single $2d$-dimensional pair-Gaussian transition block without introducing any additional approximation.

Crucially, `D12` also pins the exact mathematical boundary of regime-indexed EC separators. Merging distinct multi-step histories that end in the same current regime $z_t = i$ into a single Gaussian $\mathcal{N}(x_t; \mu_i, V_i)$ discards higher-order mixture structure within that regime. A zero-logit reflected-mixture counterexample (§4) demonstrates that even when the Jaakkola–Jordan bound is exact and every EC stationarity residual is identically zero, collapsing within-regime history mixtures can still flip the sign of downstream bias updates. `hybrid-regime-ec-v1` is therefore qualified as a well-posed, polynomial-cost EC approximation ([Part I §5.4](https://biaslab.github.io/pdf/arxiv/2306.08014.pdf); [Opper & Winther, 2005](https://www.jmlr.org/papers/volume6/opper05a/opper05a.pdf)) rather than exact temporal inference.

## Formal Derivation & Update Rules

### 1. Alternating Cluster Chain and Exact Grouped Elimination

For $Y_t = (z_t, x_t)$ with $z_t \in \{0, \dots, K-1\}$, $x_t \in \mathbb{R}^d$, and destination-selected affine Gaussian dynamics $D_t(j, x, y) = \mathcal{N}(y; A_{tj} x + b_{tj}, Q_{tj})$ ($W_j = Q_j^{-1} \succ 0$), the minimal running-intersection cluster chain is

$$
Y_t = (i, x) \;\text{---}\; R_t(i, j, x) \;\text{---}\; H_t = (j, x) \;\text{---}\; D_t(j, x, y) \;\text{---}\; Y_{t+1} = (j, y).
$$

Attaching separate $R_t$ and $D_t$ regions directly to $Y_t$ and $Y_{t+1}$ without $H_t$ would create a four-cycle and alter the entropy ledger. Here $R_t$ holds $\rho_{ij}\mathcal{N}(x; m_{ij}, S_{ij})$, $D_t$ holds $\pi_j\mathcal{N}([x; y]; m_j, S_j)$, and separators $H_t, Y_t$ hold $\pi_i\mathcal{N}(x; \mu_i, V_i)$ ($V_i \succ 0$ on active labels), matching sufficient statistics $\phi = (\mathbf{1}_i,\; \mathbf{1}_i x,\; \mathbf{1}_i\operatorname{vech}(xx^\top))$ at every incidence.

Analytically eliminating $H_t$ and $D_t$ yields the grouped transition region over $u = [x^\top, y^\top]^\top \in \mathbb{R}^{2d}$:

$$
b_t(i, j, u) = \rho_{t,ij}\,\mathcal{N}(u; m_{t,ij}, S_{t,ij}), \qquad
\log\left(f_t^{\mathrm{JJ}}(i,j,x)\,D_t(j,x,y)\right) = \kappa_{ij} + g_{ij}^\top u - \tfrac{1}{2}u^\top B_{ij} u,
$$

where, using `D11`'s JJ coefficients $(a_{ij}, h_{ij}^{\mathrm{nat}}, P_{ij})$,

$$
B_{ij} = \begin{bmatrix} P_{ij} + A_j^\top W_j A_j & -A_j^\top W_j \\ -W_j A_j & W_j \end{bmatrix}, \qquad
g_{ij} = \begin{bmatrix} h_{ij}^{\mathrm{nat}} - A_j^\top W_j b_j \\ W_j b_j \end{bmatrix},
$$

$$
\kappa_{ij} = a_{ij} - \tfrac{1}{2}\left(b_j^\top W_j b_j + \log\det Q_j + d\log(2\pi)\right).
$$

Adding incoming left and right hybrid cavities $(a_{L,i}, \eta_{L,i}, J_{L,i})$ and $(a_{R,j}, \eta_{R,j}, J_{R,j})$ to the diagonal blocks of $B_{ij}$ and subvectors of $g_{ij}$ forms $(J_{ij}, \eta_{ij})$ with $S_{ij} = J_{ij}^{-1}$, $m_{ij} = S_{ij}\eta_{ij}$, and pair log-mass $\kappa_{ij} + a_{L,i} + a_{R,j} + d\log(2\pi) - \tfrac{1}{2}\log\det J_{ij} + \tfrac{1}{2}\eta_{ij}^\top m_{ij}$, normalized over active pairs via $\operatorname{logsumexp}$.

**Exactness of grouped elimination.** For a held right cavity $(a_{R,j}, \eta_{R,j}, J_{R,j})$, define $C_j = (W_j + J_{R,j})^{-1}$, $L_j = C_j W_j A_j$, and $d_j = C_j(W_j b_j + \eta_{R,j})$. Then $b(y \mid x, i, j) = \mathcal{N}(y; L_j x + d_j, C_j)$ is independent of source $i$. Projecting the $x$-mixture conditional on $j$ at $H_t$ preserves all affine joint moments through $D_t$ and satisfies

$$
H(b_D) - H(q_H) = \sum_{j=0}^{K-1} \pi_j G(C_j) = H(b_{\mathrm{group}}) - H(b_R) \implies F_R + F_D + H(q_H) = F_{\mathrm{group}}.
$$

Stationary beliefs, auxiliaries, learning moments, endpoint messages, and energies are identical between the alternating chain and the grouped region (specific to destination-selected channels; source- or pair-selected dynamics require distinct scopes).

### 2. Constrained EC Objective, Natural Gauges, and Stationarity

With hybrid unary potentials $s_t(i, x)$ counted once and $d_t$ transition regions incident to separator $Y_t$, the global objective is

$$
F_{\mathrm{EC}}^{\mathrm{JJ}} = \sum_t \left[-H(b_t) - \mathbb{E}_{b_t}\log(f_t^{\mathrm{JJ}} D_t)\right] + \sum_t (d_t - 1) H(q_t) - \sum_t \mathbb{E}_{q_t}[\log s_t],
$$

using labeled mixture entropies $H(b) = H(\rho) + \sum_{i,j}\rho_{ij}G(S_{ij})$ and $H(q) = H(\pi) + \sum_i \pi_i G(V_i)$ (so interior chain separators with $d_t = 2$ contribute $+H(q_t)$ and endpoints with $d_t = 1$ contribute $0$). Pointwise JJ dominance ensures $F_{\mathrm{EC}}^{\mathrm{JJ}} - F_{\mathrm{EC}}^{\mathrm{literal}} = \sum_t \mathbb{E}_{b_t}[\log f_t - \log f_t^{\mathrm{JJ}}] \ge 0$.

A hybrid message or belief $a_i + \eta_i^\top x - \tfrac{1}{2}x^\top J_i x$ representing $\pi_i\mathcal{N}(x; \mu_i, V_i)$ has natural coordinates

$$
J_i = V_i^{-1}, \qquad \eta_i = J_i \mu_i, \qquad
a_i = \log \pi_i - \tfrac{1}{2}\log\det V_i - \tfrac{d}{2}\log(2\pi) - \tfrac{1}{2}\mu_i^\top J_i \mu_i.
$$

Only a **common** scalar shift across all active $a_i$ is gauge (fixed by setting one active $a_{i_0} = 0$ per directed message); dropping per-regime Gaussian normalizers alters $\pi_i$. Letting $\theta_{fv}$ be the outgoing message from region $f$ to separator $v$, $\chi_{fv} = s_v + \sum_{g \ne f}\theta_{gv}$, and $\operatorname{nat}(q_v) = s_v + \sum_g \theta_{gv}$, stationarity requires

$$
R_{fv} = \mathbb{E}_{b_f}[\phi_v] - \mathbb{E}_{q_v}[\phi_v] = 0 \iff \theta_{fv} = \operatorname{nat}(\operatorname{Proj}_v b_f) - \chi_{fv},
$$

$$
R_\xi = \xi_{t,il} - \frac{1}{e_{t,il}}\sum_{j=0}^{K-1} b_{jl}\rho_{t,ij}\,\theta_{il}^\top M_{t,ij}\theta_{il} = 0, \qquad e_{t,il} = \sum_{j=0}^{K-1} b_{jl}\rho_{t,ij},
$$

where $\operatorname{Proj}_v$ includes the between-pair mean covariance at fixed endpoint regime, $M_{t,ij} = \mathbb{E}_{b_t}[h h^\top \mid i, j]$ uses the source $x$-block of $b_t$, and $\xi_{t,il} = 0$ when $e_{t,il} = 0$ (checked via $\xi$-derivative KKT as in `D11`). Individual message precisions $J_i$ may be signed and are never clamped.

For held auxiliaries, the chain dual diagnostic

$$
\Phi = -\sum_t \log Z_{b_t} + \sum_{t \in \text{interior}} \log Z_{q_t}
$$

equals $F_{\mathrm{EC}}^{\mathrm{JJ}}$ at stationarity, and its gradient with respect to directed natural message coordinates equals the separator-minus-region moment residual (with factor $-\tfrac{1}{2}$ on diagonal entries of $J_i$ and $-1$ on independent off-diagonal entries).

### 3. Identity Adapters to Ordinary Exterior Ports

Live ordinary categorical or Gaussian neighbors connect to $Y = (i, x)$ via an explicit zero-energy **identity adapter** region $a(i, x)$ on equality support $u = x$ or $v = i$, owning entropy $-H(a)$:
- **Gaussian port ($u = x$):** Tilt $a(i, x) \propto m_Y(i, x)\,m_u(x)$. The adapter broadcasts $m_u(x)$ across all regimes toward $Y$, and sends $\operatorname{nat}(\operatorname{Proj}_G a) - \operatorname{nat}(m_u)$ toward $u$ (projecting the *full* tilt before quotienting, producing the exact $-1/3$ signed precision on `D11`'s $\mathcal{N}(\pm 2, 1)$ mixture test).
- **Categorical port ($v = i$):** Tilt $a(i, x) \propto m_Y(i, x)\,m_v(i)$, sending $\log\int a(i, x)\,dx - \log m_v(i)$ to $v$ and broadcasting $\log m_v(i)$ to $Y$.

With $n$ hybrid neighbors and $m$ ordinary neighbors, the adapter's $-H(a)$ cancels the extra $+H(q_Y)$ incidence at consistency, leaving $(n - 1)H(q_Y) + m H(q_u)$ without double-counting nested $z, x, Y$ entropies. Any external factor that *couples* $z_t$ and $x_t$ must attach via a hybrid port (splitting both legs into singleton adapters recreates `D11`'s erasure and is rejected).

### 4. Reflected-Mixture Temporal Counterexample

Consider two adjacent reduced temporal factors with identically zero recurrence logits (so JJ is exact at $c = 0$):

$$
f_L(h, i, x) = \tfrac{1}{2}\,p_h\,\mathcal{N}(x; a_h, 1), \qquad
f_R(i, j, x) = \tfrac{1}{2}\,\mathcal{N}(x; b_j, \tfrac{1}{2}),
$$

with $a = (2, -1)$, $p_0 = \frac{e}{e + 2e^{1/4}}$, $p_1 = 1 - p_0$, and $b = \tfrac{1}{\sqrt{2}}(1, -1)$ (realizable by a hidden ancestor regime $h$ generating $x \sim \mathcal{N}(a_h, 1)$, followed by variance-$1/4$ Gaussian dynamics and a variance-$1/4$ destination-conditioned observation).

At the stationary hybrid separator $q(i, x) = \tfrac{1}{2}\mathcal{N}(x; 0, 1)$, the right-to-left message precision is $1$ and the left-to-right message precision is $0$. The left tilt is a two-component mixture $\tfrac{1}{3}\mathcal{N}(1, \tfrac{1}{2}) + \tfrac{2}{3}\mathcal{N}(-\tfrac{1}{2}, \tfrac{1}{2})$ with mean $0$ and variance $1$; the right tilt is $\tfrac{1}{2}\mathcal{N}(\tfrac{1}{\sqrt{2}}, \tfrac{1}{2}) + \tfrac{1}{2}\mathcal{N}(-\tfrac{1}{\sqrt{2}}, \tfrac{1}{2})$, also with mean $0$ and variance $1$. Every hybrid EC residual is **identically zero**, and reflecting $a \mapsto -a$ leaves every EC message and belief unchanged. Exact integration of the four mixture products $f_L \cdot f_R$, however, shifts both marginals and learning updates:

| Quantity | Original Exact ($a$) | Reflected Exact ($-a$) | Hybrid EC (Both) |
|---|---:|---:|---:|
| $\mathbb{E}[x]$ | $-0.010630665$ | $+0.010630665$ | $0$ |
| $P(j = 0)$ | $0.480735496$ | $0.519264504$ | $0.5$ |
| $\mathbb{E}[x^2]$ | $1.029089989$ | $1.029089989$ | $1$ |
| Per-source learning slope $A$ | $0.183824595$ | $0.183824595$ | $0.176776695$ |
| Per-source learning bias $A$ | $-0.009632252$ | $+0.009632252$ | $0$ |

Likewise $B_i = \tfrac{1}{8}\begin{bmatrix} \mathbb{E}[x^2] & \mathbb{E}[x] \\ \mathbb{E}[x] & 1 \end{bmatrix}$ loses its signed off-diagonal entry. This discrepancy is the irreducible projection error of collapsing multi-step regime histories into one Gaussian per current regime.

## Scope & Executable Anchors

- **Complexity & solver budget:** Grouped evaluation across $T$ slices costs $O(T K^2 d^3)$ work and stores $O(T K^2 d^2)$ region blocks, $O(T K d^2)$ separators/messages, and $O(T K^2)$ auxiliaries (no $K^3$ stick tensor or $T \times T$ trajectory covariance). With $I$ outer steps, $B$ line-search trials, $L$ local auxiliary updates, and $M$ matrix-free Krylov steps (restart $r$), total budgeted work is $O(I B L (1 + M) T K^2 d^3)$ with $O(r T K d^2)$ Krylov vector storage.
- **Numerical guards:** Identical dtype-scaled invariants to `D11`: active categorical face restriction (keeping tiny positive masses in log space), $\xi = 0$ on zero exposure, signed cavities admitted iff active tilted and separator precisions pass $\lambda_{\min} > 32 d \epsilon \cdot \text{spectral\_scale}$, relative coordinate scaling on conditional covariance residuals so rare active labels cannot hide unconverged covariances, and distinct convergence vs. budget-exhaustion status.
- **Executable verification:**
  - `tests/hybrid_separator_reference.py` — standalone float64 reference enumerating $K = 2$ paths ($2 \le T \le 6$) with exact Gaussian completion and Gauss–Hermite quadrature ($T \le 3$) for literal logistic paths.
  - `tests/test_hybrid_separator_derivation.py` — verifies single-group messages/moments/dual in float32 and float64; confirms opposite learning updates on `D11`'s swapped-mean and swapped-variance twins; verifies exact chain parity in the decoupled limit; measures the $T = 3$ coupled EC projection gap separately from stationarity (`8.08e-6` pair, `2.78e-5` first-moment, `3.79e-4` second-moment, and `1.21e-5` objective gap at residual `< 8e-11`); checks alternating-vs-grouped identity, adapter signed quotients, the reflected-mixture counterexample, and $T = 100, K = 20, d = 10$ scaling.
