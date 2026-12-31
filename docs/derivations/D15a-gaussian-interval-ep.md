[← Back to Derivations Index](README.md)

# D15a — In-Graph Gaussian Interval Expectation Propagation

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** (`gaussian_interval`, `gaussian_box`, `gaussian_range`, `gaussian_box_event`, `Engine.interval_command`) |
| **Target Factor / Surface** | Scalar coordinate bounds, normalized box preferences, range-sensor `DATA` ports and a binary box selector under `MomentProjection.GAUSSIAN` |
| **Objective / Bound Contract** | Exact evidence ($-\log Z_G - \log Z_1$) for a single scalar site; moment-consistent Bethe/EP ledger across coupled sites (no general evidence bound) |
| **Code & Test Anchors** | `src/cffg/kernels/gaussian_interval_kernels.py`, `tests/test_gaussian_interval_derivation.py`, `tests/test_gaussian_interval.py`, `tests/test_coupled_intervals.py`, `tests/test_rolling_interval.py`, `examples/gaussian_interval.py`, `examples/rolling_interval.py`, `notes/benchmarks/interval-ep.md` |

## Plain-English Intuition

When actions across a planning horizon are correlated, a future actuator limit shifts today's optimal command even before today's bound is active. Whereas [D15](D15-bounded-actuator-planning.md) integrates a closed box once under a frozen linear-Gaussian block, `D15a` embeds scalar interval constraints directly inside the factor graph via **Expectation Propagation (EP)**. Each scalar interval node restricts its own tilted belief strictly to $[l, h]$ while communicating a two-parameter rank-one Gaussian site $(\eta', \tau')$ back to the continuous arena so surrounding linear, nonlinear ([D13](D13-adaptive-nonlinear-gaussian.md)), and hybrid mixture ([D3](D03-gaussian-mixtures.md)) factors re-equilibrate at every outer step.

## Formal Derivation & Update Rules

### 1. Factor Potentials and Score Normalization

Different modeling intents share the same truncated-Gaussian moment projection while contributing distinct normalizers to the free-energy ledger:

| Factor / Role on $u$ | Local Potential $\phi(u)$ | Normalization & Ledger Semantics |
|---|---|---|
| Feasibility (`gaussian_interval`) | $\mathbf{1}_{[l, h]}(u)$ | Dimensionless feasibility indicator; local evidence equals surviving cavity mass. |
| Range observation (`gaussian_range`) | $p(y = i \mid u) = \mathbf{1}_{B_i}(u)$ | Normalized across disjoint partition bins (missing reading sums over all bins and contributes $1$; upstream sensor noise lives on its own conditional factor). |
| Box preference (`gaussian_box`) | $\mathbf{1}_{[l, h]}(u)/(h - l)$ | Normalized uniform density for finite $l < h$; adds $+\log(h - l)$ to energy relative to unit feasibility (keep fixed across compared policies). |
| Weighted bins (general reference) | $\sum_j w_j \mathbf{1}_{B_j}(u)$ | Preferences require $\sum_j w_j |B_j| = 1$ on disjoint bins; likelihoods normalize over outcomes at each $u$; general $w_j \ge 0$ define unnormalized potentials. |

Replacing a unit indicator with a normalized box shifts total free energy by $\log(h - l)$ while leaving posterior moments identical. Box preferences act as standard BFE factors here (interior `P_SUBSTITUTION` requires a separate GFE derivation).

### 2. Cavity Removal, Truncated Moments, and Replacement Site

Let $u = a^\top x$ extract one coordinate of a Gaussian vector, and represent its Gaussian site as $t(u) = \exp(\eta u - \tau u^2/2)$ (up to an arbitrary multiplicative constant). Removing the old site from current marginal $\mathcal{N}(m_q, v_q)$ yields scalar cavity $c(u) = \mathcal{N}(u; m, v)$:

$$
v^{-1} = v_q^{-1} - \tau, \qquad \frac{m}{v} = \frac{m_q}{v_q} - \eta
$$

(equivalently, subtract $(a\eta, a a^\top \tau)$ in vector information space before marginalizing, or consume the incoming exclusive message directly to avoid catastrophic cancellation). With $\sigma = \sqrt{v}$, standardized bounds $\alpha = (l - m)/\sigma$ and $\beta = (h - m)/\sigma$, and standard normal PDF/CDF $(f, \Phi)$, define:

$$
P = \Phi(\beta) - \Phi(\alpha), \qquad
d = \frac{f(\alpha) - f(\beta)}{P}, \qquad
r = \frac{\alpha f(\alpha) - \beta f(\beta)}{P}.
$$

Boundary terms vanish at infinite endpoints, and integrating $-f'(z) = z f(z)$ once and against $z$ yields $\mathbb{E}[z] = d$ and $\mathbb{E}[z^2] = 1 + r$. For constant height $w > 0$ on $[l, h]$, $Z = \int c(u)\phi(u)\,du = w P$, giving tilted belief $b(u) = c(u)\phi(u)/Z$ with moments and differential entropy:

$$
\hat{m} = m + \sigma d, \qquad
\hat{v} = v(1 + r - d^2), \qquad
H(b) = \log\!\big(\sigma\sqrt{2\pi}\,P\big) + \frac{1 + r}{2}.
$$

Minimizing $\mathrm{KL}(b \parallel q)$ over Gaussians matches $(\hat{m}, \hat{v})$, and dividing by cavity $c$ yields the **replacement** site:

$$
\tau' = \frac{1}{\hat{v}} - \frac{1}{v}, \qquad \eta' = \frac{\hat{m}}{\hat{v}} - \frac{m}{v}.
$$

For a vector cavity $\mathcal{N}(\mu, S)$ with $m = a^\top \mu$, $v = a^\top S a$, and Kalman gain $K = S a / v$, the transverse conditional $p(x \mid u)$ is unchanged, so lifted moments follow by total expectation and covariance:

$$
\hat{\mu} = \mu + K(\hat{m} - m), \qquad
\hat{S} = S + K K^\top(\hat{v} - v).
$$

For example, on a bivariate standard normal with correlation $-0.8$, restricting $u_2 \in [0, 1]$ shifts $\hat{m}_2 = 0.45986223$, $\hat{m}_1 = -0.36788978$, and $\hat{S}_{12} = -0.8\hat{v}_2$. (For disjoint multi-bin potentials, component moments mix under weights $w_j P_j / Z$ including between-bin spread; non-convex exterior tails such as $|u| > 1$ produce variance $1 + f(1)/(1 - \Phi(1)) > 1$ and negative-precision sites $\tau' < 0$, which would require signed-site propriety guards and a non-mean decision rule because the mean itself can lie in the forbidden gap.)

### 3. Moment-Constrained Bethe Free-Energy Ledger

Let $g$ denote the unnormalized Gaussian subgraph ($p_G = g / Z_G$) and $q \propto g \prod_i t_i$. On an acyclic Gaussian backbone, substituting each scalar separator entropy with its tilted factor entropy under moment consistency gives:

$$
F = -\log Z_G + \mathrm{KL}(q \parallel p_G) + \sum_i \Big\{H(q_i) - H(b_i) - \mathbb{E}_{b_i}[\log \phi_i]\Big\},
$$

where $q_i$ is the Gaussian marginal on $u_i$ (transverse vector conditional entropies cancel identically). Enforcing first- and second-moment matching via Lagrange multipliers recovers $q \propto g \prod_i t_i$ and $b_i \propto \phi_i q_i / t_i$.

Setting $\widetilde{Z}_i = \int c_i(u_i) t_i(u_i)\,du_i$ and noting that $\log c_i$ is quadratic (so $\mathbb{E}_{b_i}[\log c_i] = \mathbb{E}_{q_i}[\log c_i]$ at matched moments), each brace reduces to $\log(\widetilde{Z}_i / Z_i) - \mathbb{E}_{q_i}[\log t_i]$, yielding the site-scale-invariant global form:

$$
F = -\log \int g \prod_i t_i + \sum_i \log \frac{\widetilde{Z}_i}{Z_i}.
$$

For a single scalar site, $F = -\log Z_G - \log Z_1$ is exact (applying a second [D15](D15-bounded-actuator-planning.md) box correction would double-charge $-\log Z_1$). On loopy or hybrid graphs, the standard node-local Bethe ledger and edge overcounting corrections evaluate each interval node via its tilted term; multi-site EP carries neither a global evidence bound nor exact cross-site correlations.

### 4. Decision Readout, Convergence, and Hostile-Input Contract

Under squared-error loss on a single convex interval $[l, h]$, the certified tilted mean $\hat{m}$ is guaranteed feasible (`Engine.interval_command` recomputes live FE and verifies tilted-vs-marginal mean and variance agreement across coupled downstream sites and equality branches before releasing the command, and re-verifies support on applied actions; independent marginal draws do not form a joint policy).

| Condition | Required Runtime Handling |
|---|---|
| Unrestricted bounds or missing `DATA` | Emit neutral zero site $(\eta', \tau') = (0, 0)$, clearing any prior observation site with zero evidence cost for unit height. |
| Reversed endpoints, `NaN`, or zero-width `gaussian_box` | Reject invalid inputs before state mutation (`gaussian_box` requires strictly positive finite width). |
| Exact zero support | Intersect equality-linked bounds on the same coordinate before projection: disjoint bounds or a singleton under a non-singular Gaussian prove `INFEASIBLE` (whereas mere floating-point CDF underflow does not). |
| Vacuous or improper cavity | A flat cavity facing a finite box defines uniform local moments $(h - l)^2/12$ without normalized cavity evidence: defer during bounded startup, report unresolved propriety if cavities stay flat, and reject indefinite cavities. |
| Narrow boxes or remote tails ($40\sigma$) | Evaluate log-CDF differences on the nearer tail via reflected survival probabilities and `logsubexp`, integrating in centered/scaled coordinates and failing loudly if endpoints collapse at active dtype precision. |
| Rank-one / signed site propriety | Verify proper combined beliefs and cavities; reject non-finite proposals without inventing artificial precision ridges. |
| Returned-state certification | Evaluate an undamped proposal at the candidate state, requiring exact support agreement, moment consistency, finite $|\Delta F|/(1 + |F|)$, and componentwise site residual $|T(s) - s|/(1 + |s|)$ within tolerance (separating `BUDGET_EXHAUSTED` from `DIVERGED`). |
| Coupled [D13](D13-adaptive-nonlinear-gaussian.md) charts | Refresh nonlinear Taylor/sigma-point charts and re-certify the joint fixed point (reporting frozen-chart stationarity). |

### 5. Binary membership of a vector box

`gaussian_box_event` has an `in` vector and a `selector` in the order outside, inside.
A fixed $d$ by two `bounds` blob defines $B=\prod_i[l_i,h_i]$. Write $B_1=B$,
$B_0=B^c$. The potential $f(x,s)=\mathbf 1\{x\in B_s\}$ sums to one over the
labels. Only `in` declares `moment_matching("event", "in", MomentProjection.GAUSSIAN)`.
The two incoming messages exclude the old site. Normalize the Gaussian to
$c=\mathcal N(m,V)$ and let $a_s$ be the nonnegative selector weights in any gauge.

$$
p_s=\int_{B_s} c(x)\,dx,\qquad Z=\sum_s a_sp_s,\qquad
b(x,s)=c(x)a_s f(x,s)/Z,\qquad r_s=a_sp_s/Z .
$$

The outgoing categorical message is $\log p_s$ up to a common shift. Multiplication
by the incoming message gives $r_s$. Vacuous evidence uses $a_0=a_1$ and leaves
the Gaussian unchanged. A singleton coordinate kills the entire interior. An
unbounded box covering every axis kills the outside. Disjoint support gives
$Z=0$ and infeasibility. An improper Gaussian cavity cannot normalize $p_s$.

#### Disjoint cells and projection

Keep the box and two cells per axis $i$. Each exit cell requires $x_j\in[l_j,h_j]$
for every $j<i$, then $x_i<l_i$ or $x_i>h_i$, with later coordinates free.
This is a partition up to Gaussian-null boundaries. Sum cell masses $u_k$ by
log-sum-exp within each label $s(k)$ so that even a tiny complement is integrated
directly. For cell means $m_k$ and covariances $V_k$ the mixture and site are

$$
w_k=a_{s(k)}u_k/Z,\quad \hat m=\sum_k w_km_k,\quad
\hat V=\sum_k w_k[V_k+(m_k-\hat m)(m_k-\hat m)^\top],
$$
$$
J=\hat V^{-1}-V^{-1},\qquad
\eta=\hat V^{-1}(\hat m-m)+Jm .
$$

The outside often increases variance. Its site may have negative precision.
The projected belief and the incoming cavity must each be proper.
Site replacement and damping use natural coordinates in the ordinary outer solve.

| Dimension | Conditional integration of each cell |
|---|---|
| One | Section 2 on each interval, with local tail quadrature for remote or narrow cuts. |
| Two | Integrate the standardized first coordinate by 32-point Gauss–Legendre panels. Condition the second on the first, use Section 2, then combine conditional moments. Split near the constrained joint mode and transitions of the conditional limits. The density cutoff at $\epsilon^3$ relative to the mode controls truncation only. |
| Three and above | In serialized coordinate order, condition each Gaussian prefix on the next interval. Lift the scalar moments by Gaussian regression and project the retained prefix before the next cut. This is exact for independent coordinates up to integration error. Correlated prefixes lose higher moments and results can change with order. |

For example, the equicorrelated trivariate positive orthant has probability
$1/8+3\arcsin(\rho)/(4\pi)$ by sign symmetry and the bivariate quadrant identity.
At $\rho=0.8$ projection gives $0.35077$ versus $0.34638$ (rounded). This is a
measured discrepancy on one model. There is no general error bound.

#### Local score

On the support of $b$, $\log f=0$. Thus the factor term is the negative joint
entropy, evaluated from the same moments, selector marginal and normalizer,

$$
F_f=-H(c)+\tfrac12[d-\operatorname{tr}(V^{-1}\hat V)
-(\hat m-m)^\top V^{-1}(\hat m-m)]+\sum_{s:r_s>0}r_s\log a_s-\log Z .
$$

A common shift of $\log a$ cancels. For a scalar use the equivalent disjoint-cell
sum $\sum_{k:w_k>0} w_k(\log w_k-H_k)$ to avoid cancellation in the tails.
The ordinary Gaussian and categorical interior edges each add their entropy.
For isolated normalized priors their two node terms cancel these edge terms and
the expected log cavities, leaving $-\log Z$ at matched moments. Charge no
additional tail penalty. With projected prefixes this formula is a local EP
score using approximate moments and masses. It supplies no evidence bound or
convex command certificate.

`tests/test_box_event_moments.py` compares both messages to independent integrals,
including ten-dimensional tails and signed correlations. `tests/test_gaussian_box_event.py`
checks the ledger, data replacement, bundle reload and a narrow region that changes
the best of two controls.

## Scope & Executable Anchors

`uv run pytest tests/test_gaussian_interval_derivation.py` cross-checks both ledger forms in `float32` and `float64` against double-precision Gauss–Legendre quadrature (orders 64 and 128 agreeing within $256\epsilon_{64}$), covering the 2-command [D15](D15-bounded-actuator-planning.md) box, a 12-step $\mathrm{AR}(1)$ chain ($\rho = -0.5$, $[0, 1]^{12}$), and a 300-site stress test ($40\sigma$ tails and adjacent representable endpoints; runtime suites `tests/test_gaussian_interval.py` and `tests/test_coupled_intervals.py` plus [notes/benchmarks/interval-ep.md](../../notes/benchmarks/interval-ep.md) qualify H15 CSTR reactor bounds and scale across 15, 50, and 500 sites in $O(\text{sites})$ local update work):

| Verification Gate | Predeclared Tolerance on Well-Scaled Fixtures |
|---|---|
| Fixed-point root & $|\Delta F|/(1 + |F|)$ | $64\epsilon$ ($\approx 7.6 \times 10^{-6}$ in `float32`, $1.4 \times 10^{-14}$ in `float64`). |
| Moment & ledger equivalence | $256\epsilon$ across composed solves and quadrature (with positive variance checked independently). |
| Mean & covariance accuracy | $< 1\%$ of box half-width (or half-width product), preserving a dimensionless scale at zero mean. |
| Pearson correlation & per-site evidence | Correlation error $< 0.01$; evidence error $< 0.01$ nat per site ($\approx 1\%$ geometric-mean ratio). |

| `float64` Benchmark | Quadrature First Mean | EP First Mean | Max Mean Error | Max Cov Error | Max Pearson Error | $\|\Delta F\|$ (nats) |
|---|---:|---:|---:|---:|---:|---:|
| 2-step D15 box | $-0.31785829$ | $-0.31796144$ | $0.000161$ | $0.001094$ | $0.007629$ | $0.000353$ |
| 12-step $\mathrm{AR}(1)$ | $0.42698938$ | $0.42698691$ | $0.00000380$ | $0.0000151$ | $0.000207$ | $0.0000353$ |

### Coupled 15-Site Equicorrelated Benchmark (`tests/test_coupled_intervals.py`)

On a centered 15-D unit-variance Gaussian with pairwise correlation $0.6$, $u_0 \in [-1.5, 1.5]$, and $u_{1..14} \in [-1, 0.5]$ (feasible mode at $0$), conditioning on the shared latent normal factor reduces the exact integral to 1D quadrature:

| Quantity | Exact 1D Latent Integral | 15-Site EP Fixed Point | Absolute Error |
|---|---:|---:|---:|
| First decision mean $\mathbb{E}[u_0 \mid B]$ | $-0.1967491060$ | $-0.1967518405$ | $0.0000027345$ |
| Negative log mass $-\log P(B)$ (nats) | $5.1624353968$ | $5.1624455570$ | $0.0000101602$ |

`tests/test_coupled_intervals.py` pins permutation-invariant agreement with the independent EP reference to $10^{-8}$, agreement with the exact integral to $2 \times 10^{-5}$, and node-plus-separator ledger parity against dense EP across 15- and 50-step chains.
