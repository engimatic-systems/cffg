[← Back to Derivations Index](README.md)

# D05 — Hybrid GFE Epistemics: Continuous Curiosity via Discrete Regimes

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | Hybrid P-substituted observation composite (`src/cffg/kernels/hybrid_gfe.py`): $f(x \mid z, s) = \mathcal{N}(x; A_s z + b_s, V_s)$ facing a fixed Gaussian goal or the live linear preference of D05.1b. |
| **Approximation / Exactness** | Exact conditional state information and quadratic risk. D05.2b encloses regime information for two live Gaussian modes with common covariance. Other mixtures retain the collapse bound. |
| **Bound Direction** | The reported node GFE uses the upper information bound for the binary channel, or the Gaussian collapse entropy for the general case. Both give a lower bound at the held beliefs. |
| **Categorical extension** | D05.1a uses exact entropy on a selected support face with `kernels/interior_gfe.py` and `tests/test_interior_gfe.py`. The Gaussian bound above applies only to the hybrid approximation. |
| **Code & Test Anchors** | `src/cffg/kernels/hybrid_gfe.py`, `tests/oracles/hybrid_epistemics.py`, `tests/test_hybrid_epistemics.py` |

## Plain-English Intuition

In a purely linear-Gaussian state-space model (LGSSM) with additive controls, expected and generalised free energy generate **zero policy-dependent curiosity**: Kalman state and predictive covariances evolve independently of deterministic controls, so every entropy and mutual-information term takes the exact same value across all candidate policies (Koudahl, Kouw & de Vries, *Entropy* 23:1565, 2021). This is a mathematical theorem of the linear-Gaussian model class (re-proved in Proposition 5 below), not a missing message rule.

Continuous active exploration emerges as soon as uncertainty or control enters *multiplicatively* through discrete operating modes, sensor choices, or switching dynamics—exactly the discrete selector variables $s \in \{0, \dots, K-1\}$ carried by CFFG's switching-Gaussian factors ([D03](D03-gaussian-mixtures.md)). Attaching LAIF's P-substitution constraint to a hybrid Gaussian-mixture emission $f(x \mid z, s) = \mathcal{N}(x; A_s z + b_s, V_s)$ splits the node's Generalised Free Energy into three interpretable pieces:

1. **Regime epistemics $I(x; s)$:** Information gained about *which discrete mode governs the world*—the channel that makes active probing and sensing valuable even at short-term pragmatic cost.
2. **Conditional state epistemics $\sum_s \rho_s I(x; z \mid s)$:** Exact closed-form log-determinant ratios pricing continuous sensor precision within each regime (reducing to a policy-independent constant in the $K = 1$ additive-LGSSM limit).
3. **Pragmatic goal cross-entropy $C(q_w, \tilde{p})$:** Exact closed-form quadratic risk plus variance penalty against the Gaussian goal $\mathcal{N}(g, \Gamma)$.

The substituted variable is the observation itself, so there is no data-processing gap.
The Gaussian collapse can still overprice information. D05.2b resolves the binary
common-covariance case by integrating a scalar Gaussian log ratio.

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

### D05.1a Categorical prediction with a live preference parent

Take a `matrix_cat` sensor $A(y\mid z)$ with expectation substitution on
its output and a facing `matrix_cat` preference $C(y\mid w)$ with an explicit
`MEAN_FIELD` constraint. Use separate parent beliefs $z,w$ in vector notation.
The common edge marginal must be $r=Az$ because the sensor expectation
uses $z_i A_{yi}$. The preference sees $r_y w_j$. The two agree on $r$.
In the sensor logarithm the marginal remains $\log r$, as in Part II
Eqs. 7–17. Write $h_i=H(A_{\cdot i})$ and $L=\log C$.

| Owner | Signed term at consistent marginals |
|---|---|
| Sensor | $-H(z)+h^\top z-H(r)$ |
| Preference | $-H(r)-H(w)-r^\top Lw$ |
| Interior $y$ edge | $+H(r)$, absorbed in the composite |
| Neighboring categorical priors $d,e$ | $\mathrm{KL}(z\Vert d)+\mathrm{KL}(w\Vert e)$ |
| Interior $z,w$ edges | $+H(z)+H(w)$, retained by the ordinary ledger |

The last two rows apply to the isolated prior example. In a larger graph
use the ordinary neighboring nodes and edge terms. Adding another $H(r)$
would eliminate the predictive derivative. Conditioning a joint on
$A(y\mid z)C(y\mid w)$ changes the prediction and the objective.

#### Directional derivatives and support

With normalized incoming cavities $d,e$, the local optimization is
$$J=\mathrm{KL}(z\Vert d)+\mathrm{KL}(w\Vert e)+h^\top z+r^\top\log r-r^\top Lw.$$
Along simplex-tangent perturbations $dz,dw$ the constants from the normalization
constraints vanish, since $\mathbf1^\top A dz=0$. Thus
$$dJ=dz^\top(\log z-\log d-\rho_z)+dw^\top(\log w-\log e-\rho_w),\quad
\rho_z=A^\top(Lw-\log r)-h,\qquad \rho_w=L^\top r.$$
Each outgoing message is proportional to $\exp\rho$ on its support. A pinned
$w$ gives the terminal preference column. Use the unnormalized $Lw$ in
the objective even when normalizing messages. For a copied binary channel,
$d_1=.75,e_1=.5$ and match probability $.9$, substituting $z_1=w_1=.75$
zeros both tangent derivatives and gives $J=.497796623481$ nats. An extra
edge correction would give $1.06013176810$.

A feasible face has support $I\times J'$ inside the incoming supports.
For every $i\in I,j\in J'$ and every $y$ reachable from $i$, $C_{yj}$
must be positive or the cross energy is infinite. One compatible pair
suffices for nonempty support. Close row and column seeds to maximal
rectangles by taking all compatible partners and then all indices compatible
with those partners. Inactive predictive rows contribute zero. Compute the
predictive log mass by a masked log sum to retain tiny supported outcomes.

#### Globalized stationarity

Eliminate $w=\mathrm{softmax}(\log e+L^\top r)$ on the face. Its minimized
contribution is $-\mathrm{LSE}(\log e+L^\top r)$, concave in $z$. The
remaining nonlinear Bregman remainder for a move to $z'$ is
$\mathrm{KL}(z'\Vert z)+\mathrm{KL}(Az'\Vert Az)\le2\mathrm{KL}(z'\Vert z)$
by data processing. Minimizing the linearization plus twice the first KL
therefore descends. In centered corrections $z=\mathrm{softmax}(\log d+u)$
this is $u\gets (u+\mathrm{center}(\rho_z))/2$, recomputing $w$ exactly.
Check the full undamped residual $u-\mathrm{center}(\rho_z)$ and finite
energy. Implicit differentiation solves the Jacobian of this equation
including the induced change in $w$. It assumes a regular stationary branch.

Compare deterministic starts by energy. Nonconvexity permits multiple
stationary points and these seeds need not cover every maximal rectangle.
Convergence certifies stationarity on the selected face. No uniqueness,
global minimum or derivative across branch switches is claimed.
`tests/test_interior_gfe.py` checks gradients and signs independently.

#### Joint categorical inputs

For a compact [D19](D19-multiparent-categorical.md) channel let $X=(X_1,\ldots,X_m)$,
$d(x)=\prod_i d_i(x_i)$, $a_x=p(Y\mid X=x)$, $h_x=H(a_x)$.
Each $X_i$ has its own edge. Use **one joint** $q(x)$ in D05.1a in place of $z$.
Only the preference parent remains factorized. The sensor predicts with the physical
normalized columns, including when a different, observed `additive_logit` on the
same graph uses conditional tilts for BFE.

On a compatible face define an outcome vector $b$, $\rho_x=a_x^\top b-h_x$ and

$$
q_b(x)=d(x)\exp(\rho_x)/Z_b,\quad r=\sum_x q_b(x)a_x,\quad
w=\operatorname{softmax}(\log e+L^\top r),\quad b^*=Lw-\log r .
$$

A constant shift in $b$ cancels. Center the target over reachable levels and set
$b\gets(b+b^*)/2$. Since $\rho$ is affine in $b$, this is precisely the descending
D05.1a half-step, with a stationary equation of dimension $|Y|$. The minimized
preference contribution includes its log partition. Compare candidate scores
$r^\top(b+\log r)-\log Z_b-\operatorname{LSE}(\log e+L^\top r)$.
The solver tests the undamped centered residual at $64\epsilon(1+\|b\|_\infty)$,
distinguishes exhaustion from nonfinite arithmetic and differentiates the stationary
equation on a regular branch.

Each live preference column seeds its own reachable input support. Another start
uses the common support of the live columns. Admit all preference columns whose
support contains every reachable outcome on that face. For a fixed goal there is
one column. For a learned categorical goal use its expected log weights, with
[one pooled goal charge](D06c-learned-goal-mu1.md). The starts can miss other faces.

For `noisy_max`, physical overlap only requires a common level. A finite expectation
requires *every* supported level of some column to be allowed. For some threshold
$t$, every selected source (including the leak) must avoid forbidden levels at
or above $t$ and at least one selected source must never fall below $t$.
This suffices since the maximum is then at least $t$. Necessity follows by taking
$t$ to be the greatest source minimum. Finite softmax logits require every level
to be allowed, even for columns with probabilities below machine range.

Recover the messages and joint entropy from the same contraction:

$$
\log m_i(s)=\log\sum_{x:x_i=s}q_b(x)-\log d_i(s)+\text{const},\qquad
-H(q_b)=\sum_i E_{q_i}\log d_i+r^\top b-E_q h_x-\log Z_b.
$$

Take the ratio only on active support. The sensor contributes this negative
**joint** entropy plus $E_q h_x+r^\top\log r$. Keep $+H(q_i)$ once for each
internal parent edge. Replacing the joint entropy with the sum of marginal
entropies discards the dependence that drives the policy response.

`kernels/predictive_discrete.py` groups consecutive inputs into blocks of at most
256 partial assignments (a larger axis stands alone), always splitting before
the full joint. Partial logits add. Partial maximum laws combine by their log
PMFs and log CDFs with a fixed tie convention. The innermost contraction
vectorizes one block and streams the rest, carrying only predictive log masses
and, on the last pass, block marginals and ambiguity. Reverse differentiation
rematerializes the contractions. The exact work per step still scales with
$\prod_i K_i$. See [workspace and policy checks](../../notes/benchmarks/predictive-discrete.md).

### D05.1b Interior predictions with a live Gaussian preference

Write $y$ for the substituted output, $r$ for its predictive law, $m,P$ for
its moments and $H_*$ for one consistent predictive entropy convention.
A `gaussian_mixture` or `gaussian_mixture_linear` output may meet the output
of one `gaussian_linear` preference $C(y\mid w)=N(y;Bw+b,R^{-1})$.
Its distinct input $w$ can receive evidence from ordinary neighboring factors.
The sensor state stays at its incoming moments in the D05 selector coordinate.
Multiple wire uses require explicit equality nodes and their ordinary updates.

| Owner | Signed local energy |
|---|---|
| Sensor with upstream belief $q(z,s)$ | $-H(q(z,s))+\sum_i \rho_i h_i-H_*(r)$ |
| Conditional preference | $-E\log C-H_*(r)-H(w\mid y)$ |
| Interior prediction edge | $+H_*(r)$ |
| Interior parent edge | $+H(q_w)$ using the matched marginal Gaussian |

The first three rows form **one** composite. The edge marginal of the
preference is constrained to be $r$. With `MEAN_FIELD` the joint is
$r(y)q_w(w)$, so $H(w\mid y)=H(q_w)$. Without the bead it is
$r(y)q(w\mid y)$. The exact categorical account above has the same signs.
Behind a categorical channel $T(w\mid u)$ with incoming law $p(u)$,
use $e=Tp$ in D05.1a. Return $p(u)\sum_{w:e_w>0}T(w\mid u)q_w/e_w$ as
the posterior of $u$. Compute outgoing sites by summing over the other
inputs explicitly on excluded support. See [the sparse chain](../../tests/test_interior_gfe.py).

**Square completion.** Take the incoming parent site
$u(w)\propto\exp(h^\top w-w^\top Lw/2)$. Use
$S=(L+B^\top RB)^{-1}$, $a=Sh$, $K=SB^\top R$. The precision of this
conditional must be positive definite. $L$ alone can be singular, zero or
signed. Minimizing $E[\log q-\log C-\log u]$ over the conditional gives
$q(w\mid y)=N(a+K(y-b),S)$. Restricting to independence first replaces $y$
by $m$ in that formula. Both give $\bar w=a+K(m-b)$.

| Coordinate | Factorized | Coupled |
|---|---|---|
| Marginal covariance $U$ | $S$ | $S+KPK^\top$ |
| Outgoing parent site $(\eta,\Lambda)$ | $(B^\top R(m-b),B^\top RB)$ | $(U^{-1}\bar w-h,U^{-1}-L)$ |
| Effective curvature $J$ | $R$ | $R-RBK$ |
| Effective tilt $t$ about $b$ | $RB\bar w$ | $K^\top h$ |

In the coupled case the parent marginal may itself be a mixture. Only
its first two moments are matched across the wire. The signed site comes
from subtracting the cavity in natural coordinates. Its normalization in
isolation is unnecessary. For concentrated parents direct subtraction can
erase the site. With $I-SL=KB$ and $M=U^{-1}K$, evaluate the same quotient
as $\eta=M(m-b-PK^\top h)$, $\Lambda=M(B-PK^\top L)$. Neighboring linear Gaussians integrate a signed
site only when the combined conditional is proper. For a signed output site
$(e,M)$, eliminating the output of $N(y;Ax+b,W^{-1})$ gives
$(A^\top G(e-Mb),A^\top GMA)$ with $G=W(W+M)^{-1}$.

**Directional derivative.** For coupled feedback the reduced preference
potential is $-\log\int C(y\mid w)u(w)\,dw$. For independence hold $\bar w$
fixed in the partial derivative. The parent derivative vanishes at its own
stationary point. In both cases the risk contrast between components $i,j$
entering D05.2 is
$$
(m_i-m_j)^\top[J((m_i+m_j)/2-b)-t]+\tfrac12\operatorname{tr}(J(P_i-P_j)).
$$
The factorized coordinate reads the previous prediction. The undamped
outer residual checks joint consistency after each proposal. Globalization
does not imply uniqueness. At exact zeros, compute the excluded selector
contrast from the held predictive density, without dividing two zeros.
For two live equal-covariance components integrate the log ratio under
each excluded Gaussian using D05.2a. This is a score at the held law,
without a differentiability claim across changes of entropy method.

**Ledger.** The cavity is absent from the preference charge. Let
$D=I-BK$ for the conditional and $D=I$ for independence. The residual
has mean $m-b-B\bar w$ and covariance $DPD^\top+BSB^\top$.
Use those moments in $-E\log C$ and subtract $\mathcal NH(S)$ once.
At $B=0$ the parent terms cancel on an ordinary edge. This proves terminal
parity separately under each $H_*$, including the two rankings in D05.2b.
For $m=.5,P=1.75,B=R=L=1,b=h=0$, both means are $.25$ and the variances
are $.5$ and $.9375$. [Independent optimization and quadrature](../../tests/test_gaussian_preference.py)
check both actions and the signed decomposition. Bounds apply to held
sensor moments. They do not bound the error from projecting the parent.

### D05.1c One context across a planning horizon

A held selector $s$ indexes the initial Gaussian, transitions and goal
parent in the same template through equality. In a switched planning
window let $F_s$ be the conditional ledger with unit prior on $s$.
Given the filter weights $p$, a free distribution $a$ on their support has
objective

$$J(a) = \sum_s a_s F_s + \mathrm{KL}(a\|p)
       = -\log Z + \mathrm{KL}(a\|a^*),\qquad
  a_s^* = p_s e^{-F_s}/Z,\quad Z=\sum_s p_s e^{-F_s}.$$

So each receipt owns $a_s^*(F_s+\log a_s^*-\log p_s)$.
The command is the posterior mean of conditional commands under $a^*$.
This optimizes the outer simplex given those conditional scores. It does
not optimize a single shared open-loop command or assimilate a planning
preference as evidence. Only the next applied input and observations update
the filter. Splitting the latent cause into independent selectors can
even reverse the sign of the command.

For example, take conditional parent cavity $w\sim N(f,P)$, prediction
$y\sim N(0,V)$, and preference $C(y|w)=N(y;w,R)$ with **variance** $R$.
For a held mode, minimize $E_y[\mathrm{KL}(q(w|y)\|p(w))-\!
E_{w|y}\log C(y|w)]$. Completing the square at each $y$ gives slope
$P/(P+R)$, intercept $Rf/(P+R)$ and variance $PR/(P+R)$.
The minimized cost is $-\log N(0;f,P+R)+V/[2(P+R)]$.
Mean field sets the slope to zero and replaces the final term by $V/(2R)$.
A previous ordinary reading contributes its own negative log evidence
and changes $f,P$ before these operations.

These identities do not bound error from collapsing histories.
Even for scalar Gaussian components with centered means $d_s$ and variances
$v_s$, matching variance $v$ loses fourth moment
$\sum_s a_s(d_s^4+6v_s d_s^2+3v_s^2)-3v^2$. This gap can grow without
limit by rescaling the state. `tests/test_shared_context.py` measures it
after exact ordinary conditioning and independently optimizes the
substituted conditional and selector costs.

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
- **Absorbed prediction:** The output slot holds the matched marginal. D05.1b sends the extrinsic site at the live parent and absorbs the output correction exactly once.

### D05.2a Integrating a logistic Gaussian

For $T\sim\mathcal N(\mu,v)$ let $B(\mu,v)=E\log(1+\exp T)$.
[Li, Table 1 and Appendix E](https://arxiv.org/pdf/2611.32270v3)
gives a positive mixture $S(x)=\sum_{i=1}^{11}w_i\Phi(s_i x)$ with
$\|\sigma-S\|_\infty\le\delta=1.26\,10^{-11}$.
The [decimal coefficients](https://raw.githubusercontent.com/li-ruijie/LogisNormIntegral/v0.3.3/inst/certs/minimax_k11.csv)
are rounded once for `kernels/gaussian_softplus.py`.
Integrate from zero and take the Gaussian expectation. With $h_i=1/s_i$,
$r_i=\sqrt{v+h_i^2}$ and $a_i=|\mu|/r_i$,

$$\tilde B=\log 2-\phi(0)\sum_iw_i h_i+\max(\mu,0)+
\sum_i w_i[r_i\phi(a_i)-|\mu|\Phi(-a_i)].$$

The constant is precomputed before rounding. Anchoring fixes the integration
constant, giving $|B-\tilde B|\le\delta E|T|\le\delta\sqrt{\mu^2+v}$.
Differentiation and the heat equation give
$\tilde B_\mu=\sum_i w_i\Phi(\mu/r_i)$ and
$\tilde B_{\mu\mu}=2\tilde B_v=\sum_iw_i\phi(\mu/r_i)/r_i$.
For zero variance use softplus, sigmoid and its derivative directly.

| Quantity | Real-arithmetic error | Additional arithmetic allowance for positive variance |
| --- | --- | --- |
| Value | $\delta\sqrt{\mu^2+v}$ | $\epsilon[64(1+\sqrt v)+8(1+\mu_+)]$ |
| Slope | $\delta$ | $32\epsilon$ |
| Curvature | $\min(3.55\,10^{-8},\delta\sqrt{2/(\pi v)})$ | $32\epsilon$ |

For curvature, integration by parts against the Gaussian density gives
the second bound. For small $v$ put $e=\sigma-S$. A centered difference bounds
$|e'|$ by $\delta/h+Mh^2/6$ with $M=1/8+\phi(0)\sum w_i s_i^3<1/4$
bounding $|e'''|$. Use $h=(3\delta/M)^{1/3}$ and average.

The arithmetic columns are conservative allowances for the tested JAX CPU
path, with $\epsilon$ the spacing at one. They are separate from the uniform
approximation theorem. The tail inequality $|\mu|\Phi(-a_i)\le r_i\phi(a_i)$
bounds the absolute error of the subtraction even when relative error is large.
For the value summand $H$, $\partial_r H=\phi(a)$.
For slope and curvature use $|\partial_{\log r}\Phi(\mu/r)|\le\phi(1)$
and $|\partial_{1/r}[\phi(a)/r]|\le\phi(0)$.
Summing coefficient perturbations in binary32 with these bounds costs at most
$2.8\,10^{-8}+6.2\,10^{-9}\sqrt v$, $2.1\,10^{-8}$ and $8\,10^{-9}$
respectively. The allowances also cover the eleven-term sum, tail evaluation
and final addition. `tests/test_gaussian_softplus.py` checks f32 against f64
on 20,100 pairs and both against independent quadrature. Verify transcendental
rounding on a new backend before relying on the arithmetic columns there.

### D05.2b Held binary channel and selector

Drop exact log-zero modes first. One remaining component gives zero
regime information. With two, require identical predictive covariance
$\Sigma$ in the working dtype. Use the general stationary equation above
for distinct covariances or more live modes, including barely unequal matrices.
Let $p=\rho_1$, $t=\log(p/(1-p))$, $v=(m_1-m_2)^T\Sigma^{-1}(m_1-m_2)$.
Under component 1 the log ratio of weighted density 2 to weighted density
1 has distribution $\mathcal N(-t-v/2,v)$ by expanding both quadratics.
The reverse ratio has mean $t-v/2$ under component 2. Therefore, writing
$B_1=B(-t-v/2,v)$ and $B_2=B(t-v/2,v)$,

$$D_i=D_{\rm KL}(f_i\Vert q_w)=-\log\rho_i-B_i,\qquad
I=pD_1+(1-p)D_2=H(\rho)-pB_1-(1-p)B_2.$$

Use the weighted radii for $B_i$ plus the final arithmetic allowance.
Intersect with $[0,\min(H(\rho),\frac12\log(1+p(1-p)v))]$ using the
determinant lemma. When a tiny weight would lose its contribution to
cancellation, $I\ge\max(p(D_1-D_2),-(1-p)(D_1-D_2))$ follows from $D_i\ge0$.
Evaluate the contrast with $L_i=B(-|\mu_i|,v)$ as
$D_1-D_2=-\operatorname{clip}(t,-v/2,v/2)+L_2-L_1$.
The one-dimensional enclosure conditions on the computed component moments
and squared separation. It does not bound errors from ill-conditioned
upstream linear solves.

Let $a_i=c_i+h_i-H[q(z\mid i)]$ where $h_i$ here is the conditional
noise entropy. The common predictive entropy cancels in the difference.
Compute the risk contrast as $(m_1-m_2)^T\Gamma^{-1}[(m_1+m_2)/2-g]$.
Put $\Delta=a_1-a_2-(\mu_e(1)-\mu_e(2))$.
Differentiating $I$ with respect to $p$ gives $D_1-D_2$ since the mixture
density integrates to one. Stationarity therefore requires

$$R(t)=t+\Delta-D_1+D_2=2t+\Delta+B_1-B_2=0.$$

As $B_\mu$ increases and $B_\mu(-t,v)=1-B_\mu(t,v)$, the log-odds slope
$2-B_{\mu,1}-B_{\mu,2}$ lies in $[1,2]$. The probability slope is at least
$1/(p(1-p))\ge4$. Since $R(0)=\Delta$, bracket the unique root between
$-\Delta$ and $-\Delta/2$. Use safeguarded Newton steps and shrink a side
only on a resolved residual sign. If the residual interval is $[l,u]$,
the probability error is at most $\max(|l|,|u|)/4$ plus conversion rounding.
The implicit tangent is
$dt=-(d\Delta+(B_{\mu\mu,1}-B_{\mu,1}-B_{\mu\mu,2}+B_{\mu,2})dv/2)/R_t$.

Send log odds $D_1-D_2-(a_1-a_2)$ to the selector. This subtracts the
incoming odds without losing small contrasts. The node ledger uses the
direct objective of D05.1 at the returned weights, substituting the upper
information endpoint for a lower energy. Diagnostic sensitivities follow
the central estimate. The scalar selector certificate is local and leaves
the global graph's convergence and approximation labels in force.

Compare two costs only when their intervals separate. At $v=16$ and equal
weights, $I=0.632720193736867$ nats by quadrature. A $0.66$ cost favors
idle by $0.0272798063$. The collapse gives $\frac12\log5$ and reverses the
decision even after the $\log 2$ cap. At $\Delta=1.2$, $p^*=0.349416535308345$.
See [the independent checks](../../tests/test_binary_mixture.py).

### D05.2c Commanded sensing through a hidden mode

Suppose a command $a\sim p$ feeds a column-stochastic channel $T(s\mid a)$.
The hidden mode $s$ selects $y=A_s x+\epsilon_s$ with independent Gaussian
noise. Let all modes have the same predictive law for $y$. Thus risk $R$
is common, $I(y;s)=0$, and the conditional state information $I_s=I(y;x\mid s)$
can still differ. Canceling the input and categorical edge entropies leaves

$$
F(q)=R+D_{\rm KL}(q(a,s)\Vert p(a)T(s\mid a))-\sum_{a,s}q(a,s)I_s .
$$

On positive support, normalization gives $q(a,s)=p(a)T(s\mid a)e^{I_s}/Z$
and $F_\star=R-\log Z$. Zero prior mass stays zero. MAP over commands
therefore compares $\log p(a)+\log\sum_s T(s\mid a)e^{I_s}$.
This is the joint stationary solution of the declared planning graph.
When feedback arrives, the applied command supplies $T(s\mid a_{\rm applied})$
before conditioning on real readings. Reusing the planning posterior
would teach the filter from a preference.

[The two-command test](../../tests/test_rolling_sensing.py) gives both modes
predictive variance $17/16$ and noise variances $1$ and $1/16$. The information
difference is $\log 4$. With a symmetric channel of accuracy $7/8$, the
preference reverses at a command cost of $\log(29/11)$. A changed boundary
can break the equal-prediction assumption on the next tick.

### D05.3 LGSSM Policy Independence and Parameter Novelty

**Proposition 5 (LGSSM Policy-Independence Theorem — Koudahl et al., 2021).** Consider an additive-control LGSSM ($K = 1$) with $z_t = F z_{t-1} + B u_t + w_t$ ($w_t \sim \mathcal{N}(0, Q)$), $x_t = C z_t + e_t$ ($e_t \sim \mathcal{N}(0, R)$), prior $\mathcal{N}(m_0, S_0)$, and deterministic policy $u_{1:T}$. Because $S_t = F S_{t-1} F^\top + Q$ and $P_t = C S_t C^\top + R$ are independent of $u_{1:T}$, every slice has

$$I(x_t; z_t) = \frac{1}{2}\big(\log|C S_t C^\top + R| - \log|R|\big), \qquad I(x_t; s_t) = 0$$

and all state entropies plus $\mathrm{tr}(\Gamma^{-1} P_t)$ are identical across policies; only the pragmatic quadratic $(C m_t(u) - g)^\top \Gamma^{-1}(C m_t(u) - g)$ varies. Thus $\arg\min_u G(u)$ equals the KL-control optimum at every horizon. *(If stochastic controls $q(u)$ are injected into state covariance, $\mathrm{Var}(u)$ inflates $S_t$, rewarding control noise rather than world information.)* Making any of $(C_s, R_s, F_s, Q_s)$ depend on a discrete regime or sensing action $s$ re-opens $I(x; s) > 0$ and restores purposeful exploration.

**Proposition 6 (Continuous Parameter Novelty).** If regime $s$ has uncertain emission mean $p(x \mid s, \mu_s) = \mathcal{N}(x; \mu_s, V_s)$ under a conjugate Gaussian belief $q(\mu_s) = \mathcal{N}(n_s, U_s)$, P-substitution adds the exact parameter-novelty channel:

$$I(x; \mu_s \mid s) = \frac{1}{2}\big(\log|V_s + U_s| - \log|V_s|\big) = \mathbb{E}_x\!\Big[\mathrm{KL}\big(q(\mu_s \mid x) \parallel q(\mu_s)\big)\Big] \ge 0$$

which vanishes smoothly as $U_s \to 0$ (and remains closed-form via Student-$t$ and digamma entropies under full NIW uncertainty).

## Scope & Executable Anchors

- **Architectural Scope:** Continuous exploration in CFFG attaches P-substitution composites (`src/cffg/kernels/hybrid_gfe.py`) to hybrid mixture factors while continuous edges retain exact/collapsed Gaussian BP messages; no pure-Gaussian GFE message arena exists because Proposition 5 proves its epistemic differential is identically zero.
- **Probe-Then-Commit Benchmark (`tests/oracles/hybrid_epistemics.py`):** Binary unknown regime ($\frac{1}{2}/\frac{1}{2}$ prior) with scalar state $z \sim \mathcal{N}(0, 0.25)$; step 1 chooses between `PROBE` ($x = 0.3z \pm 1, \sigma = 0.05$, slightly higher pragmatic risk) and `IDLE` (regime-blind), followed by a step-2 commit. Across 200 episodes, the hybrid GFE scorer probes $100\%$ of the time, collapses post-probe $\hat{I} < 10^{-5}$ (satiation), and succeeds $100\%$ of the time ($\hat{I} = 1.857$ nats vs. exact $\log 2 \approx 0.693$ inside sandwich $[0.540, 0.693]$), whereas the KL-control ablation (dropping MI terms) probes $0\%$ and succeeds $44.5\%$.
- **Executable Tests (`tests/test_hybrid_epistemics.py`):**
  - `test_entropy_sandwich_against_quadrature`, `test_sandwich_strict_when_separated_tight_when_coincident`, and `test_gfe_hat_lower_bounds_exact_objective` verify Proposition 3.
  - `test_collapse_entropy_gradient_matches_finite_differences`, `test_fixed_point_satisfies_its_equation`, and `test_fixed_point_is_constrained_minimum` verify Proposition 4.
  - `test_additive_lgssm_epistemics_constant_across_policies` and `test_switching_emission_restores_policy_dependent_epistemics` verify Proposition 5 through the general hybrid code path.
  - `test_probe_experiment_gfe_explores_and_wins`, `test_probe_experiment_ablation_never_explores`, plus `float32`, degenerate-belief, and improper-covariance contract checks.
