[← Back to Derivations Index](README.md)

# D03 — Gaussian Mixtures: Hybrid Collapse Rules, Ledger Bounds, and Action Planning

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | `gaussian_mixture_linear(out, in, selector)` ($f_s(y \mid x) = \mathcal{N}(y; A_s x + b_s, V_s)$), `gaussian_mixture` prior, and hybrid affine goal-planning solvers (`Engine.plan_hybrid`). |
| **Approximation / Exactness** | Ordinary BP moment-matches continuous mixtures. Shared dynamics admit exact path pullback (`D03.4`) and variational clique planning (`D03.5`–`D03.6`). Explicit bounded conditioning (`D03.7`) is exact on proper conditional forests. |
| **Bound Direction** | Ordinary moment collapse has no general evidence bound. Shared-dynamics clique VFE bounds $-\log p(y)$ above by the global variational KL identity (D03.5–D03.6). |
| **Code & Test Anchors** | `src/cffg/kernels/mixture_evidence.py`, `tests/test_mixg.py`, `tests/test_mixture_collapse.py`, `tests/test_mixture_evidence.py`, `tests/test_mixture_rank.py`, `tests/test_switching_kf.py`, `tests/test_hybrid_planning.py`, `tests/test_hybrid_goal_planning.py`, `tests/test_hybrid_goal_paired.py` |

## Plain-English Intuition

In a switching linear-Gaussian state-space model, a discrete regime or action $s \in \{0, \dots, K-1\}$ selects affine continuous dynamics $y = A_s x + b_s + \varepsilon_s$ with $\varepsilon_s \sim \mathcal{N}(0, V_s)$. Exact inference branches into $K^T$ Kalman filters over $T$ steps, so local message passing collapses outgoing Gaussian mixtures onto a single Gaussian with matching mean and covariance (assumed-density filtering / IMM). Turning that idea into a sound variational engine requires getting three subtleties right:

1. **Exact selector evidence with zero catastrophic cancellation.** Scoring how well regime $s$ explains its continuous neighbors is an exact Gaussian integral. Evaluating it via raw canonical log-partitions subtracts huge quadratics in `float32`; anchoring all predictive components at a single shared reference point eliminates the cancellation while remaining valid even when the facing output precision is singular or indefinite.
2. **Direction-dependent collapse weights.** Gaussian messages in CFFG are stored in scale-free information form $(\eta, \Lambda)$. In the *forward* direction ($\to \mathrm{out}$), every normalized transition integrates to $1$, so component weights equal the incoming selector probabilities. In the *backward* direction ($\to \mathrm{in}$), each regime carries a distinct likelihood scale $\tilde{c}_s Z_b(s)$ that scale-free messages discard; the backward rule must reconstruct those scales or silently misweight regimes.
3. **Shared backward subspaces and non-bounding ledger.** A partial goal informs only a low-rank projection of the state. Backward collapse projects onto the common subspace shared across live regimes (failing closed with `RunStatus.UNSUPPORTED` when live ranges conflict or drop linear tilts), while local node energy evaluates the labelled mixture against collapsed Gaussian edge entropies—yielding an approximate BFE with no general bound direction.

## Formal Derivation & Update Rules

### D03.1 Factor Messages, Anchored Evidence, and Rank Guards

Let $f_s(y \mid x) = \mathcal{N}(y; A_s x + b_s, V_s)$ with $W_s = V_s^{-1} \succ 0$ for $s \in \{0, \dots, K-1\}$, facing scale-free information messages $\mu_o = (\eta_o, \Lambda_o)$ on `out` ($y \in \mathbb{R}^{d_y}$), $\mu_i = (\eta_i, \Lambda_i)$ on `in` ($x \in \mathbb{R}^{d_x}$), and discrete log-message $\mu_e(s)$ on `selector`. Define the canonical Gaussian integral $Z(\eta, \Lambda) := (2\pi)^{d/2} |\Lambda|^{-1/2} \exp(\frac{1}{2}\eta^\top \Lambda^{-1}\eta)$. Exact-zero selector entries ($\mu_e(s) = -\infty$) are masked out of all component arithmetic and admission guards.

**1. Exact Message to `selector` ($s$).** Forming the joint quadratic over $(y, x)$ of $f_s \cdot \mu_o \cdot \mu_i$ gives:

$$\Lambda_J(s) = \begin{pmatrix} W_s + \Lambda_o & -W_s A_s \\ -A_s^\top W_s & A_s^\top W_s A_s + \Lambda_i \end{pmatrix}, \qquad \eta_J(s) = \begin{pmatrix} W_s b_s + \eta_o \\ -A_s^\top W_s b_s + \eta_i \end{pmatrix}$$

$$\log \mu_{\to \mathrm{sel}}(s) = \log Z\big(\eta_J(s), \Lambda_J(s)\big) - \frac{1}{2} b_s^\top W_s b_s + \frac{1}{2}\log|W_s| - \frac{d_y}{2}\log(2\pi)$$

(For the prior-mixture factor $f_s(y) = \mathcal{N}(y; m_s, V_s)$, $\Lambda_J(s) = W_s + \Lambda_o \succ 0$ and $\log \mu_{\to\mathrm{sel}}(s) = \log Z(W_s m_s + \eta_o, W_s + \Lambda_o) - \frac{1}{2}m_s^\top W_s m_s + \frac{1}{2}\log|W_s| - \frac{d}{2}\log(2\pi)$.) If any supported $\Lambda_J(s) \not\succ 0$, emit a uniform message during transient flooding.

*Anchored Relative Evidence (`src/cffg/kernels/mixture_evidence.py`):* When $\Lambda_i \succ 0$, the input log-partition cancels across regimes. Form the normalized predictive $\mathcal{N}(m_s, C_s)$ with $m_s = A_s \Lambda_i^{-1}\eta_i + b_s$ and $C_s = V_s + A_s \Lambda_i^{-1} A_s^\top = L_s L_s^\top$ (or $(m_s, V_s)$ directly for prior mixtures). Choose a common finite stop-gradient anchor $a$ (the output pseudomode clipped to the bounding box of $\{m_s\}$), and set $r = \eta_o - \Lambda_o a$, $\delta_s = m_s - a$, and $G_s = I + L_s^\top \Lambda_o L_s$:

$$u_s = G_s^{-1}\big(L_s^{-1}\delta_s + L_s^\top r\big), \qquad p_s = L_s u_s, \qquad \mathrm{score}_s = \frac{1}{2}r^\top p_s + \frac{1}{2}r^\top \delta_s - \frac{1}{2}\delta_s^\top \Lambda_o p_s - \frac{1}{2}\log|G_s|$$

Completing the square shows $\mathrm{score}_s$ drops only the $s$-independent output potential at $a$, avoiding subtraction of large canonical constants. It remains exact when $\Lambda_o$ is singular or symmetric indefinite provided $G_s \succ 0$, and preserves linear terms $\eta_o$ in $\ker(\Lambda_o)$. When $\Lambda_i$ is improper, the full joint formula above is retained because component masses carry $s$-dependent Jacobians (e.g., $1/|A_s|$).

For nearby actions under a distant goal, split the solve into
$u_0=G_s^{-1}L_s^\top r$ and $u_\delta=G_s^{-1}L_s^{-1}\delta_s$.
With $p_0=L_s u_0$ the same score is

$$\tfrac12 r^\top p_0 + \delta_s^\top(L_s^{-\top}u_0 - \tfrac12\Lambda_o L_s u_\delta)-\tfrac12\log|G_s|.$$

Center $p_0$ across regimes before the dot product. This drops a shared constant
while allowing small shifts in action to affect log odds. Subtract the anchor
from the larger of the linear prediction and offset before adding the smaller term.

**2. Collapsed Forward Message to `out` ($y$).** Because $\iint f_s(y \mid x)\mu_i(x)\,dy\,dx = \int \mu_i(x)\,dx$ is independent of $s$, forward weights depend only on the selector: $w_s = \mathrm{softmax}(\mu_e)_s$. With per-component forward moments $(m_s, C_s) = (\Lambda_f(s)^{-1}\eta_f(s), \Lambda_f(s)^{-1})$ from `linear_forward`:

$$\bar{m} = \sum_s w_s m_s, \qquad \bar{C} = \sum_s w_s\big(C_s + m_s m_s^\top\big) - \bar{m}\bar{m}^\top, \qquad \mu_{\to\mathrm{out}} = \big(\bar{C}^{-1}\bar{m},\; \bar{C}^{-1}\big)$$

*Rank guard:* Every supported component must be normalizable on
$\mathbb R^{d_y}$ for a Gaussian mixture collapse. Otherwise emit a
vacuous forward message. With proper input compute
$C_s=V_s+A_s\Lambda_i^{-1}A_s^\top$ directly.

For a singular input, first resolve its support in correlation coordinates.
Choose source coordinates $v,z$ so the incoming density is proportional to
$\exp(-\|v-g\|^2/2+h^\top z)$ and $A_s x=D v+F z$. Here $v$ denotes
the informed coordinates within one fixed component and $z$ its free ones.
Only $\operatorname{rank}(F)$ output directions are unbounded. Combining
$F$ and the finite gain in a single rank test can hide a free direction
when the source is broad or a finite gain is large.

Let $R$ have orthonormal rows spanning $\ker F^\top$. Determine the rank
with the free columns and rows equilibrated, then use the unscaled output
coordinates for $R$. A tilt requires $F^\top t=h$. If no such $t$ exists,
the integral diverges along an invisible direction. Otherwise substitute
$h^\top z=t^\top(y-b_s-Dv-\epsilon)$ before integrating out $z$ and apply
the Gaussian tilt to the remaining sources. With $C=V_s+D D^\top$ the
output is proportional to

$$
\exp(t^\top y)\,\mathcal N\big(Ry;\ R(b_s+Dg-Ct),\ R C R^\top\big).
$$

Thus $\Lambda_f=R^\top(R C R^\top)^{-1}R$ and
$\eta_f=t+\Lambda_f(b_s+Dg-Ct)$. Project the two covariance roots before
QR to avoid a large squared term in a discarded direction. Because
$RF=0$, removing a fitted multiple of $F$ from the gain with compensated
products before applying $R$ protects small perpendicular components.
Empty $R$ gives zero precision but may retain a linear tilt. The fixed-rank
derivative evaluates the quadratic at the conditional mode, avoiding
derivatives of a nonunique null-space basis.

**3. Collapsed Backward Message to `in` ($x$).** Let $(\eta_b(s), \Lambda_b(s))$ be the scale-free `linear_backward` message for regime $s$. Reconstruct the omitted output-integration constant:

$$\log \tilde{c}_s = \log \int \mathcal{N}(y; b_s, V_s)\,\mu_o(y)\,dy = \log Z(W_s b_s + \eta_o, W_s + \Lambda_o) - \frac{1}{2}b_s^\top W_s b_s + \frac{1}{2}\log|W_s| - \frac{d_y}{2}\log(2\pi)$$

$$\tilde{w}_s \propto \exp\!\big(\mu_e(s) + \log \tilde{c}_s + \log Z(\eta_b(s), \Lambda_b(s))\big)$$

Moment-match $(m_s, C_s) = (\Lambda_b(s)^{-1}\eta_b(s), \Lambda_b(s)^{-1})$ with weights $\tilde{w}_s$ as in the forward rule.

*Equilibrated subspace rank guard:* Every supported component must inform the same subspace.
For partial output information, write $\Lambda_o = D C D = B^\top B$ using
the square roots of the positive diagonal entries for $D$ and the resolved
eigenchannels of $C$ for $B$. A rounded outer product can have positive
Cholesky pivots. Check resolution in correlation units before assuming full rank.

Write $W_s=L L^\top$. Factor $B L^{-\top}P=Q R$ by column-pivoted QR.
In $U=R P^\top$ set rows beyond the source rank to zero. A second QR on
the vertical stack of $U^\top$ and $I$ gives $H^\top H=I+U U^\top$.
Then $F=H^{-\top}U L^\top$ and $G=F^\top F$. The row count is fixed
before any noise adjustment, including for rotated rank-one observations.
Test $F A_s$ before forming its Gram matrix, screening projection roundoff
relative to each row and input column. For proper output information, test $A_s$
directly. Equilibrate columns then rows and compare singular values with
$16\max(d_y,d_x)\epsilon_{\mathrm{dtype}}\sigma_{\max}$.
A failed positive-definite solve produces nonfinite evidence.

For a shared rank $r>0$, take $U$ with orthonormal columns spanning that input space.
On $v=U^\top x$, use $h_s=U^\top\eta_b(s)$ and $J_s=U^\top\Lambda_b(s)U$.
Use the previous weight formula with $Z_r(h_s,J_s)$, including $|J_s|^{-1/2}$ and the component scale.
If $\bar m,\bar C$ are the matched moments in this space, send

$$\eta=U\bar C^{-1}\bar m,\qquad \Lambda=U\bar C^{-1}U^\top.$$

All null directions stay flat. Shared diagonal rescaling changes all masses by the same Jacobian.

In the implementation, scale the columns of all live generators together by $D_x^{-1}$,
then normalize the rows individually. Pivoted QR on the stacked rows chooses a
permutation $P$ and $r$ independent columns. With $T=[I_r,\ R_{11}^{-1} R_{12}]$,
verify that every live row in pivot order is reproduced by its first $r$ entries times $T$.
The coordinates are $v=T P^\top D_x x$. Restrict with $E=D_x^{-1}P[:,1:r]$
and lift with $D_x P T^\top$, since $T P^\top D_x E=I_r$.
Keeping independent coordinates avoids rotating disparate component scales into a nearly singular precision.
In padded JAX arrays the discarded block is an independent standard normal with the same integral for every branch.
Zero columns in the lift remove it completely. Different ranges, including mixed zero and nonzero ranks, cannot use this construction.

Decompose $\eta_o=B^\top t+f$ in the same correlation coordinates, retaining
any linear term $f$ along the flat channels. Completing the square shifts
the process mean by $W_s^{-1}f$. Before the transition offset, the adjusted
linear term is $h=f+F^\top H^{-\top}(Q^\top t-U L^{-1}f)=S^\top\eta_o$
where $S=(W_s+\Lambda_o)^{-1}W_s$.
At stationarity append $h^\top A_s$ to the generator of each live branch.
It equals $\eta_o^\top A_s$ on the kernel, and the noise adjustment keeps a
tight channel from hiding a weaker tilt. If the rank increases, report `dropped_linear_term`. Rank zero across all
branches is constant only when the linear terms also vanish. The selector
still receives each component's integrated score. A discarded nonzero
direction or unresolved numerical rank instead makes the result `UNSUPPORTED`
with the responsible factor in the backward phase. This check skips startup.

#### Point observations on the mixture output

For an observed $y$ the selector receives $\ell_s=\log\mathcal N(y;A_s m+b_s,R_s+A_s P A_s^\top)$ for a normalized input $\mathcal N(m,P)$.
With strongly scaled $A_s$, constructing the predictive covariance can lose the observation noise.
Evaluate the same log density at the posterior mode $m_s$ in input coordinates,
adding $\tfrac12\log(|\Lambda_i|/|J_s|)-\tfrac12(m_s-m)^\top\Lambda_i(m_s-m)$
to the log likelihood at $m_s$ for a proper input.
A prior mixture omits the input terms. Keep the absolute log density in `gaussian_node_stats(state)[factor]['log_evidence']` and subtract a common offset for transport.
With a flat input and full column rank, integrate the likelihood over $x$ using its Gaussian partition, retaining the volume factor $1/|\det A_s|$ for square maps.

The conditional input precision and vector are $J_s=\Lambda_i+A_s^\top W_s A_s$ and $h_s=\eta_i+A_s^\top W_s(y-b_s)$.
The observed node contributes $-H(\rho)-\sum_s\rho_s[H(x\mid s,y)+E\log p(y\mid x,s)]$.
There is no differential entropy for a fixed output. Weighted emission moments use the point $y$ and the conditional input moments.
A missing row integrates out $y$ so each log likelihood and all emission counts are zero. The remaining incoming entropy terms cancel the corresponding interior edge corrections at consistency.

### D03.2 Node Free-Energy Ledger and Bound Direction

With posterior regime responsibilities $\rho_s = \mathrm{softmax}_s(\mu_e(s) + \log \mu_{\to\mathrm{sel}}(s))$ and conditional Gaussian beliefs $q(y, x \mid s) = \mathcal{N}(m_J(s), \Sigma_J(s))$ where $\Sigma_J(s) = \Lambda_J(s)^{-1}$ and $m_J(s) = \Sigma_J(s)\eta_J(s)$:

$$F_a = -H(\rho) - \sum_s \rho_s H\big[q(y, x \mid s)\big] - \sum_s \rho_s \mathbb{E}_{q \mid s}[\log f_s]$$

$$\mathbb{E}_{q \mid s}[\log f_s] = \frac{1}{2}\log|W_s| - \frac{d_y}{2}\log(2\pi) - \frac{1}{2}\Big(r_s^\top W_s r_s + \mathrm{tr}\big(W_s J_s \Sigma_J(s) J_s^\top\big)\Big), \qquad r_s = J_s m_J(s) - b_s,\quad J_s = [I,\; -A_s]$$

$F_a$ is exact for the held labelled-mixture belief. Were node beliefs fixed with exact moment consistency on the edge, replacing an edge mixture $q$ by its moment-matched Gaussian $G$ would add $H(G) - H(q) = D_{\mathrm{KL}}(q \parallel G) \ge 0$ to the edge correction; however, assumed-density BP collapses the outgoing message *before* multiplying by the facing message, so edge moments need not match the tilted local marginal and the global ledger satisfies no general upper or lower evidence bound. For instance, under $x \sim \mathcal{N}(z, 1)$ and $y \mid x, s \sim \mathcal{N}(x + s, 1)$ with equiprobable $s \in \{-1, +1\}$ at $y = 0$ (projected likelihood $\mathcal{N}(0, 2)$ on $x$), quadrature gives signed ledger errors of $-0.04167$ nats at $z = 0$ and $+0.04026$ nats at $z = 1.5$ ([test_mixture_rank.py](../../tests/test_mixture_rank.py)).

For a retained predictive pair with common covariance $\Sigma$,
$H(q_w)=\frac12\log((2\pi e)^d|\Sigma|)+I(s;x)$ by the entropy chain rule.
`Engine.gaussian_mixture_predictives(state, entropy=True)` evaluates the
[D05.2b](D05-hybrid-gfe-epistemics.md#d052b-held-binary-channel-and-selector)
interval for this outgoing cavity. Check `entropy_enclosed` before using
`entropy_lower` and `entropy_upper`. A single live mode gives its own Gaussian
entropy. Distinct covariances, more live modes or an improper predictive
leave the interval unavailable. Once histories have been projected away,
this local readout cannot recover them or certify the full D03 ledger.

---

### D03.3 Partial-Goal Rank Deficiency

When a 2D state $x = (\text{pos}, \text{vel})^\top$ evolves under $x' \sim \mathcal{N}(A x + b_s, Q)$ ($s \in \{0, 1, 2\}$) and goals observe only scalar position $g \sim \mathcal{N}(C x' + d, R)$ with $C = (1, 0)$, integrating out $x'$ gives a rank-1 backward likelihood $\mathcal{N}(g; h x + C b_s + d, S)$ along $h = C A$ with $S = R + C Q C^\top$. Projecting on the common row $h$ preserves that likelihood for earlier decisions.

Independent observation-space recursion and native `Engine.bfe` agree on the projected fixed point (`uv run python tools/partial_goal_comparison.py --native` compares first-action probabilities and total free energy against exact path enumeration):

| Horizon | Final goal | First action | Local probability | Exact probability | BFE | Exact negative log evidence | Difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0.786921 | 0.786921 | 147.417 | 147.779 | −0.362 |
| 1 | 2 | 2 | 0.842798 | 0.842798 | 217.839 | 218.524 | −0.685 |
| 2 | 0 | 0 | 0.988711 | 0.988740 | 233.928 | 241.829 | −7.902 |
| 2 | 2 | 2 | 0.969940 | 0.970204 | 417.413 | 422.725 | −5.312 |
| 15 | 0 | 0 | 0.999977 | 0.999997 | 259.076 | 319.323 | −60.247 |
| 15 | 2 | 0 | 0.999981 | 0.999996 | 764.503 | 938.724 | −174.220 |

When $(A, Q)$ are shared across actions, projecting along the scalar informative coordinate $v = h x$ gives mean $m = g - d - \mathbb{E}_p[C b_s]$ and variance $V = S + \mathrm{Var}_p(C b_s)$, corresponding to rank-1 state information $(h^\top m / V,\; h^\top h / V)$ (which spans $\mathbb{R}^2$ once combined with an earlier step's $C = (1, 0)$). Replacing future pushes $b_s$ by $\mathcal{N}(\mathbb{E}_p[b_s], \mathrm{Cov}_p(b_s))$ recovers the action switch in $O(K T)$ filter steps, though its marginal log-evidence drifts over long horizons ($-870.939$ vs. exact $-938.724$ nats at $T = 15$).

### D03.4 Exact Backward Likelihood Pullback for Switching Affine Chains

A normalized Gaussian preference $\mathcal{N}(z; y, S)$ on an affine forecast $z \sim \mathcal{N}(H x + d, R)$ integrates to an equivalent observation likelihood with summed covariances:

$$\int \mathcal{N}(z; H x + d, R)\,\mathcal{N}(z; y, S)\,dz = \mathcal{N}(y; H x + d, R + S),$$

retaining the full normalizer across state-independent directions for arbitrary rectangular or rank-deficient $H$ (direct state preferences correspond to $H = I$, $d = 0$, $R = 0$; verified against path enumeration and a 20-stage paired reference in [test_goal_numeric_lowering.py](../../tests/test_goal_numeric_lowering.py)).

To score partial goals without rank-deficiency loss over a fixed action sequence $s = (u_1, \dots, u_T)$, represent the suffix likelihood exactly in low-rank residual form $\ell(x) = \exp(c - \frac{1}{2}\|B x - v\|_2^2)$, initialized at $B \in \mathbb{R}^{0 \times d_x}$, $v \in \mathbb{R}^0$, $c = 0$:

1. **Absorb goal** $y \sim \mathcal{N}(H x + d, R)$ with $R = S S^\top$ (lower Cholesky; missing goals skip):
   $$B \leftarrow \begin{bmatrix} B \\ S^{-1} H \end{bmatrix}, \qquad v \leftarrow \begin{bmatrix} v \\ S^{-1}(y - d) \end{bmatrix}, \qquad c \leftarrow c - \sum_i \log S_{ii} - \frac{\dim y}{2}\log(2\pi)$$
2. **Pull back through transition** $x' \sim \mathcal{N}(A_{u} x + b_{u}, Q_{u})$ by factoring $T T^\top = I + B Q_{u} B^\top$:
   $$B' = T^{-1} B A_{u}, \qquad v' = T^{-1}(v - B b_{u}), \qquad c' = c - \sum_i \log T_{ii}$$

This applies to rectangular or singular $A_u$ and heterogeneous goal nullspaces. Integrating the $t = 0$ likelihood against the proper initial Gaussian prior yields the exact path likelihood $L_s = p(y_{1:T} \mid s)$. With sequence prior $\pi_s$, the joint path posterior $q_s = \pi_s L_s / Z$ ($Z = \sum_s \pi_s L_s$) satisfies the exact identity:

$$F = \mathbb{E}_q[-\log L_s] + \mathbb{E}_q[-\log \pi_s] - H(q) = -\log Z$$

### D03.5 Compact Factored Action Marginals (Shared Affine Dynamics)

When $(A_t, Q_t, C_t, R_t)$ are shared across actions and only the push $b_{tk}$ varies, the factored variational family $q(x, u) = p(x \mid u, y)\prod_{t=1}^T q_t(u_t)$ integrates out $x$ analytically. Because $f(b) = -\log p(y \mid b)$ is quadratic in stacked offsets $b$ with diagonal Hessian blocks $J_{tt}$, cross-time independence gives the exact VFE of this family:

$$F(q) = f\big(\mathbb{E}_q[b]\big) + \frac{1}{2}\sum_{t=1}^T \mathrm{tr}\!\big(J_{tt}\,\mathrm{Cov}_{q_t}(b_t)\big) + \sum_{t=1}^T D_{\mathrm{KL}}(q_t \parallel \pi_t), \qquad F(q) + \log p(y) = D_{\mathrm{KL}}\!\left(\prod_t q_t \,\middle\|\, p(u \mid y)\right)$$

Using Kalman innovation covariances $S_t$, gains $K_t$, centered goals $z_t = y_t - d_t$, and $D_t = A_{t+1}(I - K_t C_t)$, a backward pass accumulates $(J_{tt}, h_t)$ from zero terminal suffix terms:

$$J_{tt} = C_t^\top S_t^{-1} C_t + D_t^\top J_{t+1,t+1} D_t, \qquad h_t = C_t^\top S_t^{-1} z_t + D_t^\top\Big[h_{t+1} - J_{t+1,t+1}\big(A_{t+1} K_t z_t + \mathbb{E}_{q_{t+1}}[b_{t+1}]\big)\Big]$$

A forward pass with filtered prefix mean $m_{t-1}$ updates each marginal by exact coordinate descent:

$$\log q_t(k) = \log \pi_t(k) + b_{tk}^\top\big(h_t - J_{tt} A_t m_{t-1}\big) - \frac{1}{2}b_{tk}^\top J_{tt} b_{tk} - \log Z_t$$

### D03.6 Adjacent Action Pairs and Width-$w$ Cliques (`Engine.plan_hybrid`)

Factored marginals cannot express anticorrelated sequential maneuvers (e.g., "push left then right, or right then left"). Replacing $\prod_t q_t(u_t)$ with a first-order Markov chain $q(x, u) = p(x \mid u, y)\prod_{t=1}^T K_t(u_t \mid u_{t-1})$ yields:

$$F(q) = \mathbb{E}_q\!\left[-\log p(y \mid u) + \sum_{t=1}^T \log \frac{K_t(u_t \mid u_{t-1})}{\pi_t(u_t)}\right], \qquad F(q) + \log p(y) = D_{\mathrm{KL}}\big(q(u) \parallel p(u \mid y)\big)$$

- **Forward evaluation:** Propagate the conditional mean and covariance of the Kalman state mean across action histories given $u_t$ via the law of total covariance; each step's innovation score adds the trace of this history spread to the standard Kalman innovation quadratic.
- **Backward-forward $O(T K^2)$ coordinate update:** Subtracting the prior-mean reference trajectory leaves predicted-mean displacement $z_{t+1} = D_t z_t + d_k$ ($D_t = A_t(I - G_t C_t)$, centered push $d_k$). Conditional on $u_t = j$, the future value quadratic $V_{tj}(z) = \frac{1}{2}z^\top J_t z + \ell_{tj}^\top z + c_{tj}$ recurses backward by adding:
  $$\sum_k K_{t+1}(k \mid j)\!\left[V_{t+1,k}(D_t z + d_k) + \log \frac{K_{t+1}(k \mid j)}{\pi_{t+1}(k)}\right]$$
  Because $J_t$ is shared across histories, prefix covariance cancels in row normalization, giving the exact row best response $K_t(k \mid j) \propto \pi_t(k)\exp[-V_{tk}(\mu_j + d_k)]$ where $\mu_j = \mathbb{E}[D_{t-1} z_{t-1} \mid u_{t-1} = j]$ ($\mu = 0$ at $t = 1$).
- **Delayed-coordination gap & width-$w$ cliques:** In a 3-step coordinate-swapping plant where observations induce $p(s_1, s_2, s_3 \mid y) \propto \exp(-\beta s_1 s_3)$ with $s_t \in \{\pm 1\}$ and $\beta = 9/11 < 1$, adjacent pairs are independent while endpoints oppose with probability $1/(1 + e^{-2\beta}) \approx 0.83704$. By Pinsker's inequality ($\sum_{i \in \{1,3\}} \frac{1}{2}m_i^2 + \beta m_1 m_3 \ge 0$ for $\beta < 1$), *every* first-order Markov approximation collapses to uniform ($0.5$ opposition, unavoidable gap $\log\cosh\beta \approx 0.30292$ nats). Generalizing the row index to a suffix $h$ of length $w - 1$ ($h' = \mathrm{suffix}_{w-1}(h, k)$, entropy $\sum_h q(h) H(K_t(\cdot \mid h))$) scales as $O(T K^w)$ and closes the 3-step swap gap completely at $w = 3$ ($0.8370395293$).

### D03.7 Bounded discrete conditioning

Identify categorical equality legs. Let $\phi_f$ be each remaining discrete
potential, including hard evidence. The Gaussian forest splits into components
$r$ whose incident selectors are $D_r$. Conditional independence gives

$$
 Z=\sum_s\prod_f\phi_f(s_f)\prod_r \exp[-F_r(s_{D_r})].
$$

Min-fill elimination connects each bag to the later bag covering its surviving
variables. First replace products by AND and sums by ANY. Collect and distribute
on this tree give exactly the projection of global support onto each bag.
The log-zero predicate runs in the input dtype before numeric promotion. Thus a
tiny positive row still requires certification even if its eventual weight
underflows. A globally excluded row has no Gaussian conditional.

For each supported row use ordinary two-pass Gaussian inference. Its signed
factor and interior edge owners sum to $F_r=-\log Z_r$. Observed coordinates
contribute density and have zero conditional entropy. The solve count is at most
$\sum_r\prod_{i\in D_r}K_i$, plus the discrete table work. Purely discrete graphs
omit this step. Log-sum-exp calibration of the augmented potentials gives the
partition and normalized bag marginals $q_B$.

The running-intersection property gives the joint posterior as the product of
bag marginals divided by one separator marginal per tree edge on its support.
Taking expectations of the log of that identity yields the exact signed account

$$
 -\log Z = \sum_f E_q[-\log\phi_f] + \sum_r E_q[F_r]
           - \sum_B H(q_B) + \sum_{(B,C)} H(q_{B\cap C}).
$$

For a requested pair, condition on the union of the relevant selector scopes.
Between components $V_{ab\mid s}=0$. Within a tree, a separating wire $z$ gives
$V_{ab\mid s}=V_{az\mid s} V_{zz\mid s}^{-1} V_{zb\mid s}$ from centered node
statistics. A point separator gives zero directly. Equality copies propagate
the same covariance. Averaging gives

$$
 V_{ab}=E_s[V_{ab\mid s}]+\operatorname{Cov}_s(m_{a\mid s},m_{b\mid s}).
$$

The second term can be nonzero even for distinct Gaussian components.
`Engine.condition_discrete` and its joint queries preflight their own scopes.
Empty support yields infinite free energy. A failed certificate produces no
posterior. Ordinary BP retains its projected objective.
See `tests/test_separator.py` and `tests/test_factored_separator.py`.

### D03.8 Switched affine factors

For $m\ge 1$, `gaussian_switched_affine` represents
$y=b_s+\sum_{i=0}^{m-1}A_{s,i} x_i+\epsilon_s$ with $\epsilon_s\sim\mathcal N(0,Q_s)$.
The matrix concatenates columns in numeric role order `x0`, `x1`, …, even when widths differ.
Independent inputs give block diagonal precision on $x=[x_0,\dots,x_{m-1}]$.
D03.1 and D03.2 give the selector likelihood, joint moments and energy.
Charge each interior edge entropy once.

For a message to input $i$, eliminate all other parents and the child
by [D20 §1](D20-multiparent-gaussian-affine.md#1-output-space-cavity-elimination-and-nullspace-projection-gaussian_affine)
separately in each mode. Use the unsquared whitened residual rows to test
for a common informative subspace **on this edge**. For example, joint
maps $[a,1]$ and $[a,-1]$ have different row spaces but project compatibly
for either scalar input when $a\ne0$. Incompatible live images at the fixed
point give a named refusal. Exact conditioning can still solve conditional forests.

For one mode write $H$ for the target block, $S,d,W,t,B$ as in D20 §1
and $J$ for the outgoing precision restricted to common coordinates.
At the component center $m_s$ in the original coordinates set $r=d-Hm_s$.
The relative log weight is the selector log mass minus half of

$$
\log|S|+\log\det{}^+(B^\top S^{-1}B)+\log|J|
 +(r+St)^\top W(r+St)-2r^\top t-t^\top S t .
$$

Mode-independent terms cancel. If $B$ is rescaled to reveal rank, retain
the column log volumes. Integrating a flat scalar through coefficient $a_s$
contributes $1/|a_s|$. Evaluate the residual at its center before squaring
to avoid subtracting large log masses after a translation.

At fixed rank the chart and its center stay fixed when differentiating
the minimized residual. For joint precision $K$ and covariance $C$,
$M=(C_{ii})^{-1}$ gives the marginal precision on leg $i$. Subtract its
incoming natural parameters to obtain the outgoing ones. The determinant
term from eliminating all other legs is $\log|K|-\log|M|+\log|Q_s|$.
Evaluate the remaining square at the conditional mean
$\mu+C_{:i}M(m_s-\mu_i)$, omitting the target cavity. The envelope theorem
removes derivatives of that optimizer. This avoids differentiating an
arbitrary basis for the null space of a partial observation.

Each measured parent contributes an affine shift, with its columns zeroed
in the free system. Identity padding contributes zero log determinant.
Exclude every fixed coordinate from entropy and restore its point mean and
zero covariance before forming moments. A missing parent stays free.

For centered component MNIW, write $z=[y,x_0,\dots,x_{m-1}]$, $m_s=E[z\mid s]$ and
$V_s=\mathrm{Cov}(z\mid s)$. With path weight $w$ and conditional
responsibility $\rho_s$, accumulate the augmented moment

$$
w\rho_s\begin{bmatrix}V_s+m_sm_s^T&m_s\\m_s^T&1\end{bmatrix}.
$$

The learner receives the mean and covariance separately to retain small
spread after large translations. For an observed transition into $s$ under
a pinned path, $\rho_s=1$. The applied command enters this update even on
override. Planning produces no count.

Rolling windows that declare a shared gain selector score each live regime
before collapse. For conditional scores $F_s$ and command means $\bar u_s$,
the proposal is $\sum_s w_s\bar u_s$ with $w_s\propto q_s\exp(-F_s)$.
The reported score $-\log\sum_s q_s\exp(-F_s)$ equals the weighted scores
plus $\mathrm{KL}(w\|q)$. The underlying approximation still applies,
including interval EP. This command estimates a posterior mean. The mode
of a discretized action density may have a different magnitude.
`tests/test_switched_affine.py`, `tests/test_switched_parents.py` and `tests/test_switched_control.py` check
these identities against conditional integration, a grid, and restart.

### D03.9 Joint transition and regression credit

Let $\alpha_{ji}$ be the pre-reading concentration for destination $j$
given source $i$, $N_i=\sum_j\alpha_{ji}$ and $T_{ji}=\alpha_{ji}/N_i$.
For one transition, integrating over its Dirichlet column gives $T_{ji}$.
The ordinary variational factor consumes $E[\log T_{ji}]$. These generally
give different weights even in the absence of evidence.

For each possible pair, clamp its source and replace that conditional
column by a point at $j$. The resulting score $F_{ji}$ excludes the prior
cost of that pair. The forecast and filtered responsibilities are

$$
Z=\sum_{ji} q_i T_{ji}\exp(-F_{ji}),\qquad
J_{ji}=q_i T_{ji}\exp(-F_{ji})/Z.
$$

For the current boundary the signed rows obey
$$
-\log Z = \sum_{ji} J_{ji}F_{ji}
          + \sum_{ji:J_{ji}>0}J_{ji}\log\frac{J_{ji}}{q_i T_{ji}} .
$$
Substitution of $J$ cancels the conditional costs. The `projected` filter
receipt pools each conditional owner with weights $J$ and records the
second sum once as `regime_kl`. This identity survives a previous moment
projection. It makes no claim of exactness against unmerged histories.

Record $-\log Z$ before updating any parameter. It is a predictive log
loss when the conditional scores are exact negative log likelihoods.
The same approximation as the branch solves applies otherwise. Merge
only after conditioning. If $z=[x',x,u,1]^\top$, the increment of the
augmented MNIW moment matrix for $j$ is
$\sum_i J_{ji} E[zz^\top\mid i,j,y,u]$. The applied input
is constant in that expectation. The incremental sample mass is
$\sum_i J_{ji}$. Centered updates realize these identities without
subtracting two large uncentered moments.

With $h_i=\sum_j J_{ji}$ the conditional score on column logits is
$J_{:i}-h_i T_{:i}$. Withhold the transition count on a zero score,
including a deterministic column or evidence about the source alone.
Withhold both updates on a missing reading. For an informative stationary
column, adding $J_{:i}$ to $\alpha_{:i}$ is a fractional projection.
The exact posterior is a mixture of the unchanged column (weight
$1-h_i$) and single-count posteriors (weights $J_{ji}$). Its mean and
the projected mean are respectively

$$
T_{:i}+\frac{J_{:i}-h_iT_{:i}}{N_i+1},\qquad
T_{:i}+\frac{J_{:i}-h_iT_{:i}}{N_i+h_i}.
$$

This discrepancy is separate from merging Gaussian histories. Future cues
can change path responsibilities and conditional moments. Immediate
learning freezes both, delayed reweighting revises only responsibilities,
and smoothing revises both. `tests/test_regime_learning.py` checks the three
targets against complete trajectory conditioning with the same sequence of
pre-reading parameters, and isolates early merging with a frozen plant.
A publication clock stores the folded statistics until their deadline.
It leaves the original pair weights fixed. `tests/test_switched_replay.py`
compares that boundary with full switching paths and replays a serialized event tape.

## Scope & Executable Anchors

- **Mixture Collapse & Rank Guards:** `tests/test_mixg.py` (quadrature moments/energy, backward weight-trap regression, entropy correction sign), `tests/test_mixture_collapse.py` (multidimensional collapse, overflow, zero-support masking), `tests/test_mixture_evidence.py` (anchored relative evidence, nullspace linear terms, indefinite $\Lambda_o$, improper-input Jacobians), `tests/test_mixture_rank.py` (equilibrated subspace rank in `float32`/`float64`), `tests/test_switching_kf.py` (exact path enumeration & IMM smoother parity).
- **Hybrid Goal Planning:** `tests/test_hybrid_planning.py` & `tests/hybrid_planning_fixture.py` (rank-1 partial-goal fixed-point behavior), `tools/partial_goal_comparison.py` & `tools/partial_goal_comparison_check.py` (horizon 1/2/15 benchmarks), `tests/test_hybrid_goal_planning.py` (`D03.4` exact pullback), `tools/compact_goal_score.py` (`D03.5` factored marginals), `tools/paired_goal_score_check.py` & `tests/test_hybrid_goal_paired.py` (`D03.6` Markov and width-$w$ cliques up to $T = 30$).
