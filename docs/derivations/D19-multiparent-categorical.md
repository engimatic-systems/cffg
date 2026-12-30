[← Back to Derivations Index](README.md)

# D19 — Multi-Parent Categorical Conditionals

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `noisy_max` (ordinal Noisy-MAX / Noisy-OR), `additive_logit` (multi-parent softmax) |
| **Objective / Bound Contract** | `noisy_max`: exact sum-product & BFE ($-\log Z$) on trees; `additive_logit`: shifted Jensen upper bound on local energy and on calibrated tree negative log evidence |
| **Code & Test Anchors** | `tests/test_multiparent_discrete.py`, `kernels/logit_tilt.py`, `tests/test_logit_bound.py` |

## Plain-English Intuition

A dense conditional probability table $p(y \mid x_1, \dots, x_m)$ over child cardinality $C$ and $m$ categorical parents of cardinalities $K_1, \dots, K_m$ requires $O\!\left(C\prod_{j=1}^m K_j\right)$ entries and contractions, scaling exponentially with parent count. These factors contract separate parent messages without building that table.

1. **Ordinal Noisy-MAX (`noisy_max`)** combines independent maxima with prefix and suffix distributions in $O(C\sum_j K_j)$ work.
2. **Additive logits (`additive_logit`)** adjusts a distribution over each parent for every possible child. Evidence for one cause changes how much of the observation the other causes need to explain. Each iteration costs $O(C^2 m\max_j K_j)$ per member with rectangular padding.

## Formal Derivation & Update Rules

### 1. Ordinal Noisy-MAX (`noisy_max`)

Let $Y = \max(L, Z_1, \dots, Z_m) \in \{0, \dots, C-1\}$, where the leak $L \sim p_L$ and causes $Z_j \mid (x_j = s) \sim T_j(:, s)$ are conditionally independent given parent states $x_1, \dots, x_m$.

- **Forward max-convolution:** Two independent ordinal PMFs $p, g$ with cumulative sums $P_k = \sum_{i \le k} p_i$ and $G_k = \sum_{i \le k} g_i$ ($P_{-1} = 0$, breaking ties in favor of $p$) have maximum PMF
  $$
  (p * g)_k = p_k G_k + g_k P_{k-1}.
  $$
  Contract each parent column block against its incoming cavity message, $q_j = T_j m_{\mathrm{in}, j}$, and fold $*$ left-to-right starting from $p_L$ to obtain the outgoing child message $m_{a \to Y}$ while caching prefix distributions.
- **Reverse likelihood pullback:** Given an outgoing child cavity likelihood $h$ and the combined PMF $p$ of all *other* causes (assembled in one reverse suffix pass alongside the cached prefixes), pulling $h$ back through $\max(\cdot, \text{others})$ yields
  $$
  H_k^{(j)} = h_k P_k^{(-j)} + \sum_{i > k} h_i p_i^{(-j)}, \qquad
  m_{a \to x_j} = T_j^\top H^{(j)}.
  $$

All mass additions execute in log space, preserving exact structural zeros (`-inf` log mass) and **never dividing by cumulative probabilities** (so zero-support prefixes never trigger `0 / 0`).

For incoming messages $d_i$, the exact local distribution is $Q=p\prod_i d_i/Z_a$.
Its Bethe contribution $-H(Q)-E_Q\log p=\sum_i E_{Q_i}\log d_i-\log Z_a$ follows from the above contractions.

### 2. Conditional shifted Jensen bound (`additive_logit`)

Write $p_y(x)=\operatorname{softmax}_y(b+\sum_j W_j(:,x_j))$. Normalize the parent cavities $d_j$ on their support, put $d(x)=\prod_j d_j(x_j)$ and let $d_0$ be the child cavity. Restrict the node belief to
$Q(y,x)=s_y q(x\mid y)$, with $q(x\mid y)=\prod_j q_{jy}(x_j)$.
For each $y$ suppress the label on $q_j$ and introduce $T(x)=\sum_j u_j(x_j)$. Jensen gives

$$
-E_q\log p_y=E_q\log(e^T/p_y)-E_q T
\le \log E_q(e^T/p_y)-E_q T .
$$

Add $-H(Q)$ and average the cost over $s$. This defines the node upper bound $F_a^+$ before any cavity or edge terms. For the message update subtract $E_Q\log(d_0d)$, the linear term enforcing consistency with neighboring edges.

#### Stationarity and outgoing messages

Set $r\propto q e^T/p_y$. The derivative in $u_j$ vanishes exactly when $r_j=q_j$. On active levels the derivative of $\log E_q(e^T/p_y)$ in $q_j$ is then $r_j/q_j=1$, constant under normalization. The entropy, shift and cavity terms therefore give $q_j=d_j e^{u_j}$ in the gauge $\sum_x d_j(x)e^{u_j(x)}=1$. Substitution yields the conditional cost

$$
G_y = \log\sum_x d(x)e^{2T(x)}/p_y(x)
    = \log\sum_{x:d(x)>0}\frac{q(x\mid y)^2}{d(x)p_y(x)}.
$$

Equivalently this is order-two Rényi divergence to the normalized $dp_y$ minus $\log E_d p_y$. In particular $e^{-G_y}\le E_d p_y$ by Cauchy–Schwarz. The gradient in free log shifts (normalizing at evaluation) is $2(r_j-q_j)$, so the reduced problem has precisely the required active stationarity equations. Optimizing the remaining child simplex gives

$$
s_y\propto d_0(y)e^{-G_y},\qquad
m_{a\to y}(y)\propto e^{-G_y},\qquad
m_{a\to j}(x_j)\propto\sum_y s_y e^{u_{jy}(x_j)}.
$$

The parent message is the conditional mixture marginal with its cavity removed. Re-evaluation with the same cavities gives the executable node term

$$
F_a^+=\sum_y s_y\left(\log s_y+G_y+\sum_j E_{q_{jy}}\log d_j\right).
$$

For both D19 factors add $+H(Q_e)$ once per internal Forney edge. With consistent marginals on a sum-product tree, local beliefs induce a global joint with exactly the Bethe entropy. Thus the bound survives summation and upper-bounds physical negative log evidence. A tree of exact updates alone gives equality. On loops or before calibration the ledger asserts only the local direction.

#### Compact coordinate solve

For each competing child label $z$ let $A_{jz}(x)=W_j(z,x)-W_j(y,x)$ and $\operatorname{LSE}$ denote log-sum-exp. Expanding the reciprocal softmax gives

$$
M_{jz}=\operatorname{LSE}_x(\log d_j(x)+2u_j(x)+A_{jz}(x)),\quad
h_z=b_z-b_y+\sum_j M_{jz},\quad G_y=\operatorname{LSE}_z h_z.
$$

With other coordinates fixed the unlogged objective is a sum of positive coefficients times $q_j(x)^2/d_j(x)$. Its exact conditional minimum has log tilt
$v_j(x)=-\operatorname{LSE}_z(h_z-M_{jz}+A_{jz}(x))$ plus the gauge constant.
This formula extends to a zero-cavity level without division. Its probability remains exactly zero. Discard padding and pin inactive shift coordinates to zero in the solve.

For $\Delta_j=v_j-u_j$, $r_j=q_j e^{-\Delta_j}/E_{q_j}e^{-\Delta_j}$. The directional derivative is minus twice the sum of the two directed KL divergences between each $q_j$ and $r_j$. The parallel step $\alpha=1/(2m)$ has a descent guarantee. Renormalizing the trial tilts gives

$$
G(u+\alpha\Delta)-G(u)=
\log E_r e^{\sum_j\Delta_j/m}
-2\sum_j\log E_{q_j} e^{\Delta_j/(2m)}
\le -\frac1m\sum_j\log E_{q_j} e^{-\Delta_j}
-2\sum_j\log E_{q_j} e^{\Delta_j/(2m)}\le0.
$$

The first inequality uses Hölder and $E_{r_j}e^{\Delta_j}=1/E_{q_j}e^{-\Delta_j}$. Jensen gives the second. A secant trial capped at $1/\sqrt{\epsilon}$ backtracks to this safe step. Score comparisons allow $4\epsilon(m+|G|)$ for summation roundoff. The fit requires $\|\Delta\|_\infty\le64\epsilon(1+\|u\|_\infty)$ on active levels. Nonfinite arithmetic and exhausted budgets propagate separately through the registered execution result.

The old static minorant $f=\prod_j\operatorname{softmax}_y(b+mW_j)^{1/m}\le p_y$ supplies the initial $q=df/E_d f$. Then $e^G=E_d(f^2/p_y)/(E_df)^2\le1/E_d f$. This compares costs for fixed cavities. It gives no universal guarantee of smaller marginal errors or a unique optimum. At isolated regular roots, autodiff solves the gauge-fixed residual linearization per child (a dense system of order $m\max_j K_j$ only for derivatives).

## Scope & executable checks

A clamped child still has a product conditional belief. Its marginal **response** to changing another parent is coupled through $h_z$. The explicit joint readout expands that belief on request. Assignment scoring uses the physical selected logits. Ordinary updates and energy never construct the joint table.

The following are competing-cause probabilities and negative log evidences (nats) from `tests/test_logit_bound.py`. Each triple is **exact / static Hölder / adaptive**. The asymmetric case enumerates $2\times3\times4$ inputs and three outputs. The sixteen binary inputs have prior $0.1$ and response $\sigma(2k-4)$ at count $k$. The independent test control uses the 17 coefficients of $\prod_i(1-p_i+p_i z)$.

| Inputs | First cause | Competing marginal | Negative log evidence |
|---|---|---|---|
| Asymmetric | Free | .36209 / .39906 / .37660 | 1.72570 / 2.41800 / 1.83887 |
| Asymmetric | Confirmed | .29340 / .39906 / .29312 | .51078 / 1.55545 / .52113 |
| Asymmetric | Ruled out | .43231 / .39906 / .43351 | 2.26741 / 2.69458 / 2.27140 |
| Sixteen | Free | .16444 / .12498 / .16736 | .98702 / 3.56778 / 1.38802 |
| Sixteen | Confirmed | .13679 / .12498 / .13992 | .48965 / 3.34479 / .65698 |
| Sixteen | Ruled out | .16988 / .12498 / .17154 | 1.06131 / 3.59592 / 1.45929 |

`tests/test_multiparent_discrete.py` checks independent tree and loopy contractions, physical assignment scores, sparse inputs and a wide child. `tests/test_logit_bound.py` also checks stationary marginals of $r$, derivatives, float32 and float64, host/device replay, reserved growth and explicit exhaustion.
