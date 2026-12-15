[← Back to Derivations Index](README.md)

# D13a — Exact Zero-Noise Coordinatewise Neural Activations

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `interval_potential`, `interval_activation` (bounded interval-forest runtime) |
| **Objective / Bound Contract** | Exact sum-product inference and exact Bethe free energy ($F[q_x^*] = -\log Z$) on acyclic interval forests |
| **Code & Test Anchors** | `tests/test_neural_delta_derivation.py`, `tests/test_interval_messages.py`, `tests/test_interval_forest.py` |

## Plain-English Intuition

Unlike [D13](D13-adaptive-nonlinear-gaussian.md), which requires strictly positive observation noise $V \succ 0$, a deterministic neural activation $y = f(x)$ has **zero intrinsic noise**: output uncertainty arises purely from stretching and compressing input uncertainty across space. For example, suppose $X \sim \operatorname{Uniform}(-2, 2)$ passes through a bend at $0$ that halves negative inputs ($s^- = 1/2$) and doubles positive inputs ($s^+ = 2$). Half the probability mass compresses into $[-1, 0]$ (giving output mean $3/4$ and variance $109/48$ across $[-1, 4]$), while observing $Y \in [-0.5, 1]$ pulls back deterministically to $X \in [-1, 0.5]$ with exact event probability $3/8$.

Because each strictly monotone two-slope coordinate map is piecewise affine and invertible, **independent piecewise-constant interval potentials form an exact closed family** under pushforward, pullback, and pointwise multiplication once intervals are refined at activation knots and pulled-back boundaries. Evaluating the node differential entropy against the graph's deterministic transition measure $dx\,\delta_{f(x)}(dy)$ avoids undefined ambient $(x, y)$ Lebesgue densities and yields an exact tree Bethe free energy equal to $-\log Z$.

## Formal Derivation & Update Rules

### 1. Coordinatewise Two-Slope Bijection and Interval Closure

For equal finite input and output dimension $d$, each coordinate $i \in \{1, \dots, d\}$ applies an independently parameterized two-slope bijection with finite knot $t_i$, offset $b_i$, and strictly positive slopes $s_i^-, s_i^+ > 0$:

$$
f_i(x_i) = b_i + s_i^-\min(x_i - t_i, 0) + s_i^+\max(x_i - t_i, 0), \qquad
J(x) = \prod_{i=1}^d s_i(x_i) > 0 \quad \text{a.e.}
$$

Ordinary affine scaling is the special case $s_i^- = s_i^+$. Nonnegative factorized piecewise-constant interval potentials (retaining absolute scale for evidence accounting, with unit potential $1$ serving as a vacuous message) are closed under $f$, $f^{-1}$, and multiplication after splitting intervals at knots $t_i$ and pulled-back interval endpoints. Single knots and interval endpoints carry zero mass under continuous Lebesgue laws.

### 2. Sum-Product Messages

Equip the input with Lebesgue measure $dx$ and the directed transition kernel $K(x, dy) = \delta_{f(x)}(dy)$. Given an incoming input potential $u(x)$ and an incoming output likelihood $v(y)$, change of variables in output interval mass and integration against $\delta_{f(x)}(dy)$ give the exact outgoing messages:

$$
m_{f \to y}(y) = \frac{u\!\left(f^{-1}(y)\right)}{J\!\left(f^{-1}(y)\right)}, \qquad
m_{f \to x}(x) = v(f(x)).
$$

An uninformative output likelihood ($v \equiv 1$) pulls back to a unit backward message $m_{f \to x} \equiv 1$, whereas a flat unit input potential ($u \equiv 1$) pushes forward to a step potential $1 / s_i^\pm$ reflecting the local Jacobian compression on each side of the knot.

### 3. Reference Measure and Tree Bethe Free Energy

When $0 < Z = \int u(x)\,v(f(x))\,dx < \infty$, the normalized input belief is $q_x(x) = \frac{u(x)\,v(f(x))}{Z}$ and the output belief is its pushforward $q_y = f_\# q_x$, with $q_y(y) = q_x(f^{-1}(y)) / J(f^{-1}(y))$.

Differential entropy on the joint space $\mathbb{R}^d \times \mathbb{R}^d$ against ambient $2d$-dimensional Lebesgue measure is undefined because $(x, f(x))$ lives on a $d$-dimensional graph manifold. Measuring the joint node belief against the reference measure $dx\,K(x, dy)$ gives density $q_x(x)$ in the input chart — or equivalently $-H(q_y) + \mathbb{E}_{q_x}[\log J]$ in the output chart — so the deterministic activation node contributes $-H(q_x)$ with zero internal energy.

On the two-edge tree $u \text{ --- } x \text{ --- } f \text{ --- } y \text{ --- } v$:
- Unary nodes contribute $\big(-H(q_x) - \mathbb{E}_{q_x}[\log u]\big)$ and $\big(-H(q_y) - \mathbb{E}_{q_y}[\log v]\big)$,
- Activation node $f$ contributes $-H(q_x)$, and
- Degree-two interior Forney edges ([Part I, Eq. 6](https://biaslab.github.io/pdf/arxiv/2306.08014.pdf); Part II, Eq. 1) add $+H(q_x) + H(q_y)$.

Summing all five contributions cancels the pushforward entropy $-H(q_y) + H(q_y)$ and one copy of $-H(q_x) + H(q_x)$, yielding

$$
F[q_x] = \int q_x(x)\log\frac{q_x(x)}{u(x)\,v(f(x))}\,dx, \qquad F[q_x^*] = -\log Z.
$$

Independent coordinates sum their entropies and $\log Z$ values directly.

## Scope & Executable Anchors

- **Domain & failure classification:**
  - *Excluded:* coordinate mixing (dense weight matrices), rank loss (e.g., zero negative ReLU slope $s_i^- = 0$), coupled multi-coordinate potentials, and atomic Dirac observations.
  - *Support & precision guards:* zero-volume support reports infeasible ($F = +\infty$); $Z = \infty$ leaves the belief improper; distinct transformed endpoints that collapse to zero width in working float32/float64 precision raise an explicit arithmetic resolution failure rather than silently dropping mass.
- **Executable verification:**
  - `tests/test_neural_delta_derivation.py` — verifies the opening $\operatorname{Uniform}(-2, 2)$ two-slope example (pushforward mean $3/4$, variance $109/48$, indicator observation probability $3/8$, both outgoing messages, and all five signed tree ledger terms), affine $s^- = s^+$ control, empty and improper supports, and a 32-dimensional factorized product in float32 and float64.
  - `tests/test_interval_messages.py` & `tests/test_interval_forest.py` — verify serialized interval-variable reconstruction, separate node/boundary/separator public ledger terms, and post-propagation consistency across every edge integral in each tree.
