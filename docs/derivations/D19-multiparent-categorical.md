[← Back to Derivations Index](README.md)

# D19 — Multi-Parent Categorical Conditionals

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `noisy_max` (ordinal Noisy-MAX / Noisy-OR), `additive_logit` (multi-parent softmax) |
| **Objective / Bound Contract** | `noisy_max`: exact sum-product & BFE ($-\log Z$) on trees; `additive_logit`: Hölder upper bound ($-\log\tilde{Z} \ge -\log Z$) on trees |
| **Code & Test Anchors** | `tests/test_multiparent_discrete.py` |

## Plain-English Intuition

A dense conditional probability table $p(y \mid x_1, \dots, x_m)$ over child cardinality $C$ and $m$ categorical parents of cardinalities $K_1, \dots, K_m$ requires $O\!\left(C\prod_{j=1}^m K_j\right)$ entries and contractions, scaling exponentially with parent count. `D19` provides two structured multi-parent factors that assign each parent its own graph edge and contract in linear $O\!\left(C\sum_{j=1}^m K_j\right)$ time:

1. **Ordinal Noisy-MAX (`noisy_max`):** Models a child severity $Y = \max(L, Z_1, \dots, Z_m)$ as the maximum of a baseline leak $L$ and independent parent-triggered severities $Z_j$ (reducing to Noisy-OR at $C = 2$). Tracking the distribution of the running maximum forward — and pulling likelihoods back by splitting whether a parent caused the maximum or was overtaken by a larger sibling — computes **exact** sum-product messages without enumerating joint parent tuples.
2. **Additive Categorical Logits (`additive_logit`):** Models $p(y \mid x) = \operatorname{softmax}_y\!\big(b(y) + \sum_{j=1}^m W_j(y, x_j)\big)$. Allocating a $1/m$ share of the log-partition normalizer to each parent via Hölder's inequality produces a factored, pointwise subnormalized potential $\tilde{f}(y, x) \le p(y \mid x)$ that preserves linear message complexity and guarantees a rigorous upper bound $-\log\tilde{Z} \ge -\log Z$ on acyclic graphs.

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

### 2. Additive Categorical Logits via Hölder Factorization (`additive_logit`)

For physical conditional $p(y \mid x) = \operatorname{softmax}_y\!\left(b(y) + \sum_{j=1}^m W_j(y, x_j)\right)$, assign equal shares $a_j = 1 / m$ ($\sum_{j=1}^m a_j = 1$) and define per-parent log factors

$$
h_j(y, x_j) = a_j \log \operatorname{softmax}_y\!\left(b + \frac{W_j(:, x_j)}{a_j}\right), \qquad
\tilde{f}(y, x) = \exp\!\left(\sum_{j=1}^m h_j(y, x_j)\right).
$$

Writing $u_j(y) = \exp\!\big(b(y) + W_j(y, x_j) / a_j\big)$, Hölder's inequality on the denominator gives

$$
\sum_{y=0}^{C-1} \prod_{j=1}^m u_j(y)^{a_j} \le \prod_{j=1}^m \left(\sum_{y=0}^{C-1} u_j(y)\right)^{a_j}
\implies \tilde{f}(y, x) \le p(y \mid x) \quad \forall\,(y, x),
$$

with equality iff the normalized component distributions $\operatorname{softmax}_y(b + m W_j(:, x_j))$ agree across all parents $j$. Because $\tilde{f}(y, x)$ may be strictly subnormalized ($\sum_y \tilde{f}(y, x) < 1$), **it must never be renormalized per parent tuple** — doing so would both break the $O(C\sum_j K_j)$ factorization and destroy the partition inequality.

Each parent $j$ contracts its own states into a child log-summary $\ell_j(y) = \log\sum_{x_j} \exp\!\big(h_j(y, x_j)\big)\,m_{\mathrm{in}, j}(x_j)$. Summing $\sum_{j=1}^m \ell_j(y)$ yields the child log-message, while combining exclusive prefix/suffix sums $\sum_{r \ne j} \ell_r(y)$ with the child cavity and contracting over $y$ yields each parent message in $O\!\left(C\sum_{j=1}^m K_j\right)$ total work.

### 3. Bethe Node Free Energy and Evidence Bounds

For either executable potential $f \in \{f_{\mathrm{noisy\_max}},\, \tilde{f}\}$ facing incoming edge messages $d_i$, the tilted node belief $q_a = f\prod_i d_i / Z_a$ yields the node Bethe contribution

$$
F_a = -H(q_a) - \mathbb{E}_{q_a}[\log f] = \sum_i \mathbb{E}_{q_i}[\log d_i] - \log Z_a,
$$

evaluated directly from the linear-time forward/reverse marginals $q_i$ and local log-partition $\log Z_a$, paired with standard $+H(q_e)$ interior Forney edge entropies. On acyclic graphs:
- **`noisy_max`** satisfies $F = -\log Z$ **exactly**.
- **`additive_logit`** satisfies $\tilde{Z} \le Z$ and therefore upper-bounds true negative log-evidence: $F = -\log\tilde{Z} \ge -\log Z$ (whereas loopy Bethe stationary points carry no global inequality direction).

## Scope & Executable Anchors

- **Approximation trade-off for `additive_logit`:** Exact when component logit columns match; strongly opposing parent columns produce subnormalization slack that conservatively raises $-\log\tilde{Z}$ and shifts approximate marginals relative to the dense softmax CPT.
- **Executable verification:**
  - `tests/test_multiparent_discrete.py` — verifies exact `noisy_max` parity and `additive_logit` upper-bound direction against brute-force joint parent-tuple enumeration on trees and shared-parent two-child loopy graphs, including sparse zero-mass cavities and float32/float64 precision checks.
