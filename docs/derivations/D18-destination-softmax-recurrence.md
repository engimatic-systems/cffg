[← Back to Derivations Index](README.md)

# D18 — Destination-Softmax Recurrence and Shifted Jensen Bounds

| Field | Summary |
|---|---|
| **Status** | **Research / Negative Result** (explains why shipped runtime uses [D8](D08-polya-gamma-recurrence.md)/[D9](D09-structured-categorical-recurrence.md) stick-breaking instead of multinomial destination-softmax VMP) |
| **Target Factor / Surface** | Research oracles comparing multinomial softmax recurrence $\log p(j \mid i, x) = z_{ij} - \log\sum_k e^{z_{ik}}$ under global quadratic and shifted Jensen bounds |
| **Objective / Bound Contract** | Pointwise upper bounds on factorized mean-field node VFE ($F_a^{\mathrm{bound}} \ge F_a^{\mathrm{exact}}$ at matched beliefs; no global loopy Bethe bound) |
| **Code & Test Anchors** | `tests/test_destination_softmax_derivation.py`, `tests/test_shifted_softmax_derivation.py` |

## Plain-English Intuition

External switching-dynamics packages (such as `ssm`) often parameterize continuous-driven transitions via a simultaneous $K$-way **destination softmax** rather than [D8](D08-polya-gamma-recurrence.md)'s sequential binary stick-breaking tree. While identical at $K = 2$, the two conditional families diverge for $K \ge 3$ (§1). This derivation asks whether a tractable Gaussian variational bound can qualify destination-softmax recurrence as a first-class CFFG factor under factorized VMP beliefs $r_i s_j \mathcal{N}(x; m, S)$.

We derive and test two candidate upper bounds on the intractable Gaussian log-partition $\mathbb{E}_{q_x}\!\left[\log\sum_{j=1}^K e^{z_{ij}(x)}\right]$:
1. **Böhning global Hessian quadratic bound ($H = P/2$, §2):** Yields closed-form conjugate Gaussian updates for both the continuous drive $x$ and weight matrices $C_i$, but its curvature trace grows linearly with label count ($K / 4$). Splitting two outcomes into $K = 32$ equivalent copies inflates the penalty by $+7.62543\text{ nats}$ and collapses a live source's stationary probability from **`0.40744` to `0.000335`**.
2. **Shifted Jensen bound ($U(u)$, §3):** Subtracts an optimal source-specific linear shift $u_i^\top(x - m)$ before applying Jensen's inequality, restoring **exact invariance under equal-label replication** and yielding a jointly convex $(m, L, \{v_i\})$ Gaussian coordinate subproblem. However, because the bound's penalty grows quadratically in drive amplitude ($a^2 / 2$) while the true expected log-partition grows linearly ($\mathbb{E}[\log\cosh(a x)] \le |a|\sqrt{2/\pi}$), strong drives ($a = 4$) still crush source probability by over $200\times$ (**`0.070501` $\to$ `0.000335`**).

Because neither bound preserves reliable regime responsibilities across both label cardinality and drive strength, production recurrence remains `D8`/`D9` Pólya-Gamma stick-breaking, with `D18` retained as the formal upper-bound certificate and comparison oracle.

## Formal Derivation & Update Rules

### 1. Conditional Law, Zero-Sum Gauge, and Non-Equivalence to Binary Trees

For source $i$, destination $j \in \{1, \dots, K\}$, and continuous drive $x \in \mathbb{R}^d$, let $z_i = W_i x + b_i \in \mathbb{R}^K$ and $f(z) = \log\sum_{j=1}^K e^{z_j}$, so $\log p(j \mid i, x) = z_{ij} - f(z_i)$.

- **Identifiable zero-sum gauge:** Adding $\mathbf{1}(a_i^\top x + c_i)$ leaves $p(j \mid i, x)$ invariant. Centering rows via $P = I - \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top = U U^\top$ — where $U \in \mathbb{R}^{K \times (K-1)}$ has orthonormal columns spanning $\mathbf{1}^\perp$ — parameterizes $[W_i, b_i] = U C_i$ with $(K - 1)(d + 1)$ free coordinates.
- **External `ssm` mapping:** In Linderman Lab's `ssm` (`eb6c8aa`), [`RecurrentTransitions`](https://github.com/lindermanlab/ssm/blob/eb6c8aa33e5311d3564075807dec340759dd8081/ssm/transitions.py#L265-L299) sets destination logits to `log_Ps[i, j] + Ws[j] @ input[t+1] + Rs[j] @ data[t]` (mapped by setting $W_i$ rows to shared `Rs[j]` and folding known inputs into $b_{ij}$ or fixed features, then applying $P$), while [`RecurrentOnlyTransitions`](https://github.com/lindermanlab/ssm/blob/eb6c8aa33e5311d3564075807dec340759dd8081/ssm/transitions.py#L318-L353) repeats `r[j]` across all sources $i$.
- **When does a softmax admit an affine binary stick tree?** An internal split into leaf sets $(L, R)$ has log-odds $f(z_L) - f(z_R)$, so a binary logistic tree represents $p(\cdot \mid i, x)$ iff $f(z_L) - f(z_R)$ is affine in $x$ at every split. For $K > 2$ and scalar slopes $2^j$ ($b = 0$), linear independence of distinct exponentials $e^{2^j x}$ requires $L$ and $R$ to be equal-cardinality translates — impossible because all nonzero differences $2^j - 2^k$ are unique ($2^{\min}(2^{|j-k|} - 1)$). Conversely, a tree with a constant root gate above a lower $\sigma(x)$ gate has non-affine leaf log-odds $\mathrm{const} + \log\sigma(x)$. Overlap holds only for $K = 2$, drive-independent laws, or factored splits such as $(0, u, v, u + v)$.

### 2. Global Quadratic Bound ($H = P / 2$) and Label-Split Failure

Since $v^\top \nabla^2 f(z) v = \operatorname{Var}_{p(z)}(v) \le \tfrac{1}{4}(\max v - \min v)^2 \le \tfrac{1}{2}\|P v\|_2^2$, setting $H = \tfrac{1}{2}P$ majorizes $f(z)$ globally around any anchor $a$:

$$
f(z) \le f(a) + p(a)^\top(z - a) + \tfrac{1}{2}(z - a)^\top H(z - a), \qquad p(a) = \operatorname{softmax}(a).
$$

Under factorized VMP beliefs $r_i s_j q_x(x)$ with proper $q_x = \mathcal{N}(m, S)$, choosing $a_i = \mathbb{E}[z_i] = W_i m + b_i$ uniquely minimizes the expected upper bound, yielding the pair score

$$
T_{ij} = a_{ij} - f(a_i) - \tfrac{1}{2}\operatorname{tr}(H W_i S W_i^\top) \le \mathbb{E}_{q_x}[\log p(j \mid i, x)].
$$

*(For independent Gaussian weights $[W_i, b_i] = U C_i$ with $\phi = [x^\top, 1]^\top$, $u = \mathbb{E}[\phi]$, $M = \mathbb{E}[\phi\phi^\top]$, set $a_i = U\,\mathbb{E}[C_i]\,u$ and replace the trace penalty by $\tfrac{1}{4}\sum_{\text{rows } c}\big[\bar{c}^\top\operatorname{Cov}(\phi)\bar{c} + \operatorname{tr}(\operatorname{Cov}(c)M)\big]$.)*

With $g_i = s - p(a_i) + H a_i$, stationary VMP updates and bounded node free energy are

$$
\log m_{a \to j} = \sum_i r_i T_{ij} + \mathrm{const}, \qquad
\log m_{a \to i} = \sum_j s_j T_{ij} + \mathrm{const},
$$

$$
\Lambda_x = \sum_i r_i\,\mathbb{E}[W_i^\top H W_i], \qquad
\eta_x = \sum_i r_i\left(\mathbb{E}[W_i]^\top g_i - \mathbb{E}[W_i^\top H b_i]\right),
$$

$$
\Lambda_{C_i} = \tfrac{r_i}{2}\,I_{K-1} \otimes M, \qquad
\eta_{C_i} = r_i\,\operatorname{vec}_{\mathrm{row}}\!\left[(U^\top g_i)u^\top\right], \qquad
F_a^{\mathrm{quad}} = -H(r) - H(s) - H(q_x) - \sum_{i,j} r_i s_j T_{ij},
$$

accumulating affine tied owners $\operatorname{vec}(C_i) = L_i\theta + d_i$ via $\sum_i L_i^\top\Lambda_{C_i}L_i$ and $\sum_i L_i^\top(\eta_{C_i} - \Lambda_{C_i}d_i)$ in $O(K^2 d^2)$ arithmetic and $O(K^2 d + K^2 + d^2)$ storage.

**32-label counterexample.** Let $d = 16$, $q_x = \mathcal{N}(0, I_{16})$, uniform $s_j = 1/K$, and two equal-prior sources: source $0$ alternates $+x_1, -x_1$ across even $K$ while source $1$ has zero logits. Relative to source $1$, the exact expected normalizer penalty is $\mathbb{E}[\log\cosh x_1] = 0.37456720749\text{ nats}$ for *every* even $K$, whereas $\tfrac{1}{2}\operatorname{tr}(H W_0 S W_0^\top) = K / 4\text{ nats}$. At $K = 32$, the $7.62543\text{ nat}$ excess penalty collapses source $0$'s stationary mass from **`0.40744` to `0.000335`**.

### 3. Shifted Jensen Bound and Strong-Drive Failure

Write $x = m + e$ ($e \sim \mathcal{N}(0, S)$, $S = L L^\top$) and $a_j = w_j^\top m + b_j$. Subtracting any zero-mean shared shift $u^\top e$ inside $f$ and applying Jensen's inequality gives the computable normalizer sandwich:

$$
f(a) \le \mathbb{E}[f(W x + b)] \le U(u) = \log\sum_{j=1}^K \exp\!\left\{a_j + \tfrac{1}{2}(w_j - u)^\top S(w_j - u)\right\}.
$$

In whitened coordinates $v = L^\top u$ and $h_j = L^\top w_j$, $\nabla_v U = v - \sum_j p_j h_j$ and $\nabla_v^2 U = I + \operatorname{Cov}_p(h) \succ 0$ (where $p = \operatorname{softmax}$ of the variance-corrected logits in $U$), establishing a unique minimizer $u^* = \sum_j p_j w_j$ solved via line-searched damped Newton (plain fixed-point substitution can oscillate). Setting $T_{ij} = a_{ij} - U_i(u_i^*)$ makes the categorical messages $T s$, $r^\top T$, optimal shifts, envelope Gaussian message, and total node energy $-H(r) - H(s) - H(q_x) - r^\top T s$ **strictly invariant** under $n$-fold equal-label splitting (accounting for the $+\log n$ entropy of evenly split $s$).

By the envelope theorem at $u_i^*$, $\partial_m U_i = W_i^\top p_i$ and $J_i \triangleq 2\partial_S U_i = \sum_j p_{ij}(w_{ij} - u_i^*)(w_{ij} - u_i^*)^\top$, yielding the stationary Gaussian site

$$
J = \sum_i r_i J_i, \qquad h = J m + \sum_i r_i W_i^\top (s - p_i).
$$

Against a proper Gaussian cavity $(J_0, h_0)$ at fixed $(r, s)$, solving $S^{-1} = J_0 + J$, $S^{-1}m = h_0 + h$ is equivalent to the **strictly jointly convex** program over $m$, lower-triangular $L$ ($L_{jj} > 0$), and $\{v_i\}$:

$$
\min_{m,\; L_{jj}>0,\; \{v_i\}} \sum_i r_i\big[U_i(m, L, v_i) - a_i(m)^\top s\big] + \tfrac{1}{2}m^\top J_0 m - h_0^\top m + \tfrac{1}{2}\operatorname{tr}(J_0 L L^\top) - \sum_{j=1}^d \log L_{jj}.
$$

**Strong-drive counterexample.** Take $x \sim \mathcal{N}(0, 1)$, uniform $s$, and two equal-prior sources: source $0$ alternates $+a x, -a x$ and source $1$ is flat $0$. Symmetry fixes $u_0^* = 0$, giving shifted penalty $a^2 / 2$ vs. exact $\mathbb{E}[\log\cosh(a x)] \le |a|\sqrt{2/\pi}$, and shifted Gaussian precision $a^2 / 2$ vs. exact Price's-identity precision $\tfrac{1}{2}a^2\mathbb{E}[\operatorname{sech}^2(a x)]$:

| Drive Amplitude $a$ | Driven Source Mass (Exact / Shifted) | Node Free Energy (Exact / Shifted) | Gaussian Precision (Exact / Shifted) |
|---:|---:|---:|---:|
| $0.1$ | $0.498756 \;/\; 0.498750$ | $-2.109598 \;/\; -2.109586$ | $0.004951 \;/\; 0.005000$ |
| $1.0$ | $0.407438 \;/\; 0.377541$ | $-1.924802 \;/\; -1.862086$ | $0.302853 \;/\; 0.500000$ |
| $4.0$ | $0.070501 \;/\; 0.000335$ | $-0.822580 \;/\; +1.887914$ | $1.556806 \;/\; 8.000000$ |

Because the log-odds error $a^2 / 2 - O(|a|)$ grows without bound, shifted-Jensen VMP is likewise disqualified as a general production destination-softmax rule.

## Scope & Executable Anchors

- **Complexity & hostile-input guards:** For $I$ sources, $K$ destinations, and dimension $d$, shifted-Jensen covariance factorization costs $O(d^3)$, forming $W_i L$ and message contractions cost $O(I K d^2)$, each damped-Newton shift step costs $O(K d^2 + d^3)$ plus $O(K d)$ per line-search trial, and streaming working memory is $O(K d + d^2)$. Exact zero destination masses $s_j = 0$ remain excluded from $s$ while staying inside the conditional softmax denominator; improper or vacuous Gaussian cavities are rejected.
- **Executable verification:**
  - `tests/test_destination_softmax_derivation.py` — verifies $K = 2, 3, 4$ conditionals, binary-tree non-equivalence counterexamples, quadrature and finite-difference gradients (including tied owners), and the $d = 16, K = 32$ label-split failure in float32 and float64.
  - `tests/test_shifted_softmax_derivation.py` — verifies shifted-Jensen quadrature bounds, envelope gradients, multi-start convergence of the jointly convex $(m, L, v)$ solver, exact replication invariance across $K \in \{2, 4, 32\}$ at $d = 16$ in float32/float64, and the strong-drive distortion table above.
