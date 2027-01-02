[← Back to Derivations Index](README.md)

# D20 — Multi-Parent Affine Gaussian Conditionals and Mixtures

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `gaussian_affine`, `gaussian_affine_mixture` |
| **Objective / Bound Contract** | `gaussian_affine`: exact Gaussian messages & BFE ($-\log Z$) on trees (including singular/vacuous faces); `gaussian_affine_mixture`: local [D3](D03-gaussian-mixtures.md) moment projection |
| **Code & Test Anchors** | `tests/test_multiparent_gaussian.py`, `tests/test_gaussian_sensing_trees.py` |

## Plain-English Intuition

Assembling a joint precision matrix over a $p$-dimensional child and $m$ continuous parents of width $d$ costs $O(m^3 d^3)$ work. Instead, `D20` projects every parent's incoming cavity directly into the $p$-dimensional child innovation space and combines them via **exclusive prefix and suffix sums**. All matrix factorizations stay $p \times p$, reducing local work to $O(m d^3)$ and storage to $O(m d^2)$ while preventing a high-precision incoming parent from numerically erasing its own outgoing message during cavity subtraction.

Two structural extensions complete the rule:
1. **Exact partial-information propagation along vacuous axes.** When one or more parents carry flat (zero-precision) directions, a whitened QR/SVD nullspace projector annihilates precision *only* along the output subspace those free parent axes actually sweep — so an uninformative parent controlling sensor coordinate 1 leaves an independent coordinate 2 fully informative.
2. **Factored categorical regime selectors (`gaussian_affine_mixture`).** Attaching $s_1, \dots, s_S$ discrete regime selectors via private Gaussian effects collapsed locally by [D3](D03-gaussian-mixtures.md) moment matching scales linearly as $O\!\left(d^3\sum_j K_j\right)$ rather than exploding into $\prod_j K_j$ cross-combinations.

## Formal Derivation & Update Rules

### 1. Output-Space Cavity Elimination and Nullspace Projection (`gaussian_affine`)

Write the multi-parent linear-Gaussian conditional $y = b + \sum_{i=1}^m A_i x_i + e$, $e \sim \mathcal{N}(0, R)$ ($R \succ 0$), compactly as $H x = b + e$ with $H = [I, -A_1, \dots, -A_m]$ and role index $j \in \{0, \dots, m\}$ ($j = 0$ for child $y$). Let role $j$ supply incoming natural cavity $(a_j, L_j)$.

- **Proper incoming cavities ($L_j \succ 0$):** Project each role into child output space via $h_j = H_j L_j^{-1} a_j$ and $C_j = H_j L_j^{-1} H_j^\top$. Forming exclusive sums over $j \ne i$ via prefix and suffix sweeps gives
  $$
  d_i = b - \sum_{j \ne i} h_j, \qquad S_i = R + \sum_{j \ne i} C_j, \qquad
  L_{\mathrm{out}, i} = H_i^\top S_i^{-1} H_i, \qquad a_{\mathrm{out}, i} = H_i^\top S_i^{-1} d_i.
  $$
  Each clamped input or child supplies its measured image with zero covariance. A missing child contributes zero likelihood to parents while still receiving the full multi-parent predictive cavity.

- **Vacuous or partially unanchored cavities ($L_j \succeq 0$):** Diagonalize each $L_j$ in scale-balanced coordinates. Positive-eigenvalue axes contribute to $(h_j, C_j)$ as above; null axes map through $H_j$ into normalized columns of an output-space matrix $B$ (retaining column scale factors for the determinant) with linear natural tilts $g$. Finite integration requires a consistent common tilt $t$ solving $B^\top t = g$ (incompatible tilts yield an infeasible/infinite integral). Factoring $S_i = L L^\top$ and letting $P$ denote the orthogonal projector onto $\operatorname{Range}(L^{-1} B)$, define the projected residual precision $W_i = L^{-\top}(I - P)L^{-1}$. Completing the square yields the exact outgoing natural pair:
  $$
  L_{\mathrm{out}, i} = H_i^\top W_i H_i, \qquad
  a_{\mathrm{out}, i} = H_i^\top\!\left[W_i(d_i + S_i t) - t\right].
  $$

### 2. Node Free Energy and SVD Rank Invariants

Including *all* roles $j \in \{0, \dots, m\}$ in $(h, S, B, W, t)$, set $v = W\big(b - \sum_j h_j + S t\big) - t$. Let $p = \dim(y)$, $N$ be the total number of integrated continuous coordinates (omitting every clamped input and output), and $J$ be the joint precision of the tilted local belief. Differentiating the Gaussian log-normalizer in $b$ yields innovation mean $-R v$ and innovation covariance $R - R W R$; combining $-H(q)$ with the expected negative log-conditional gives

$$
F_a = \tfrac{1}{2}\left[(p - N)(1 + \log 2\pi) + \log\det R + \log\det J - \operatorname{tr}(R W) + v^\top R v\right].
$$

**Output-sized determinant identity.** Applying the matrix determinant lemma to proper axes and a Schur complement to free axes in scale-balanced eigen-coordinates factors $|R|\,|J|$ into the product of positive incoming eigenvalues times $|S|\,|B^\top S^{-1} B|$ (restoring squared coordinate-scaling determinants when mapping back to physical units). For strictly proper inputs, $|B^\top S^{-1} B| = 1$. On singular faces, its factors are the nonzero eigenvalues of $L^{-1} B B^\top L^{-\top}$: if their count is strictly less than the number of free incoming coordinates, the tilted joint belief remains improper along an unanchored subspace and $F_a = +\infty$.

**Float32-safe rank detection:**
- Incremental QR compresses nullspace columns $B$ and tilt equations $g$ together as each parent enters the prefix/suffix sum.
- Rank of $L^{-1} B$ is determined via SVD thresholding singular values *directly* against a dtype-relative tolerance before squaring — preserving resolvable, nearly parallel free directions in float32 that squaring into $B^\top S^{-1} B$ would flush below $\epsilon$.
- Explicit matrix–vector roundoff bounds detect incoming null axes annihilated directly by $H_j$ ($H_j v = 0$).

With standard $+H(q_e)$ interior Forney edge entropies, `gaussian_affine` recovers $-\log Z$ exactly on linear-Gaussian trees.

**Partial output evidence with proper parents.** When all parents are proper ($C \succ 0$ denoting the output predictive covariance excluding $A_i x_i$, with mean $m$) and the incoming output likelihood is $\exp(h^\top y - \frac{1}{2}y^\top P y)$ for arbitrary $P \succeq 0$, completing the square directly in output space avoids differentiating a dynamic nullspace basis during EP solves:

$$
g = (I + P C)^{-1}(h - P m), \qquad W = (I + P C)^{-1}P, \qquad
a_{\mathrm{out},i} = A_i^\top g, \qquad L_{\mathrm{out},i} = A_i^\top W A_i.
$$

Because $I + P C$ is similar to $I + C^{1/2} P C^{1/2} \succ 0$, the solve stays nonsingular for rank-one position likelihoods and linear tilts along flat directions; including all parents in $(m, C)$ yields $|R|\,|J| = |I + P C|\prod_i |L_i|$ with innovation moments $(R g,\; R - R W R)$.

**Deterministic applied parent (`DATA`).** Conditioning a control parent at applied input $u$ absorbs $B u$ into the mean offset and removes $u$ from stochastic integration (restricting $D^\top Q^{-1} D$ and $D^\top Q^{-1} b$ for $D = [I, -A, -B]$ to free coordinates and subtracting $J_{\mathrm{free}, u} u$ before solving, contributing zero differential entropy). Lifting the posterior back to $[y, x, u, 1]$ places exact zero covariance rows/columns on $(u, 1)$ while supplying full $(y, x)$ lag covariances and cross-products with $u$ to joint MNIW learning.

### 3. Factored Categorical Selectors (`gaussian_affine_mixture`)

`gaussian_affine_mixture` augments the multi-parent conditional with a private Gaussian effect $u_j$ for each discrete selector $s_j \in \{0, \dots, K_j - 1\}$, where $p(u_j \mid s_j = k) = \mathcal{N}(m_{jk}, V_{jk})$ and

$$
p(y \mid \{x_i\}, \{u_j\}) = \mathcal{N}\!\left(y;\; b + \sum_i A_i x_i + \sum_j D_j u_j,\; R\right).
$$

Applying [D3](D03-gaussian-mixtures.md) locally to each selector's incoming weights $w_{jk}$ collapses effect $u_j$ to the Gaussian message $\mathcal{N}(\bar{m}_j, \bar{V}_j)$:

$$
\bar{m}_j = \sum_{k=0}^{K_j-1} w_{jk} m_{jk}, \qquad
\bar{V}_j = \sum_{k=0}^{K_j-1} w_{jk}\left[V_{jk} + (m_{jk} - \bar{m}_j)(m_{jk} - \bar{m}_j)^\top\right].
$$

Feeding these collapsed effect messages into §1's `gaussian_affine` elimination produces all continuous messages plus an outgoing cavity likelihood $l_j(u_j)$ for each effect. The outgoing categorical score to selector $s_j$ at label $k$ is $\int \mathcal{N}(u; m_{jk}, V_{jk})\,l_j(u)\,du$ (proportional to $\mathcal{N}(a_j^{\mathrm{cav}}; m_{jk}, C_j^{\mathrm{cav}} + V_{jk})$ when $l_j$ is proper with moments $(a_j^{\mathrm{cav}}, C_j^{\mathrm{cav}})$, using `D3`'s rank-aware evidence rule on neutral cavities and keeping exact structural zeros $w_{jk} = 0$ excluded).

**Composite ledger.** The factor's free energy equals the central `gaussian_affine` node energy (§2) plus, for each selector $j$, the `D3` mixture node energy $\sum_k q_{jk}\!\left[\log q_{jk} + D_{\mathrm{KL}}\!\left(q(u_j \mid k)\,\|\,\mathcal{N}(m_{jk}, V_{jk})\right)\right]$ (with tilted responsibilities $q_{jk} \propto w_{jk}\int \mathcal{N}(m_{jk}, V_{jk})\,l_j\,du$) and the internal effect-edge correction $+H(q_{u_j})$. Component work and storage scale linearly as $O\!\left(d^3\sum_j K_j\right)$ and $O\!\left(d^2\sum_j K_j\right)$.

### 4. Information from a missing sensor

For fixed parameters and observed data $D$, `Engine.eig` returns $I(X_q;Y_p\mid D)$ for each missing sensor $p$ separately. This measures what observing $Y_p$ would tell us about $X_q$. [D5](D05-hybrid-gfe-epistemics.md) scores rollout objectives, and parameter novelty asks a separate question about uncertain parameters.

Root the tree at $X_q$. Whiten each factor's residual with $L^\top$ where $L L^\top=W$ is its noise precision. Conditioned columns move into the offset and drop out of covariance calculations. Stack the child likelihood rows with the residual, ordering free children before the parent. QR yields

$$
\begin{pmatrix} T & B \\ 0 & R \end{pmatrix}.
$$

Integrating out the children leaves $R$ as the parent likelihood root. The children's conditional gain and innovation root are $-T^{-1} B$ and $T^{-1}$, including dependence induced by observing a shared child. An empty likelihood is legal, but unresolved free coordinates in $T$ or the final query root preclude a proper law. Equality stacks likelihoods and copies draws. A bound equality class fixes all copies.

At the query, solve the stacked triangular system for a covariance root $S$ and start with empty noise $N$. Propagate outward through each local gain $F$ and innovation root $U$ with $S' = F S$ and $N' = [F N, U]$, compressing $N'$ by QR of its transpose. This keeps dense algebra local to the factor and query widths. At the sensor the determinant lemma gives

$$
I(X_q;Y_p\mid D) = \tfrac12\log\frac{\det(SS^\top+NN^\top)}{\det(NN^\top)}
= \tfrac12\sum_i\log(1+\sigma_i(N^{-1}S)^2).
$$

Log-space addition preserves weak signals and avoids overflow from squaring large singular values. A rank-deficient observation matrix is admissible with proper sensor noise. A missing noiseless tap has no such noise root.

## Scope & Executable Anchors

- **Projection semantics:** `gaussian_affine_mixture` implements the factored `D3` moment projection across selectors; brute-force enumeration of all $\prod_j K_j$ physical mixture combinations defines a distinct unprojected posterior and evidence.
- **Executable verification:**
  - `tests/test_multiparent_gaussian.py` — verifies two-layer dense block posteriors, rotated message algebra across free/vacuous directions, improper unanchored loopy cycles ($F = +\infty$), exact zero-weight selector exclusion, projected vs. enumerated physical mixture scores, scaling to 16 vector parents and 16 categorical selectors, float32 nearly parallel free-direction SVD rank preservation, and float64 transform-annihilated null axes.
