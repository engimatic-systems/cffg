[← Back to Derivations Index](README.md)

# D06a — VMP Dirichlet Parameter Edges and Their VFE Ledger

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | In-graph Dirichlet parameter edges connected to `categorical` ($\theta[c]$), `matrix_cat` ($A[c, i]$), and `transition_mixture` ($B[u, c, i]$) under mean-field Variational Message Passing (VMP). |
| **Approximation / Exactness** | Exact coordinate-ascent mean-field VMP under $q_f(s, \theta) = q(\theta)\prod_r q_r(s_r)$; exact entrywise parity with out-of-graph `Dirichlet.fold` at identical structural fixed points. |
| **Bound Direction** | Exact mean-field Variational Free Energy (VFE) upper bound on $-\log Z$ ($F_{\mathrm{VFE}} \ge -\log Z$). |
| **Code & Test Anchors** | `test_exact_bp_parameter_message_is_not_dirichlet_closed`, `test_categorical_fractional_counts_and_total_vfe`, `test_matrix_cat_fractional_counts_and_total_vfe`, `test_transition_mixture_fractional_counts_and_total_vfe`, `test_dirichlet_vmp_hostile_inputs_and_scale` |

## Plain-English Intuition

When a categorical distribution, emission matrix, or transition tensor is placed in the factor graph as an uncertain variable rather than a fixed array, tractability hinges on **mean-field VMP conjugacy**—not ordinary sum-product belief propagation. Sum-product BP marginalizes latent discrete assignments into a linear mixture of table entries ($\sum_s w(s)\theta[\mathrm{cell}(s)]$), which is not a Dirichlet density unless every positive-weight assignment selects the exact same cell. Imposing a mean-field factorization $q_f(s, \theta) = q(\theta)\prod_r q_r(s_r)$ instead turns the factor-to-parameter message into a product of powers of $\theta$, sending soft outer-product counts directly into the Dirichlet natural parameters while sending expected log probabilities $\mathbb{E}_q[\log \theta]$ (not $\log \mathbb{E}_q[\theta]$) back to the discrete structural edges.

In-graph VMP shares this count-and-digamma algebra with CFFG's between-trial `Learnables` fold, with one operational distinction: in-graph parameter edges update $\mathbb{E}_q[\log \theta]$ *during* inference sweeps, whereas `Learnables` folds counts once after a trial converges. When both consume the same proper prior and converged structural marginals without interleaved updates or functional planning tilts ([D06b](D06b-functional-mu3.md)), their posteriors are entrywise identical.

To keep convergence and policy scoring exact, the variational ledger must include the parameter belief's entropy and its interior edge correction. In CFFG's node-local accounting, both the Dirichlet prior node and each incident likelihood node carry the parameter negative entropy $\mathbb{E}_q[\log q(\theta)]$; each interior parameter edge subtracts one duplicate copy ($-\mathbb{E}_q[\log q(\theta)] = +H[q(\theta)]$), leaving the exact mean-field VFE.

## Formal Derivation & Update Rules

### D06a.1 Parameter Layouts, Fractional Counts, and VMP Messages

**Layouts and Digamma Table.** Every conditional table normalizes along its output axis $c$, with $j$ indexing any conditioning columns:
- `categorical`: $\theta[c]$
- `matrix_cat`: $A[c, i]$
- `transition_mixture`: $B[u, c, i]$ *(serialized parameter layout, transposed from the factor's internal $[c, i, u]$ belief tensor)*

Each column carries an independent, strictly positive, finite Dirichlet prior $p(\theta_{\cdot j} \mid \alpha^0_{\cdot j}) = \mathrm{Dir}(\alpha^0_{\cdot j})$. For posterior concentrations $\alpha$, define the expected log table (with zero numeric floors):

$$L[c, j] := \mathbb{E}_{q(\theta)}\big[\log \theta[c, j]\big] = \psi(\alpha[c, j]) - \psi\!\left(\sum_d \alpha[d, j]\right)$$

**Factor-to-Parameter Message.** For $f(s, \theta) = \theta[\mathrm{cell}(s)]$ under $q_f(s, \theta) = q(\theta)\prod_r q_r(s_r)$:

$$\log \mu_{f \to \theta}(\theta) = \mathbb{E}_{\prod_r q_r}[\log f(s, \theta)] + \mathrm{const} = \sum_{c,j} n[c, j]\log \theta[c, j] + \mathrm{const}$$

Under the exponential-family Dirichlet convention $\log \mathrm{Dir}(\theta \mid \alpha) = \mathrm{const} + \sum_{c,j}(\alpha_{c,j} - 1)\log \theta_{c,j}$ ([D02](D02-exponential-family-contract.md)), the message natural parameter is the fractional count $\eta_f = n$ (not $n - 1$):

| Factor Family | Fractional Count Statistic $n$ | Structural VMP Message (Example $\to \mathrm{out}$) |
| :--- | :--- | :--- |
| **`categorical`** | $n[c] = q_{\mathrm{out}}(c)$ | $\log \mu_{f \to \mathrm{out}}(c) = L[c]$ |
| **`matrix_cat`** | $n[c, i] = q_{\mathrm{out}}(c)\, q_{\mathrm{in}}(i)$ | $\log \mu_{f \to \mathrm{out}}(c) = \sum_i q_{\mathrm{in}}(i)\, L[c, i]$ |
| **`transition_mixture`** | $n[u, c, i] = q_{\mathrm{sel}}(u)\, q_{\mathrm{out}}(c)\, q_{\mathrm{in}}(i)$ | $\log \mu_{f \to \mathrm{out}}(c) = \sum_{u,i} q_{\mathrm{sel}}(u)\, q_{\mathrm{in}}(i)\, L[u, c, i]$ |

Clamped roles use one-hot $q_r$, assigning exact zero counts to impossible cells. Across likelihood factors $a = 1, \dots, N$ sharing $\theta$, the aggregate marginal and parameter-to-factor cavity are:

$$q(\theta) = \mathrm{Dir}(\alpha), \qquad \alpha = \alpha^0 + \sum_{a=1}^N n_a, \qquad \eta_{\theta \to a} = (\alpha^0 - 1) + \sum_{b \ne a} n_b$$

Coordinate-ascent VMP updates from factor $a$ to its discrete structural roles always consume $L = \mathbb{E}_{q(\theta)}[\log \theta]$ from the *complete* marginal $q(\theta)$ (analogous contractions over the other two axes produce $\mu_{f \to \mathrm{in}}$ and $\mu_{f \to \mathrm{sel}}$).

**Non-Closure of Sum-Product BP.** Exact sum-product sends $\mu_{f \to \theta}^{\mathrm{BP}}(\theta) = \sum_s w(s)\theta[\mathrm{cell}(s)]$, where $w(s)$ is the product of incoming structural messages. Whenever two distinct cells carry positive weight, $\log \mu_{f \to \theta}^{\mathrm{BP}}(\theta)$ has nonzero mixed second derivatives in $\log \theta$, whereas any Dirichlet log-density $\sum_{c,j} \eta_{c,j}\log\theta_{c,j} + \mathrm{const}$ is strictly affine in $\log \theta$. They coincide only when all nonzero weight hits a single cell $k$ ($\eta_k = 1$). Latent-state BP parameter edges are therefore rejected at compile time rather than silently approximated.

The compiled tree stores the fixed prior and the pooled count coordinate on every
carrier. These are aliases for the marginal above. An individual cavity excludes
that reader’s own statistic and cannot be read directly from an alias.

### D06a.2 Complete Parameter VFE Ledger and Conjugate Equivalence

For a single column with multivariate log-Beta function $\log B(\alpha) = \sum_c \log\Gamma(\alpha_c) - \log\Gamma(\sum_c \alpha_c)$ and $\ell_c = \psi(\alpha_c) - \psi(\sum_d \alpha_d)$, the parameter VFE terms are:

$$\mathbb{E}_q[\log q(\theta)] = -\log B(\alpha) + \sum_c (\alpha_c - 1)\ell_c, \qquad -\mathbb{E}_q[\log p(\theta \mid \alpha^0)] = \log B(\alpha^0) - \sum_c (\alpha_c^0 - 1)\ell_c, \qquad -\mathbb{E}_q[\log f] = -\sum_c n_c \ell_c$$

Summing all three at the coordinate optimum $\alpha = \alpha^0 + n$ cancels every $\ell_c$ term identically:

$$F_{\theta,\mathrm{prior},\mathrm{lik}} = \log B(\alpha^0) - \log B(\alpha^0 + n)$$

Including structural state entropies (with $0\log 0 = 0$), the complete block VFE and its CFFG node-plus-edge realization are:

$$F_{\mathrm{block}} = \sum_r \sum_{s_r} q_r(s_r)\log q_r(s_r) + \mathbb{E}_q[\log q(\theta)] - \mathbb{E}_q[\log p(\theta \mid \alpha^0)] - \mathbb{E}_{q(\theta)\prod_r q_r}[\log f(s, \theta)]$$

$$F_{\mathrm{prior\text{-}node}} = \mathbb{E}_q[\log q(\theta)] - \mathbb{E}_q[\log p(\theta \mid \alpha^0)], \qquad F_{\mathrm{lik\text{-}node}} = \mathbb{E}_q[\log q(\theta)] + \sum_r \mathbb{E}_{q_r}[\log q_r] - \mathbb{E}[\log f], \qquad H_{\mathrm{param\text{-}edge}} = -\mathbb{E}_q[\log q(\theta)]$$

Equality trees sharing one Dirichlet parameter across $N$ factors telescope mechanically: $N + 1$ incident node terms plus equality nodes minus internal parameter-edge entropies leave one copy of $\mathbb{E}_q[\log q(\theta)]$.

**Theorem (In-Graph VMP $\iff$ Out-of-Graph `Dirichlet.fold` Equivalence).** The posterior $\alpha = \alpha^0 + \sum_a n_a$ equals an out-of-graph `Dirichlet.fold` posterior entrywise if and only if:
1. Both start from the identical strictly positive prior $\alpha^0$;
2. Every contributing likelihood carries the declared mean-field factorization;
3. Both consume the same converged structural marginals once per factor instance;
4. Parameter tying, source restrictions, and output-axis transpositions (`[c, i, u] -> [u, c, i]`) route statistics to identical columns; and
5. Neither side interleaves intermediate parameter updates before the compared structural fixed point, and no functional planning tilt such as $\mu_3(A)$ ([D06b](D06b-functional-mu3.md)) is active.

## Scope & Executable Anchors

- **Numerical & Compile-Time Contract:** Missing, non-finite, zero, or negative prior concentrations $\alpha^0$ fail compilation loudly (they define an improper Dirichlet base, not a vacuous message). Sparse *positive* concentrations run without literal numeric floors; exact-zero categorical state mass contributes exact zero counts; digamma expectations and contractions remain finite in `float32` and at $10$–$100\times$ category/action cardinalities.
- **Executable Tests:**
  - `test_exact_bp_parameter_message_is_not_dirichlet_closed` pins sum-product non-closure.
  - `test_categorical_fractional_counts_and_total_vfe`, `test_matrix_cat_fractional_counts_and_total_vfe`, and `test_transition_mixture_fractional_counts_and_total_vfe` verify fractional counts, structural VMP messages, and node/edge VFE telescoping.
  - `test_dirichlet_vmp_hostile_inputs_and_scale` verifies improper-prior rejection, sparse support, `float32` finiteness, and large-domain scaling.
