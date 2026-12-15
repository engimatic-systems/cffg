[← Back to Derivations Index](README.md)

# D8 — Recurrent stick-breaking transitions via Pólya–Gamma VMP (cff-k9ws)

### D8.1 The plain-English version

An rSLDS needs a regime transition whose probabilities change with a
continuous state. A dense transition table cannot express that dependence
without discretizing the state. The recurrence link instead gives each
previous regime its own sequence of logistic sticks: reject sticks until one
is accepted, with the last regime receiving the remaining probability.

Logistic factors are not conjugate to a Gaussian drive. Pólya–Gamma
augmentation makes each stick conditionally Gaussian; replacing its auxiliary
variable by the best independent factor gives the familiar
Jaakkola–Jordan bound. The resulting coordinate updates are closed-form
categorical log scores and Gaussian information parameters. Because the bound
is below the exact expected log transition, the recurrence energy is above
the exact variational energy at the same beliefs. This is conservative in the
opposite direction from the optimistic hybrid-GFE approximation in D5.

### D8.2 Model and bound

Let previous regime `i`, destination `j`, and stick `l` range over
`i,j in {0,...,K-1}` and `l in {0,...,K-2}`. For Gaussian drive `x`,

    psi_il(x) = R_il^T x + r_il,
    b_jl = 1[j >= l],        a_jl = 1[j = l],
    kappa_jl = a_jl - b_jl / 2.                         (D8.1)

Only sticks with `b_jl = 1` are at risk. The final destination rejects every
stick. The conditional therefore has log probability

    log p(j | i,x) = sum_l b_jl log sigma((2 a_jl - 1) psi_il). (D8.2)

The exact Pólya–Gamma identity introduces an auxiliary and makes the exponent
quadratic in `psi_il`:

    exp(a_jl psi_il) / (1 + exp(psi_il))^b_jl
      = 2^-b_jl exp(kappa_jl psi_il)
          integral exp(-omega psi_il^2 / 2)
                   p_PG(omega | b_jl,0) d omega.              (D8.3)

Under `q(i) q(j) q(x) product_il q(omega_il)`, let

    alpha_i = q(i), beta_j = q(j), q(x) = N(m,S),
    mu_il = R_il^T m + r_il,
    xi_il^2 = E_q[psi_il^2] = mu_il^2 + R_il^T S R_il.        (D8.4)

For each at-risk Bernoulli trial the coordinate-optimal tilted auxiliary is
`PG(1, xi_il)`. Its mean per at-risk trial is

    omega_bar_il = tanh(xi_il / 2) / (2 xi_il),               (D8.5)

with analytic limit `1/4` at zero. The expected at-risk mass
`B_l = sum_{j>=l} beta_j` scales this mean in the Gaussian message. Eliminating
the auxiliary gives the Jaakkola–Jordan stick score

    s_il^+ = log sigma(xi_il) + (mu_il - xi_il) / 2,
    s_il^- = log sigma(xi_il) + (-mu_il - xi_il) / 2.         (D8.6)

Thus the expected bounded log transition for `(i,j)` is the sum of failure
scores before `j`, plus the success score at `j` when `j < K-1`. A prefix sum
constructs all scores in `O(K^2)` rather than materializing a
destination-by-stick-by-source tensor.

### D8.3 Coordinate messages and energy

Write `T_ij` for that bounded score. The categorical messages are

    log m_to_out(j) = sum_i alpha_i T_ij + constant,
    log m_to_in(i)  = sum_j beta_j T_ij + constant.           (D8.7)

With `kappa_bar_l = beta_l - B_l/2`, the Gaussian information message is

    Lambda_x = sum_il alpha_i B_l omega_bar_il R_il R_il^T,
    eta_x    = sum_il alpha_i
                 (kappa_bar_l - B_l omega_bar_il r_il) R_il. (D8.8)

These equations are one coordinate-ascent VMP block. A global mixed or flood
sweep alternates them with the rest of the graph; no hidden per-stick
iterative solver exists.

Let `L_rec^JJ = sum_ij alpha_i beta_j T_ij`. The node contribution stored in
the constrained Bethe ledger is

    F_rec^JJ = -H[q(out)] - H[q(in)] - H[q(x)] - L_rec^JJ.    (D8.9)

The ordinary interior-edge entropy corrections remove duplicate entropies
globally. Since `L_rec^JJ <= E_q[log p(out | in,x)]`,

    F_rec^JJ >= F_rec^exact.                                  (D8.10)

This statement compares objectives at held beliefs; it does not claim the two
objectives have the same optimizer.

### D8.4 Between-trial Gaussian learning of recurrence weights

The same augmentation makes the stick coefficients conjugate. Augment the
drive and coefficients as

    phi = [x; 1],       theta_il = [R_il; r_il],
    h = E[phi] = [m; 1],
    M = E[phi phi^T] = [[E[xx^T], m], [m^T, 1]].             (D8.11)

For one factor belief, retain `B_l = sum_{j>=l} beta_j` and define
`kappa_bar_l = beta_l - B_l/2`. At the point coefficients used by that
inference state,

    xi_il^2 = theta_il^T M theta_il,
    omega_bar_il = tanh(xi_il/2) / (2 xi_il).                 (D8.12)

The soft source belief `alpha_i` and soft destination belief `beta_j` then
give the Gaussian natural-statistic increments

    Delta eta_il    = alpha_i kappa_bar_l h,
    Delta Lambda_il = alpha_i B_l omega_bar_il M.             (D8.13)

No regime is selected by argmax. An impossible source contributes exactly
zero to all of its sticks; a destination with zero mass contributes neither
success nor at-risk mass. Given a proper Gaussian prior
`N(theta_il; Lambda_0^-1 eta_0, Lambda_0^-1)`, independent factor occurrences
add:

    Lambda_n = Lambda_0 + sum_t Delta Lambda_t,
    eta_n    = eta_0    + sum_t Delta eta_t,
    E[theta] = Lambda_n^-1 eta_n.                             (D8.14)

The conditional posterior in (D8.14) is exact for the fixed PG coordinates.
`Engine.recurrence_weight_stats` evaluates (D8.11--D8.13) from the converged
factor belief, and `conj.PGWeights` accumulates (D8.14) between trials. The
next inference state receives the posterior mean split back into `(R,r)`.
As in D4's NIW/MNIW loop, this is an empirical-Bayes point rollover: inference
does not carry the coefficient covariance, and the next `xi` uses the point
parameters actually installed in the recurrence factor. Full joint VB over
`q(theta)q(omega)` would add coefficient uncertainty to (D8.12) and is not
claimed here.

### D8.5 Numerical contract and executable anchors

Exact categorical log-zeros are masked before normalization and never relaxed.
A wholly vacuous Gaussian drive is neutral only as a transient while a facing
prior propagates; a final vacuous or any indefinite drive is divergence. The
Pólya–Gamma mean uses its dtype-scaled series near zero, and a dtype- and
dimension-scaled tolerance admits only contraction roundoff in the nonnegative
second moment. One plan stores `O(P K^2 d)` parameters and each update costs
`O(P K^2 d^2)`; it allocates no `K^3` transition tensor.

Executable anchors in `tests/test_recurrence_link.py`:

- `test_rule_matches_independent_numpy_coordinates` checks (D8.4--D8.8).
- `test_jj_expected_log_is_a_lower_bound` checks (D8.10) with
  independent Gaussian quadrature.
- `test_engine_tracks_dense_quadrature_and_upper_bounds_evidence` compares the
  stationary posterior and global ledger against an exact scalar integral.
- `test_exact_zero_support_is_preserved`,
  `test_vacuous_and_improper_drive_are_loud_after_transient_flooding`, and
  `test_float32_k32_d16_converges_without_cubic_plan_storage` pin the hostile
  input and scale contract.
- `test_engine_weight_stats_match_independent_soft_belief_algebra` checks
  (D8.11--D8.13), while the compact `tests/test_conj.py` PG cases check
  (D8.14), loudness, and vectorized soft-regime recovery.

References: Polson, Scott, and Windle, *Bayesian Inference for Logistic Models
Using Pólya–Gamma Latent Variables* (2013); Linderman, Johnson, and Adams,
*Dependent Multinomial Models Made Easy: Stick-Breaking with the
Pólya–Gamma Augmentation* (2015); Durante and Rigon, *Conditionally Conjugate
Mean-Field Variational Bayes for Logistic Models* (2019).

### D8.6 Binary trees of logistic gates

A destination can require several binary choices. For example, in the tree
`((2,0),(3,1))`, accepting the root reaches the choice between labels 2 and
0. Rejecting the root reaches the choice between 3 and 1. Observing label 0
gives the root one acceptance and the left child one rejection. It gives the
right child zero trials. With uncertain regimes, each path carries its
posterior probability instead of a whole trial. This section derives that
extension for D8's independent regimes and D9's structured regime pair.
The native fixed-coefficient recurrence implements the D9 structured pair on these trees.

**Model and labels.** Fix one rooted, connected, acyclic full binary tree for
all sources. Each non-root node has one parent. The two children of every
internal gate are ordered `(accept, reject)`, and each label `0,...,K-1` occurs
on exactly one leaf, with `K >= 2`. With `G` gates there are both `2G` and
`G+K-1` edges, so `G=K-1`. Number gates in root/accept-subtree/reject-subtree
preorder for the oracle. An explicit model ordering would index its coefficient
rows in that same declared order. Leaf labels index destination columns.

For source `i`, gate `g` has point coefficients `R[i,g,:]`, `r[i,g]` and affine
logit `psi_ig(x)=R_ig^T x+r_ig`. Let `P(j)` be the root-to-leaf path to label
`j`. Its sign `s_jg` is +1 on an accept branch, −1 on a reject branch and
zero off the path. Write `b_jg=|s_jg|`, `a_jg=1[s_jg=+1]` and
`k_jg=a_jg-b_jg/2=s_jg/2`. Then

    p(j | i,x) = product over g in P(j) of sigma(s_jg psi_ig(x)).

Every leaf inherits exactly one path from its unique parents. At each split
the two sigmoid probabilities sum to one, so induction from the root
partitions unit mass among the distinct labels. In the decision list
`(0,(1,(...,(K-2,K-1))))`, gate `g` accepts label `g`. Thus
`b_jg=1[j>=g]` and `a_jg=1[j=g]`, including the final all-reject leaf.
The source-major `R[K,K-1,d]` and `r[K,K-1]` arrays and the resulting
probabilities reduce exactly to (D8.1–2).

**Local bound.** A visited branch of sign `s` has the exact PG identity

    sigma(s psi) = exp(s psi/2)/2 E_{omega ~ PG(1,0)}[exp(-omega psi²/2)].

An unvisited branch contributes the multiplicative identity and has no
auxiliary cost. For an independent Gaussian drive with mean `m` and covariance
`S`, let `mu=R^T m+r` and `xi²=mu²+R^T S R` for this source/gate. The
variational optimum for a visited branch tilts the base PG density by
`exp(-omega xi²/2)`, yielding `PG(1,xi)`. Its mean is
`w=tanh(xi/2)/(2xi)`, with limit 1/4 at zero. Before optimizing the tilt
`c>=0`, the bound at a particular drive value is

    log sigma(s psi) >= s psi/2 - log(2 cosh(c/2)) - w(c)(psi²-c²)/2.

Averaging and choosing `c=xi` cancels the last term. For each source and
destination this gives the pair potential

    L_ij = sum over g in P(j) of [s_jg mu_ig/2 - log(2 cosh(xi_ig/2))]
         <= E_x log p(j | i,x).

A gate with zero posterior exposure contributes zero at every tilt. A fixed
drive gives equality, including for a zero logit. With uncertain drives the
rows of `exp(L)` can sum to less than one. Row normalization would add a
source-dependent term to both messages and the objective. The PG integral is
Theorem 1 of [Polson, Scott and Windle (2013)](https://arxiv.org/abs/1205.0310).

**Messages and sufficient statistics.** For D9, let `l_i` and `d_j` be the
incoming source and destination log cavities. Sum-product gives

    log m_out(j) = logsumexp_i (l_i + L_ij) + const,
    log m_in(i)  = logsumexp_j (L_ij + d_j) + const,
    rho_ij       = exp(l_i + L_ij + d_j - log Z).

The D8 product restriction uses `rho_ij=alpha_i beta_j` and the VMP messages
`log m_out(j)=sum_i alpha_i L_ij+const` and
`log m_in(i)=sum_j beta_j L_ij+const`. In each family use its own `rho`
consistently. One source/destination pair contributes `rho_ij b_jg` trials
and `rho_ij k_jg` signed successes to gate `(i,g)`. Summing gives

    B_ig = sum_j rho_ij b_jg,       C_ig = sum_j rho_ij s_jg/2.

At fixed auxiliary coordinates the log message to the drive has quadratic
part `sum_ig [C_ig psi_ig - B_ig w_ig psi_ig²/2]`. Expanding in `x` gives

    Lambda_x = sum_ig B_ig w_ig R_ig R_ig^T,
    eta_x    = sum_ig (C_ig - B_ig w_ig r_ig) R_ig.

For coefficient learning put `h=E[(x,1)]` and `M=hh^T+blockdiag(S,0)`.
Expanding that same quadratic in `theta_ig=(R_ig,r_ig)` gives
`Delta_eta_ig=C_ig h` and `Delta_Lambda_ig=B_ig w_ig M`. If one parameter
identity owns multiple source/gate rows, or reappears at other times, sum
these natural increments over its occurrences, then add its Gaussian prior
once. Each occurrence uses its own drive moments, exposure and tilt at the
installed common coefficient. Zero total exposure leaves that owner's prior
unchanged in a fresh update. This follows D8.4's point rollover. A variational
posterior over coefficients inside the inference loop would also enter `xi²`.

**Entropy and support.** For a proper continuous drive, the D9 local term is

    F_node = -sum_ij rho_ij L_ij - H(rho) - H(N(m,S)).

There is one categorical pair entropy and one Gaussian differential entropy.
On D8's product family this pair entropy becomes `H(alpha)+H(beta)`.
A known drive can be conditioned on directly with no integrated drive entropy.
Internal decision gates and eliminated PG auxiliaries add no separate graph
edge entropies. Ordinary interior-edge corrections still add each duplicated
edge entropy once (D9.15–16). With the same feasible beliefs, coefficients,
and other terms, the JJ ledger is greater than or equal to the corresponding
exact-transition variational ledger. An evidence bound for an entire hybrid
model would additionally require bounds on its other approximations.
P-substitution, max-product and GFE semantics for this tree are unsupported.

Finite coefficients give positive probability to each leaf in exact arithmetic.
Incoming zero probabilities exclude just their rows or columns of `rho`;
a forbidden destination can share a visited ancestor with a possible one.
Use `0 log 0=0` for entropy and preserve literal zero mass in the gate sums.
All-empty support, nonfinite logits and improper final Gaussian beliefs fail.
A fixed drive with zero covariance is a conditioning case. The oracle accepts
finite symmetric covariance with resolved nonnegative eigenvalues for moment
calculations. A balanced tree stores at most `ceil(log2 K)` path entries per
leaf when built by recursively splitting the leaf counts as evenly as possible.
Enumerating paths one destination at a time requires a pair table and
source-by-gate statistics, with no source-by-destination-by-gate tensor.

**Executable checks.** `tests/tree_recurrence_oracle.py` enumerates the paths
without CFFG kernels. `tests/test_tree_recurrence.py` checks every ordered tree
shape and label permutation for `K=2,3,4` against root-down probability splits,
the decision-list prefix formulas, the shipped D9 pair/drive rule, the
uncertain-drive bound against Gaussian quadrature, tied-owner curvature,
chain entropy against direct enumeration, literal-zero support, and a balanced
`K=32,d=16` case. Numerical comparisons allow 32 machine epsilons in absolute
and relative error at the tested dtype. Structural zeros are tested exactly.

Production checks in `tests/test_tree_recurrence_runtime.py` compare
the native pair potential, both categorical messages, the Gaussian message,
and node energy with that path oracle. For unequal odd halves, the pinned
pypolyagamma 1.2.2 tree places the smaller subtree on the left. Mirroring
the tree swaps leaf order, permutes gate rows and negates the logits.
The five-leaf reference gives probabilities (0.24, 0.56, 0.12, 0.016, 0.064)
in its original label order. [Pinned tree constructor](https://github.com/slinderman/pypolyagamma/blob/0003d1be823972505427c1532adb8c71f5192e99/pypolyagamma/binary_trees.py#L29-L43) and [branch probabilities](https://github.com/slinderman/pypolyagamma/blob/0003d1be823972505427c1532adb8c71f5192e99/pypolyagamma/distributions.py#L356-L425).

The independent fixed-point tests in
`tests/test_tree_recurrence_posterior.py` distinguish exact evidence on a
constant-logit model from the two variational gaps under uncertain drives.

---
