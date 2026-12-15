[← Back to Derivations Index](README.md)

# D4 — Gaussian conjugate learning: sufficient stats, NIW/MNIW/Gamma, gaussian_prec (cff-7c5o)

### D4.1 The plain-English version

The continuous mirror of Dirichlet A-learning. Discrete learning already
works like this: run inference, read each learned node's *belief*, add its
expected sufficient statistics to the conjugate prior's counts, and roll the
posterior's expected-log parameters (`agent._elog`) back into the next
trial's messages. Gaussians follow the identical shape with three castings:

1. **Sufficient statistics are node-belief moments.** A gaussian(_linear)
   node's belief is itself Gaussian (the joint (η_J, Λ_J) the energies
   already build), so E[x], E[xxᵀ], E[yx̃ᵀ], E[x̃x̃ᵀ] (x̃ = [x; 1] to catch
   the offset) are closed-form reads — `Engine.gaussian_node_stats`.
2. **Conjugate updates are count bookkeeping.** NIW for a prior node's
   (mean, cov); matrix-normal-inverse-Wishart (MNIW) for a linear node's
   ([A b], V); Gamma for a scalar precision. Soft statistics (beliefs, not
   samples) enter exactly like soft Dirichlet counts.
3. **What rolls forward is the *expected natural parameter*.** Dirichlet
   rolls E[log A] because log A is what multiplies the sufficient statistic;
   for Gaussians that role is played by the precision, so the rollover is
   E[W] = ν_n Ψ_n⁻¹ (and Ā = M_n), NOT the naive Ψ_n/(ν_n−d−1) point
   covariance. Messages built from E[W] are exactly the VMP geometric-mean
   messages; the remaining difference from full VMP is (a) the FE constant
   E[log det W] − log det E[W] and (b) an x-dependent trace term coupling
   A's posterior covariance into state inference. v1 ships the rollover
   (empirical-Bayes EM, matching the Dirichlet loop) and defers (b) —
   documented, not silently approximated (LIMITATIONS S1e).

`gaussian_prec` is the exception where we do full in-loop VMP, because it is
scalar and exactly tractable: a Gaussian node whose precision lives on an
`ef:gamma` edge — the EF abstraction's first mixed client (cff-8s6a's
promise). Mean-field q(x)q(τ) makes both VMP messages closed-form and the
free energy the exact mean-field VFE, so sweeps must not increase it — the
monotonicity acceptance test.

### D4.2 Rules and updates

**gaussian_prec** f(x; m, τ) = N(x; m, τ⁻¹), x scalar Gaussian edge, τ on an
ef:gamma edge (natural η = (α−1, −β)), m a blob. With q(τ) the τ-edge
marginal (α, β from η_q) and q(x) the x-edge marginal (mean x̄, var v):

    → x edge:  exp(E_τ[log f]) ∝ N(x; m, E[τ]⁻¹),  info form (E[τ]·m, E[τ]),
               E[τ] = α/β.
    → τ edge:  exp(E_x[log f]) ∝ τ^{1/2} e^{−τ·s/2},  gamma-natural
               increment η = (1/2, −s/2),  s = E[(x−m)²] = (x̄−m)² + v.
    node energy:  −E_q[log f] = −½(ψ(α) − ln β) + ½ ln 2π + ½·(α/β)·s.

Both messages read *marginals* (both slots), not cavity messages — the
VMP convention, same as the discrete vmp groups. Guards: improper q(x) or
q(τ) ⇒ vacuous messages / +inf energy (engine-wide loudness). Vacuous τ-edge
belief never arises after one sweep when a proper gamma prior terminates the
edge (its message is a proper constant).

**NIW update** (gaussian node, prior (μ0, κ0, Ψ0, ν0), trial stats
(x̄_t, S_t = E[xxᵀ]_t), n trials):

    κn = κ0 + n,  νn = ν0 + n,  μn = (κ0 μ0 + Σ x̄_t) / κn,
    Ψn = Ψ0 + Σ (S_t − x̄_t x̄_tᵀ) + Σ x̄_t x̄_tᵀ + κ0 μ0 μ0ᵀ − κn μn μnᵀ.

(The first sum is within-trial covariance E[xxᵀ] − x̄x̄ᵀ — soft stats enter
here; with point observations it vanishes into the scatter term.)
Rollover: mean μn, precision E[W] = νn Ψn⁻¹.

For fractional responsibilities `w_t`, let `n = Σ w_t`, `m` be the
weighted mean of the conditional means `m_t`, and `C_t` their conditional
covariances. Grouping the preceding sums about `m` gives

    κn = κ0 + n,  νn = ν0 + n,  μn = μ0 + (n/κn)(m − μ0),
    Ψn = Ψ0 + Σ w_t [C_t + (m_t − m)(m_t − m)ᵀ]
            + κ0 (n/κn)(m − μ0)(m − μ0)ᵀ.

Each term adds the spread inside one observation or the separation of two
means. Translating all means leaves these terms unchanged. At zero mass the
posterior equals the prior. `NIW.update_centered` consumes this representation.
`tests/test_conj.py` exercises the update and `tests/test_hybrid_readouts.py`
checks the source of the component covariances.

**Shared assignments for mixed observations.** For component `k`, let `m`,
`κ`, `Ψ`, and `ν` be its NIW parameters and let `a_h` be the Dirichlet
concentrations of categorical field `h`. A continuous observation with mean
`x` and covariance `V` contributes the following expected log likelihood in
dimension `d`, with ψ denoting the digamma function:

    E log |Λ| = Σ_i ψ((ν+1−i)/2) + d log 2 − log |Ψ|,  i = 1,…,d
    L_G = (E log |Λ| − d log(2π) − d/κ
           − ν [(x−m)ᵀ Ψ⁻¹ (x−m) + tr(Ψ⁻¹ V)]) / 2.

An observed category `c` adds `ψ(a_h[c]) − ψ(Σ a_h)`. Missing fields
contribute zero. Softmax the sum over active components, optionally adding
the expected log mixing probability before softmax. Keep the observed score
itself available for a caller that tests absolute fit. The same assignment
then weights each observed field. Each informative record adds its
responsibility once to the mixing count, regardless of the number of fields.
The update above receives the Gaussian mass; each present categorical head
adds a weighted one-hot vector. This is an additive posterior update for
fixed responsibilities. Recomputing the responsibilities after an individual
record can change later assignments. The small independent score and
posterior oracles are in `tests/test_mixed_scoring.py` and
`tests/test_mixed_learning.py`.

**Frame-local appearance regression.** Pixels partly assigned to the same
slot share an uncertain input position. Each pixel channel has a separate
noise precision. For a channel with coefficients distributed as
`N(m, inv(P)/tau)` and `tau ~ Gamma(a,b)` (shape and rate), take input
mean `x`, covariance `C`, and `S = C + x xᵀ`. Its expected log likelihood
is half of `digamma(a) - log(2πb) - (a/b)((y-mx)² + m C mᵀ) - tr(inv(P) S)`.
Let `h` be the sum of this slot's pixel weights. The new precision is
`P' = P + h S`, and the weighted normal equations give the posterior
coefficient mean `m'`. Add `h/2` to the shape. The rate increment is half
the sum of the weighted squared residuals at `m'`, the input-noise term
`h m' C m'ᵀ`, and the prior penalty `(m'-m) P (m'-m)ᵀ`. Every term is a
squared distance. Computing them this way preserves small within-frame
spread around large predictions. A bias uses a constant input with zero
variance. `tests/test_frame_regression.py` checks these equations against
augmented least squares and exact second-order integration.

The reverse update infers the spatial input from the assigned pixels.
With an augmented design consisting of position and a final constant,
write `G = O inv(P) + Mᵀ diag(a/b) M` where O is the number of output
channels. Let `u` denote the spatial indices and `c` the bias. Start from
the same frame prior precision and linear parameter on each sweep. A
weighted pixel contributes `w G_uu` to precision and
`w (M_uᵀ diag(a/b) y − G_uc)` to the linear parameter. The AXIOM spatial model adds the rank-one precision
`1e-8 × ones` once per position update, with zero linear parameter. An unused slot
retains its previous position in the spatial coordinate loop. An
independent evaluation of the quadratic log joint checks both coordinates
in `tests/test_axiom_spatial.py`.


**MNIW update** (gaussian_linear node, x̃ = [x; 1], prior (M0 [dy,di+1],
Λ0 [di+1,di+1] column precision, Ψ0, ν0), per-trial stats Syy = E[yyᵀ],
Syx̃ = E[yx̃ᵀ], Sx̃x̃ = E[x̃x̃ᵀ], summed over the trial's node occurrences,
n = total occurrences):

    Λn = Λ0 + Σ Sx̃x̃,  Mn = (M0 Λ0 + Σ Syx̃) Λn⁻¹,  νn = ν0 + n,
    Ψn = Ψ0 + Σ Syy + M0 Λ0 M0ᵀ − Mn Λn Mnᵀ.

Rollover: [Ā b̄] = Mn, E[W] = νn Ψn⁻¹. Ψn ≻ 0 is guaranteed in exact
arithmetic (Schur complement of a PSD block matrix); the implementation
asserts it rather than ridging — a violation means broken stats, not noise.

The declared regression learner evaluates the same update from a conditional
mean and covariance for the joint vector (y, x). Factor each covariance as
`F Fᵀ` and multiply its columns and its mean row by the square root of the
occurrence weight. The design matrix D stacks the input deviations with a
zero intercept column and the mean inputs with a unit intercept. The paired
output rows minus the predictions of M0 form E. Include a row block
`chol(Λ0)ᵀ` in D with zero paired residual. Thin QR solves the least-squares
problem `D T ≈ E`. Its normal equations give the same Mn above. Completing
the square gives

    Mn = M0 + Tᵀ,  Λn = Dᵀ D,  Ψn = Ψ0 + (E − D T)ᵀ (E − D T).

In ordinary terms, the scale adds the squared spread left after predicting
the output. Paired deviations retain input-output correlation, including when
the joint covariance is singular. A fixed observed output has zero deviation.
`test_centered_mniw_correlated_rows_match_independent_raw_oracle` checks
this expression against direct integration on a translated example.

**Square-root column precision.** Let `P` permute the rows of the design in
decreasing order of maximum absolute entry. A thin QR of `P D = Q R`, with
the same permutation applied to `E`, gives the same least-squares problem
and `Λn = Rᵀ R`. Choose positive diagonal signs on the stored upper root
after solving for the coefficients. The next trial stacks this root as its
prior design. For a contrast `v`, its precision is `‖Rv‖²`. A conditional
matrix-normal draw uses column noise `Z R⁻ᵀ` for iid standard-normal
entries of `Z`. Both operations avoid rounding the dense Gram.

For two predictors with identical mean `c`, unit joint covariance and an
identity prior, one occurrence adds one unit of within-observation
precision per predictor, plus the outer product of `[c,c,1]`. The latter
contributes zero on `v=[1,−1,0]`. Its precision is therefore 4 after one
update and 6 after two. At `c=2²⁷` the correctly rounded float64 values of
`c²` and `c²+2` coincide. The independent rational fixture checks this
contrast, its inverse-precision form, the fitted nonzero coefficients and
noise scale, including a reversed input center. [Executable checks](../../tests/test_square_root_mniw.py)

**Joint NIW and MNIW draws.** To simulate a possible model, first draw its
noise covariance. Conditional uncertainty about the mean or coefficients
inherits that same noise scale. Let `L Lᵀ = Ψ`. Construct a lower triangular
`T` with independent standard normal entries below the diagonal and, for
zero-based `i`, diagonal `Tii = sqrt(χ²(ν − d + 1 + i))`. The reversed
Bartlett decomposition gives `TᵀT ~ Wishart(I, ν)`, so `S = L T⁻¹` gives
`Σ = S Sᵀ ~ IW(Ψ, ν)`. The implementation obtains the factors by solving
linear systems. [Axen, 2023](https://arxiv.org/abs/2310.15884)

With independent standard normal noise `z` or `Z`, draw the NIW location
as `μ + S z / sqrt(κ)`. For MNIW, let `C Cᵀ = Λ` and draw the full
regression matrix as `M + S Z C⁻¹`. Its column covariance is `Λ⁻¹`,
its row covariance is the sampled `Σ`, and its final column is the offset.
The independent checks in `tests/test_conj.py` cover the mean covariance,
mean precision, expected log determinant, and whitened conditional moments
in two strata of the sampled covariance.

**Gamma precision update** (gaussian_prec nodes sharing a τ edge):
αn = α0 + n/2, βn = β0 + Σ s_t / 2 — but note this one usually needs no
trial loop at all: it is the exact in-loop conjugate posterior the τ edge
already carries at the VMP fixed point (prior η + Σ node increments), which
is precisely why gaussian_prec is the mixed client and not a rollover client.

Checks: NIW/MNIW with hard stats and n → ∞ concentrate at the empirical
MLE; E_q[stats] with vague priors recover generating LGSSM parameters
(acceptance test); gaussian_prec fixed point equals the exact
Gamma-posterior when x is observed (conjugacy, zero collapse error).
Executable anchors: `tests/test_conj.py`, `tests/test_gauss_vmp.py`.

---
