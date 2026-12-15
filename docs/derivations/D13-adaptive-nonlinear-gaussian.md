[← Back to Derivations Index](README.md)

# D13 — Adaptive nonlinear Gaussian conditionals

### D13.1 Plain-English contract and portable model

A nonlinear sensor predicts an output from an input, then adds Gaussian noise:
`Y | X, theta ~ N(g_theta(X), V)`, with positive-definite `V`. The deterministic
function is the conditional mean. It does not remove the observation noise.
`FunctionSpec` names that function and a local approximation method; parameter
arrays and `V` are separate serialized blobs.

Both methods replace the curved sensor locally with a straight Gaussian model.
Taylor uses the slope at the current input estimate. Sigma points evaluate a
small, spread-out set of inputs to account for some of the curvature. When
neighboring factors change the input estimate, the approximation changes too.
Inference must settle both the messages and those changing approximations.
The reported energy belongs to the resulting Gaussian approximation. It has
no established upper or lower bound on the original nonlinear evidence.

### D13.2 Local approximation

Let the proper input cavity be `N(m,P)`. Write the approximate normalized
conditional as `f_c(y|x)=N(y; Ax+b, Omega)`, where `c=(A,b,Omega)`.
Taylor sets

```

For a serialized owner map `o(i,l)`, define the augmented drive feature
`φ=[x;1]` and its moment `M_t=E[φ φᵀ]`. The quadratic and linear
contributions of a shared coefficient add in Gaussian natural coordinates:

```text
η_u = η_prior,u + Σ_t Σ_{i,l : o(i,l)=u} κ_til E_t[φ]
Λ_u = Λ_prior,u + Σ_t Σ_{i,l : o(i,l)=u} E_til ω_bar_til M_t.
```

Each trial contributes once and each owner has one prior. When a gate is
unvisited its exposure and signed count are both zero. If the coefficients
depend only on the gate, summing over source regimes leaves exactly the
gate-wise likelihood of a source-free decision list. The four observed
transitions in `tests/test_recurrence_gate_owners.py` check this conditional
with independently enumerated branches and fixed expected PG auxiliaries.
They also reproduce the coefficient conditional of the pinned
`pypolyagamma` 1.2.2 decision-list regression at those auxiliaries.
The corresponding conditional call uses the authors’ `InputOnlyHMMTransitions`
at recurrent-slds commit `383ddac2472cdf3248c6e871baede9ecda6f14cb`
and pypolyagamma commit `0003d1be823972505427c1532adb8c71f5192e99`.
No posterior sample or full fitted trajectory enters that equality.
text
A = Dg_theta(m),    b = g_theta(m) - A m,    Omega = V.       (D13.1)
```

For input dimension `d`, the scaled unscented rule fixes `alpha=1, beta=2,
kappa=0`. Its points are `m` and `m +/- sqrt(d) chol(P)[:,i]`. The mean weights
are `w0=0`, `wi=1/(2d)`; the covariance weight at the center is two. With
`gbar=sum wi g(xi)`, cross covariance `C=sum wi (xi-m)(g(xi)-gbar)^T`, and
residuals `ri=g(xi)-gbar-A(xi-m)`, use

```text
A = C^T P^-1,   b = gbar - A m,
Omega = V + sum wi ri ri^T + 2 r0 r0^T.                     (D13.2)
```

This outer-product expression equals the regression residual covariance of
the declared sigma rule. Its weights are nonnegative; it avoids subtracting
two nearly equal covariance matrices. There is no ridge or clipping. A point
set whose perturbations cannot survive floating-point addition to `m` fails
with `UNREPRESENTABLE_SIGMA_POINTS`; it cannot silently report lost variance.
Affine functions recover the ordinary linear Gaussian factor under both
methods, within representable arithmetic.

**Input-readiness metadata, not a solver relaxation.**
`gaussian_readiness.input_readiness` distinguishes the existing proper-input
admission from numerical partial-information consistency and invalid/unresolved
inputs. It returns only an integer classification, never moments or a message.
The ordinary nonlinear rule remains strict; only the bounded startup program
consumes this helper to decide whether a neutral site may wait.

For a symmetric positive-semidefinite precision, a flat uninformed direction
has no quadratic term. Its linear term must also vanish to describe partial
Gaussian information. In exact arithmetic this is
`eta in Range(Lambda)`. Such a potential still has infinite integral over its
uninformed directions. A pseudoinverse covariance would instead declare zero
variance there, the opposite of missing information.

READY is exactly finite `eta` plus the existing strict propriety predicate.
The fallback checks finite symmetric information, nonnegative diagonals, and
exactly zero rows/columns and `eta` entries wherever a diagonal is zero.
Set `D_ii=sqrt(Lambda_ii)` on positive diagonals, using a dummy divisor one on
zero rows. The congruence `C=D^-1 Lambda D^-1` and transformed vector
`D^-1 eta` preserve the range question under coordinate-unit changes. Successive
division avoids overflowing `D_ii D_jj`. Mantissa/exponent scaling normalizes
the transformed vector `z` without overflowing the ratios or subtracting
large logarithms. If only coordinate directions are missing and the informed
principal block passes strict propriety, their range condition is structural;
no spectral cutoff is applied to weak proper directions in that block.
Fallback candidates containing subnormal information or precision entries are
INVALID: some JAX backends flush these values to zero during comparisons and
scaling. Integer bit checks distinguish them from exact signed zeros. This
conservative refusal does not change the existing READY predicate.

For other fallback candidates, symmetrize C and compute `C=V diag(lambda) V^T`
numerically. With dimension d, `eps=finfo(dtype).eps`, `s=||C||_infinity`, use

```text
E = ||C V - V diag(lambda)||_F
    + s (||V^T V - I||_F + 8 d eps).
```

This working error envelope includes decomposition residual, orthogonality
error and congruence/symmetrization rounding. Directions with `lambda>E` are
retained; require `lambda_min>=-E` and a nonempty proper retained subspace.
Let `gap` separate the smallest retained and largest discarded eigenvalues.
Require `gap>2E` and `u=E/(gap-2E)<=sqrt(eps)`; otherwise refuse the fallback,
rather than widening its compatibility band to a substantial fraction of the
information vector. For each discarded coordinate j require

```text
|v_j^T z| <= 16 d eps (|V|^T |z|)_j + (u + 4 eps) ||z||_2.
```

The terms cover null-dot rounding, eigenbasis uncertainty and transformed-vector
division error. All classifications are nondifferentiated metadata. INVALID
includes unresolved numerical cases; it does not prove the complete model has
no posterior. PARTIAL is **numerical consistency at this resolution**, not an
exact-rank theorem: `C=[[1,1+2eps],[1+2eps,1]]` has tiny negative curvature,
and `C=ones(2,2), eta=[1+eps,1-eps]` has a tiny incompatible linear term, yet
both can lie inside the rounding band. This metadata cannot authorize a finite
Gaussian approximation or certify convergence. Noise, parameters, output
potentials and admitted function evaluations remain separate obligations.
`tests/test_gaussian_readiness.py` pins these limits, structural zeros, rotated
nullspaces, mixed units, weak-gap refusal and batched float32/float64 behavior.

**Bounded startup, separate from the equations.** A fresh chain can receive
partial goal information before its proper forward prior. The startup program
freezes eligibility from exact zeros in both outgoing roles, including checks
that stored subnormals are not mistaken for zero. A site may defer only if it
was neutral at run entry, has never been admitted in this run, and its input is
PARTIAL. It retains its existing outgoing information without selecting a mean,
forming sigma points, evaluating the physical function, or publishing moments
or energy. Admission latches when a READY input executes. Loss of readiness
after admission, or at any established site, is a failure, not a new startup.

Noise and parameters, output finiteness/symmetry and observed values are checked
before waiting. An unobserved output also needs the principal block `W+Lambda_o`
to be proper. This is necessary for the Taylor tilt. For sigma regression,
`Omega=V+positive_semidefinite_correction`, hence `Omega^-1 <= W`; an invalid
`W+Lambda_o` cannot be rescued by that correction. Output potentials themselves
may be indefinite; startup does not impose an input-style PSD condition on them.
All admitted function/tilt failures retain their ordinary diagnostic reason.

Scalar conditional execution within a serial member map prevents deferred
runtime evaluations; the complete startup step uses sequential outer batching
as well. Merely placing a conditional inside an ordinary vmap would not provide
this guarantee. Ordinary neighbors propagate using the unchanged schedule.
Every startup sweep is charged to `n_iters`. Trust solving starts only when all
adaptive input cavities are READY and the current chart reference is proper.
Pending startup exhaustion reports `local_budget` and the pending factor, with
no finite-energy entry. A global chart obstruction without an unready adaptive
factor has no invented factor attribution. Zero budget performs no startup.
Run-local latches do not change checkpoint representation; each new run applies
the declared neutral-at-entry convention.

`tests/test_adaptive_startup.py` checks actual deferred callback suppression,
outer batching, both-role site ownership, admission latches, invalid models,
exact budget exhaustion and float32 affine planning against dense evidence.
The opt-in affine tests in `tests/test_cstr_planning.py` check fresh and seeded
starts against the independent Gaussian oracle. Its strict-update mechanism
tests call strict sweeps without startup; they no longer describe public fresh-run
failure. Finite reactor physics remains a separate envelope obligation.

### D13.3 Tilted moments and replacement sites

Let incoming cavity natural parameters be `(eta_x,Lambda_x)` and
`(eta_y,Lambda_y)`, and `W=Omega^-1`. For unobserved output, the normalized
Gaussian tilted belief has information vector and precision

```text
h = [eta_x - A^T W b; eta_y + W b],
Q = [[Lambda_x + A^T W A, -A^T W],
     [-W A,                Lambda_y + W]].                  (D13.3)
```

Its mean is `Q^-1 h`, covariance `Q^-1`. Each replacement site is the marginal
natural parameter minus its cavity parameter. This is the EP cavity convention;
adding the old site again would double count evidence. Finite individual sites
may have negative precision. The tilted belief and combined edge beliefs must
remain proper.

The implementation evaluates the same subtraction by Schur elimination,
preventing a very strong input cavity from numerically erasing a weak site:

```text
S = W + Lambda_y,
Lambda_site,x = A^T sym(W S^-1 Lambda_y) A,
eta_site,x = A^T W S^-1 (eta_y - Lambda_y b).               (D13.4)
```

The forward site is the predictive Gaussian with mean `A m+b` and covariance
`Omega+A P A^T`. For observed `y`, the input site is exactly
`(A^T W(y-b), A^T W A)`; its tilted covariance is
`(Lambda_x+A^T W A)^-1`. The DATA predictive excludes its own observation.
The zero output covariance in an observed node readout represents conditioning,
not a singular latent Gaussian belief. Missing observations use (D13.3).

A vacuous input returns neutral dependent messages without choosing a mean.
Its final energy is infinite. Invalid noise, required cavity, function value,
Jacobian, tilted covariance, or unrepresentable output returns explicit failure
facts and shape-preserving NaNs. All computed moments and messages are checked,
not merely the matrix before solving. No invalid final belief certifies success.

### D13.4 Energy and conditional stationarity

For fixed coefficients `c`, the node contributes

```text
F_f(q_f;c) = E_qf[log q_f - log N(y; A x+b, Omega)].         (D13.5)
```

Every Gaussian normalization constant is included. For observed output the
entropy is over the latent input only. For an unobserved joint of dimension
`n=di+do`, mean `mu`, covariance `Cq`, and residual map `B=[-A,I]`, this is

```text
F_f = 1/2 [-log det Cq - n(1+log(2 pi))
            + do log(2 pi) + log det Omega
            + (B mu-b)^T W(B mu-b) + tr(W B Cq B^T)].       (D13.6)
```

The full frozen Gaussian Bethe energy sums node terms and adds `H(q_e)` on
each interior Forney edge, correcting the duplicated negative edge entropy.
At a selected moment endpoint the constraints equate the first and second
moments of node and edge beliefs. Variation of this constrained functional
with fixed `c` gives a Gaussian node density proportional to its conditional
and incoming sites; variations of the moment multipliers give the endpoint
moment equations. Thus (D13.3) plus marginal cavity subtraction implements
conditional frozen-factor stationarity. Unselected density constraints are
also constraints on this declared Gaussian surrogate; they do not preserve
the original curved node density exactly.

Adaptive inference additionally requires `c_f=C_f(cavity_f)` by (D13.1) or
(D13.2). These coefficient equations are separate from frozen-factor energy
stationarity. In particular the total derivative of `F(q;C(q))` contains the
coefficient derivative, and need not vanish at the adaptive fixed point.
Implicit gradients must differentiate all of this dependence; an envelope or
stop-gradient shortcut is not justified.

Executable local anchors: `test_nonlinear_rules.py` compares both methods and
both dtypes with analytic linear Gaussian messages/energy, checks the nonzero
sigma residual covariance, permits negative sites, tests strong-cavity
cancellation and unrepresentable sigma points, and compares the frozen cubic
posterior with refined dense-grid quadrature. That selected fixture has
Hellinger limits 0.16 for Taylor and 0.10 for sigma points; this is not a claim
that sigma points are more accurate for every nonlinear model.

The reconstructed reactor investigation (`tests/test_cstr_planning.py`) makes
the proper-input requirement explicit. A finite positive-semidefinite precision
with a null direction describes an unnormalized partial-information potential,
not a degenerate Gaussian with covariance equal to its pseudoinverse. Taylor
and sigma-point propagation therefore cannot use that pseudoinverse as an input
belief. A proper global posterior does not imply every cavity is initially
proper: partial goal information can arrive before a forward prior. The affine
limit agrees with independent dense Gaussian conditioning from both a fresh
neutral state admitted by D13.2 startup and a proper exact initialization.
Strict local updates without startup still reject the partial cavity. Broad
proper input beliefs pose a separate problem: the retained
fixed-step RK4 function can return nonfinite values or values too large to form
second moments. No change to message normalization fixes that physical-function
evaluation. The fixture labels all reconstructed choices; the original failed
caller and its process/goal precision settings are unavailable.

### D13.5 Adaptive residual globalization and certification

Let `s` be the gauge-reduced Gaussian message coordinates of D7. Information
vectors and independent symmetric precision entries are whitened by a fixed
proper reference belief. A complete update `T(s;theta)` rebuilds every local
coefficient from the current cavity, reconstructs attached exact islands, and
returns all replacement sites. The adaptive equations and merit are

```text
R(s;theta) = T(s;theta) - s = 0,
Phi(s) = 1/2 ||R(s;theta)||^2.                              (D13.7)
```

The Gaussian chart is already dimensionless, so these equations retain unit
weights. In particular an initially zero residual does not receive inverse
machine-epsilon weight. D7's trust-region method computes Jacobian-vector and
transpose-Jacobian-vector products of this full map, using truncated conjugate
gradients and a Cauchy fallback. It forms no dense whole-graph Jacobian. Trial
steps are accepted only with finite proper candidate beliefs and sufficient
actual/predicted residual-merit reduction. A failed auxiliary proposal cannot
enter acceleration history. Plain fixed damping is not a substitute for this
globalization, and the surrogate itself is not assumed to decrease.

Initialization uses the budgeted startup program of D13.2 to propagate actual
messages to obtain a proper reference. A waiting partial input supplies no
invented approximation point or finite energy. Every composed startup sweep
consumes `n_iters`; the remaining budget covers outer solves. There is no
uncounted adaptive priming or later admission retry. Discrete support changes
retain their graph-size-bounded chart restarts. Map-evaluation counts include
discovery and trial work. If startup cannot obtain a proper reference within
budget, it returns a non-converged machine-readable termination reason.

Certification requires both

```text
max_i |R_i| / (1+|s_i|) <= tau,
|F(T(s))-F(s)| <= tau (1+|F(s)|),                            (D13.8)
```

with finite values and `tau=max(requested_tol,64 eps(dtype))`. These are full
adaptive residual and surrogate-change checks, not a small accepted-step test.
The returned point is the certified `s`, not `T(s)`: without a contraction
bound, a small residual at `s` does not imply a small residual at its successor.
The candidate, trust and auxiliary paths obey this same handoff;
`test_success_returns_the_certified_point_not_its_expansive_successor` checks
expansive maps in both dtypes with host and JIT callbacks.
Neither a stationary non-root of the residual merit nor an exhausted trial
budget is convergence. Conditioning, failure facts, and exact-island
reconstruction are shared by flooding and mixed schedules. Whole-run control
is host-side; local maps and the trust kernel remain JIT/vmap compatible.

`test_mutually_changing_cavities_match_independent_site_root` uses a prior
`N(0,1)`, two cubic sensors `g(x)=x+0.3x^3` with variance 0.2, and conflicting
Gaussian evidence centered at +/-0.3 with variance 0.2. Each input cavity
contains the other sensor's site. Independent four-site root equations give
latent variance 0.156421040551 for Taylor and 0.139520070577 for sigma points;
the engine checks both schedule routes against these values.
`test_rejected_trials_cannot_poison_acceleration_or_claim_small_step_convergence`
uses evidence +/-1.5 and variances 0.05 to exercise rejected proposals and
honest budget exhaustion. Affine full-ledger parity, float32 coordinate units,
distinct per-instance parameters/observations, and Colony certificates have
separate anchors in `test_nonlinear_engine.py`.


### D13.6 A directed solution on the reactor chain

In the PR 185 reactor fixture each transition chooses its Taylor coefficients
from its input cavity. Removing that transition disconnects the upstream
state and its local observation from every downstream goal. A forward filter
therefore determines the coefficients at every transition in order. For
filtered mean and covariance $(m,P)$, its outgoing predictive is
$N(g(m), A P A^T + Q)$, where $A$ is the Jacobian at $m$. A backward
Gaussian likelihood pass with these coefficients returns all remaining
transition messages, including the influence of the future goals on the
current coolant decision. Reapplying D13 at these cavities reproduces the
same coefficients. The frozen surrogate is a normalized Gaussian chain, so
its Bethe ledger at this fixed point equals the negative log likelihood of
the bound observations and goal data under that surrogate.

The independent CPU reference in `tools/benchmark_cstr_chain.py` uses the
fixture's original RK4 function and Jacobian, checks both directions by
integrating each two-state Gaussian, and compares the node/edge ledger with
the sum of the innovation log losses. Its `--stock-rules` check evaluates
the registered local equations. This reference covers the float64 positive-noise
Taylor fixture. The mutually changing cubic-sensor cavities in D13.5 violate
the prefix dependency used by the proof. Automatic schedule selection and
production execution retain the existing D13.5 path.
