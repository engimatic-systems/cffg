[← Back to Derivations Index](README.md)

# D3 — Gaussian mixtures: hybrid collapse rules and the bounded ledger (cff-pksr)

### D3.1 The plain-English version

A switching Kalman filter has a discrete "which regime are we in?" variable
steering a continuous state: x' = A_s x + b_s + noise, with s categorical.
The node connecting them, `gaussian_mixture_linear(out, in, selector)`, is
the continuous sibling of `transition_mixture`. Exact inference is
exponential (every regime *sequence* spawns its own Kalman filter), so every
practical algorithm — IMM, assumed-density filtering, RxInfer's switching
models — does the same thing: wherever a message would be a *mixture* of
Gaussians, replace it with the single Gaussian that has the mixture's mean
and covariance ("moment matching", "collapse"). Three subtleties make the
difference between folklore and a correct implementation:

1. **The message to the selector is exact and free.** "How much does each
   regime explain the data?" is a per-regime Gaussian integral — the joint
   log-partition of (node × both Gaussian neighbours' messages). No
   approximation, closed form.
2. **The collapse weights are direction-dependent.** Collapsing the
   *forward* message (to `out`), the components' masses are identical, so
   the weights are exactly the incoming selector probabilities. Collapsing
   the *backward* message (to `in`), each component carries a different
   evidence scale c̃_s·Z_s — engine messages are deliberately scale-free,
   so these factors must be rebuilt inside the rule or the weights are
   silently wrong.
3. **The free-energy ledger stays *almost* exact.** The node belief
   q(y, x, s) is a labelled mixture whose joint entropy is closed form
   (H(s-marginal) + Σ_s ρ_s·H[Gaussian_s]) — node energies are exact for
   the beliefs the engine holds. The single approximation in the reported
   BFE: interior Gaussian *edge* entropies score the collapsed Gaussian,
   and a Gaussian is the max-entropy distribution for given moments, so
   each such +H term is an over-estimate and the reported BFE is a **lower
   bound** (optimistic) relative to the mixture-Bethe value at the same
   moments. Same optimistic-bound semantics as the GFE composite
   (LIMITATIONS S1c); pinned by a bound-direction test.

### D3.2 Rules (f_s(y,x) = N(y; A_s x + b_s, V_s), W_s = V_s⁻¹, K regimes)

Incoming: μ_o = (η_o, Λ_o) on out, μ_i = (η_i, Λ_i) on in (information form,
scale-free), μ_e(s) selector log-message. Z(η, Λ) := (2π)^{d/2}
det(Λ)^{−1/2} exp(½ηᵀΛ⁻¹η) is the unnormalized-Gaussian mass. Components
not yet normalizable fall back to a vacuous message mid-flooding; improper
ledger beliefs give +inf. After admission, collapse also verifies its computed
component covariances, means, collapsed covariance and final precision.
Arithmetic failure there emits nonfinite messages, not a dummy inverse or
invented regularization. Exact-zero selector components are masked before
moment products. `tests/test_mixture_collapse.py` pins this distinction with
independent multidimensional moments, overflow, support and derivative cases.

**→ selector (exact).** Per regime, the joint over (y, x) of node × μ_o × μ_i
has (same blocks as `gauss.linear_energy`):

    Λ_J(s) = [[W_s+Λ_o, −W_sA_s], [−A_sᵀW_s, A_sᵀW_sA_s+Λ_i]],
    η_J(s) = [W_s b_s + η_o, −A_sᵀW_s b_s + η_i]

    log μ(s) = log Z(η_J(s), Λ_J(s)) − ½ b_sᵀW_s b_s + ½ log det(W_s/2π·I…)
             = log Z(η_J, Λ_J) − ½ b_sᵀW_s b_s + ½ log det W_s − ½ d_y log 2π.

Guard: W_s and Λ_J(s) ≻ 0 for all s, else uniform. (Prior variant f_s(y) = N(y; m_s,
V_s): require Λ_J = W_s + Λ_o ≻ 0; log μ(s) = log Z(W_s m_s + η_o, W_s + Λ_o)
− ½ m_sᵀW_s m_s + ½ log det W_s − ½ d log 2π.)

**Stable relative evidence.** The formula above subtracts large canonical
Gaussian constants. For proper input information, integrate the normalized
predictive N(m_s,C_s), with m_s=A_s Λ_i⁻¹η_i+b_s and
C_s=W_s⁻¹+A_s Λ_i⁻¹ A_sᵀ, against the output potential instead. The omitted
input log partition is common to all selectors. The prior-mixture variant
uses its supplied m_s and C_s=W_s⁻¹ directly.

Choose any common finite anchor a. Write C_s=L_s L_sᵀ,
r=η_o−Λ_o a, δ_s=m_s−a, and G_s=I+L_sᵀΛ_o L_s. Then

    u_s = G_s⁻¹ (L_s⁻¹δ_s + L_sᵀr),     p_s = L_s u_s,
    score_s = ½ rᵀp_s + ½ rᵀδ_s − ½ δ_sᵀΛ_o p_s − ½ log det G_s.

This drops only the common output log potential at a. Completing the square
gives the shifted posterior mode p_s; its stationarity equation
C_s⁻¹(p_s−δ_s)=r−Λ_o p_s reduces the mode objective to the expression above.
It avoids subtracting both canonical log partitions and large movement
quadratics. Λ_o may be singular or symmetric indefinite provided G_s is
positive definite. In particular, do not discard a linear term η_o in a
null direction of Λ_o.

`mixture_evidence.py` chooses the output pseudomode clipped to the component
mean bounds, so a weak output precision cannot put the anchor arbitrarily far
from the predictive cloud. The anchor is nondifferentiated: its derivative
changes only a component-common constant and hence cancels from normalized
weights. Actual computed covariances, G_s, solves and scores must be valid;
safe-solve placeholders never certify evidence. For improper input information,
the original integrable-joint formula remains necessary: its component masses
can contain selector-dependent Jacobians, such as 1/|A_s| in one dimension.
An unused branch is sanitized before arithmetic to keep derivatives finite.

Selector messages, node-energy responsibilities and learning statistics share
these relative scores. Absolute Gaussian entropies and expected log factors
are unchanged; forward weights and backward mass reconstruction are separate.
`tests/test_mixture_evidence.py` checks independent overlap probabilities,
displaced means, partial observations, nullspace linear terms, integrable
negative precision, improper-input Jacobians, derivatives and invalid
intermediates. `tests/test_hybrid_planning.py` checks retained float32 log odds
without a canonical-cancellation allowance.

**→ out (collapsed forward).** Component s: the scale-free forward
predictive (η_f(s), Λ_f(s)) = `linear_forward`(μ_i; A_s, b_s, W_s). Masses
∫∫ f_s μ_i dy dx = ∫ μ_i are s-independent, so weights w_s = softmax of the
incoming selector log-message alone. Moment match:

    m̄ = Σ w_s m_s,   C̄ = Σ w_s (C_s + m_s m_sᵀ) − m̄ m̄ᵀ,
    (m_s, C_s) = (Λ_f⁻¹η_f, Λ_f⁻¹);   message = (C̄⁻¹ m̄, C̄⁻¹).

Guard: every supported component must be normalizable, else vacuous. For
proper incoming Λ_i, compute the predictive covariance V_s + A_s Λ_i⁻¹ A_sᵀ
and check each computed covariance and precision. Otherwise the Schur
projection's retained eigenvalues, not positivity of its rounded reconstructed
matrix, certify full output rank. An explicitly discarded null direction
cannot become information merely because matrix multiplication rounds it up.

**→ in (collapsed backward, the weight trap).** Component s: scale-free
(η_b(s), Λ_b(s)) = `linear_backward`(μ_o; A_s, b_s, W_s), plus the scale the
engine's convention dropped:

    log c̃_s = log ∫ N(y; b_s, V_s) μ_o(y) dy
             = log Z(W_s b_s + η_o, W_s + Λ_o) − ½ b_sᵀW_s b_s
               + ½ log det W_s − ½ d_y log 2π.

Weights w̃_s ∝ exp(μ_e(s)) · c̃_s · Z(η_b(s), Λ_b(s)); moment match as above.
Guard: every supported component must inform all d_x input directions,
else vacuous. For proper W, G = W(W + Λ_o)⁻¹Λ_o has exactly the same
nullspace as Λ_o. Consequently rank(A_sᵀ G A_s) equals rank(U₊ᵀ A_s),
where U₊ spans the retained informed subspace of Λ_o. Use this incoming
subspace, not eigenvectors contaminated by the Schur subtraction. For this
rank-only calculation, first equilibrate Λ_o = D C D by its positive diagonal
entries and transform A_s to D A_s. This congruence preserves the rank question
without letting unrelated coordinate units erase an informed direction.
When Λ_o
is proper, the question reduces to rank(A_s); no eigenvalue cutoff is applied
to its weak but proper information. Singular Λ_o is allowed when its informed
subspace still spans every input direction.

Before equilibration, the U₊ᵀ A_s projection is screened against dtype-relative
roundoff in these equilibrated coordinates: 16 d_y eps(dtype) times the
componentwise product |U₊ᵀ| |D A_s|,
plus an eigenspace-uncertainty allowance proportional to
scale(C)/λ_j times each transformed input column's norm for retained eigenvalue λ_j.
This prevents both cancellation and uncertain spectral directions from being
amplified into information. Unresolved near-null directions remain vacuous.
Rank analysis then equilibrates columns and rows and compares singular values
with 16 max(d_y,d_x) eps(dtype) times the largest; it is auxiliary and
nondifferentiated. This numerical-rank decision does not add a precision floor
or tighten the shared Gaussian propriety predicate. Invalid computed
covariances or precisions produce nonfinite failure evidence, not the vacuous
initialization fallback. `tests/test_mixture_rank.py` pins rotated nullspaces,
proportional columns, retained subspaces, coordinate scales, overflow and
proper-branch derivatives in both supported floating precisions.
Components outside exact selector support do not take part in
moment or score arithmetic, nor in these component-admission guards.

**Node energy (exact for the held beliefs).** ρ_s = softmax over s of
[μ_e(s) + log μ(s)-integrand above]; q(y,x|s) is Gaussian with (η_J, Λ_J):

    F_a = −H(ρ) − Σ_s ρ_s H[q(y,x|s)] − Σ_s ρ_s E_{q|s}[log f_s],

with E_{q|s}[log f_s] = ½ log det W_s − ½ d_y log 2π − ½ (r_sᵀW_s r_s +
tr(W_s J_s Σ_J J_sᵀ)), r_s = J_s m_J − b_s, J_s = [I, −A_s] — the
`gauss.linear_energy` residual algebra per component. The selector edge and
the Gaussian edges keep their standard interior +H corrections; the Gaussian
ones use collapsed beliefs, which is the ledger's one bounded term (D3.1.3).

Checks: for normalizable, numerically valid components, K = 1 reduces every
rule to the plain `gaussian_linear` rules and
the energy to `linear_energy`. Vacuous μ_e ⇒ w_s uniform in the forward
collapse. A_s ≡ A, b_s ≡ b, V_s ≡ V across s ⇒ collapse is exact (mixture
of identical Gaussians) and F_a reduces to linear_energy + H-cancellation
on the selector edge. Executable anchors: `tests/test_mixg.py` (quadrature
moments/energy, weight-trap regression, bound direction),
`tests/test_switching_kf.py` (enumeration + independent collapsed-smoother
parity).

Partial-goal planning is a distinct limitation. In the retained two-dimensional
state chain with scalar position goals, every backward mixture component stays
rank one and the declared fallback is vacuous. Forward initialization eventually
makes the ledger finite, but later goals still cannot influence the first
action. `tests/hybrid_planning_fixture.py` independently computes this fixed
point's collapsed forward moments and local joint-mixture Bethe terms;
`tests/test_hybrid_planning.py` checks both numerical convergence and the absence
of distant-goal influence. No exact smoothing or useful-lookahead claim follows.

### D3.3 When the goal specifies only position

The retained PCGym model tracks position and velocity. At each step it can choose
one of three actions, each giving the system a different push. The experiment
starts from the same uncertain position and velocity every time. Each desired
position is entered as a noisy observation. We ask which first push is most
consistent with *all* those observations. At two steps we can answer by trying
all nine pairs of pushes. Changing only the second desired position from 0 to
2 switches the answer from action 0 to action 2. The current solver gives
exactly the same first-action distribution both times.

| Steps | Last desired position | Current first choice | Exact first choice | Gaussian approximation to future pushes |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 (78.6921%) | 0 (78.6921%) | 0 (78.6921%) |
| 1 | 2 | 2 (84.2798%) | 2 (84.2798%) | 2 (84.2798%) |
| 2 | 0 | 0 (78.6921%) | 0 (98.8740%) | 0 (98.8711%) |
| 2 | 2 | 0 (78.6921%) | 2 (97.0204%) | 2 (96.9940%) |
| 15 | 0 | 0 (78.6921%) | 0 (99.999673%) | 0 (99.997686%) |
| 15 | 2 | 0 (78.6921%) | 0 (99.999608%) | 0 (99.998143%) |

**What the current update loses.** For action $s$, the next state has mean
$Ax+b_s$ and covariance $Q$. The goal observes $Cx'+d$ with variance $R$.
Integrating out the next state gives the backward likelihood
$N(g;hx+Cb_s+d,S)$, where $h=CA=(0.98722946,0.08338833)$
and $S=R+CQC^T=0.00261554$. It tells us something about one combination
of position and velocity. Moving perpendicular to $h$ leaves the predicted
goal unchanged. D3 requires a normalized component over the whole input
state for its mixture collapse. This likelihood is flat along that perpendicular
direction, so D3 sends a constant message and loses the informative direction
as well. The public solver reaches its declared fixed point in 2, 3 and 16
sweeps at the three horizons.

**A bounded alternative.** Here the actions share $A$ and $Q$. For the last
goal, write the mixture in the scalar coordinate $v=hx$. Component $s$ has
mean $g-Cb_s-d$ and variance $S$. With action probabilities $p_s$, a Gaussian
with the same two moments has mean $m=g-d-E_p[Cb_s]$ and variance
$V=S+\mathrm{Var}_p(Cb_s)$. Its precision on the original state is
$h^T h/V$ and its information vector is $h^T m/V$. It assigns exactly zero
precision perpendicular to $h$. At the preceding state, the local goal also
contributes information along $C=(1,0)$. Together $C$ and $CA$ span both
dimensions on this fixture. A calculation that assumes every goal across time
shares one null direction would lose that information.

For the numerical comparison we keep each possible first action explicit.
At every *later* step, we replace the independent random push $b_s$ by Gaussian
noise with mean $E_p[b_s]$ and covariance $\mathrm{Cov}_p(b_s)$, added to
the existing process noise. Three Gaussian filters then give all first-action
weights in work linear in the horizon. This preserves the common-direction
terminal moments above. Different action-dependent dynamics, noise or
informative directions require their own derivation. The deferred full-tilt
expectation-consistency proposal would include the incoming state belief
before matching moments. That would define a different approximation and
require its own energy calculation.

**How we checked.** For the exact answer we enumerate every action sequence
with positive prior mass. For each sequence we multiply its prior probability
by the normalized Gaussian density of each successive goal conditional on the
preceding goals. Summing those quantities by first action and normalizing gives
the first-action distribution. Their total is the goal evidence $Z$. The tool
accumulates log densities and counts all 14,348,907 sequences at 15 steps.
A second calculation constructs the joint Gaussian for the entire vector of
goals for each short sequence and checks its density directly.

Agreement on an action can hide a large error in how well the model explains
the goals. At two steps with final goal 2, the exact log evidence is −422.725
nats and the Gaussian approximation gives −422.439. At 15 steps they are
−938.724 and −870.939. The approximation overstates the log evidence by
67.785 nats and predicts the opposite direction of the tiny change in the
first-action probability. The current solver reports its own local Bethe
free energy. Each of those three scores has a separate field in the results.

Reproduce all six rows and their three-action distributions with
`uv run python tools/partial_goal_comparison.py --native`. The independent
density, exact-zero action support, singleton, rank and consumer-float32
checks run with `uv run pytest -q tools/partial_goal_comparison_check.py`.
The fixture measures inference for specified goals. Closed-loop control
performance needs a separate experiment.

### D3.4 Exact backward likelihoods for switching affine chains

**In plain English.** A destination can tell us something about an earlier
state even when it leaves some coordinates entirely free. For each possible
sequence of pushes, carry a function that scores the future goals for each
possible present state. An unconstrained direction simply leaves the score
unchanged along that direction. Keep the constants in that function so that
scores from different sequences can be compared. At the start, average each
score over the initial state belief and weight it by the probability of the
sequence. Summing the weights with a given first push gives its posterior
probability after normalization.

For a fixed suffix of actions write the likelihood as
$\ell(x)=\exp(c-\tfrac12\|Bx-v\|^2)$. The terminal likelihood before adding
any goals is one (zero rows and $c=0$). For an observed goal
$y\sim N(Hx+d,R)$, let $S$ be the lower Cholesky factor of $R$.
Append $S^{-1}H$ to $B$ and $S^{-1}(y-d)$ to $v$. Subtract
$\sum_i\log S_{ii}+\tfrac{\dim y}{2}\log(2\pi)$ from $c$.
This also works when $H=0$, in which case the goal contributes only a
constant density. A missing goal integrates to one.

For action $s$, the transition is $x'\sim N(A_s x+b_s,Q_s)$.
Under this law $Bx'-v$ is Gaussian with mean $BA_s x+Bb_s-v$ and
covariance $BQ_s B^T$. Integrating the exponential quadratic is a
convolution with a unit-covariance Gaussian. With
$T T^T=I+BQ_s B^T$, the pullback has residual parameters

$$
B'=T^{-1}BA_s,\qquad v'=T^{-1}(v-Bb_s),\qquad
c'=c-\sum_i\log T_{ii}.
$$

This integrates the normalized transition over its *output*. It applies to
rectangular or singular $A_s$ and to goal maps with different null spaces.
Combining another goal stacks its residual rows. Integrating the final
likelihood over the proper Gaussian initial belief gives the normalized
goal density $L_s$ for each complete path $s$. Here $s$ denotes a whole
sequence when it indexes $L_s$ and its prior $\pi_s$.

The path posterior is $q_s=\pi_sL_s/Z$, with $Z=\sum_s\pi_s L_s$. For each
path the continuous posterior is exact, so its conditional variational
free energy is $-\log L_s$. Keeping the discrete entropy gives the complete
energy in nats,

$$
F=E_q[-\log L_s]+E_q[-\log\pi_s]-H(q)=-\log Z.
$$

The entropy here is that of the **joint action sequence**. Observing a goal
can make neighboring actions dependent even with independent action priors.
The public result exposes all three terms. The implementation works in log
space across supported paths and counts those paths before expanding them.
The two-step test independently integrates a joint Gaussian over the observed
goals for each of the nine paths and compares both destinations through the
public planner. [Planning tests](../../tests/test_hybrid_goal_planning.py)

---

### D3.5 Compact action marginals for shared affine dynamics (research)

**In plain English.** Keep track of how likely each push is at each step.
Given a choice of pushes, keep the full uncertainty about position and
velocity. This saves work by giving up the ability to say that two pushes
are individually plausible but unlikely to occur together. We can measure
the cost of that assumption on a short chain. The candidate is an offline
calculation in `tools/compact_goal_score.py`.

Use independent priors $\pi_t(u_t)$ and the D3.3 dynamics. Actions can
change the additive offset $b_t$; the state transition matrix, noise and
goal measurement model are shared across choices. With fixed observations
$y$, use the variational family
$q(x,u)=p(x\mid u,y)\prod_t q_t(u_t)$. Integrating out $x$ for a given
sequence gives a joint Gaussian for $y$ whose mean is affine in the
stacked offsets and whose covariance is independent of them. Thus its
negative log density $f(b)$ is quadratic in $b$. Write $J_{tt}$ for the
diagonal time block of its Hessian. Independence across times under $q$
gives the following exact free energy **for the approximation**:

$$
F(q)= f(E_q[b])+\tfrac12\sum_t\operatorname{tr}
  \big(J_{tt}\operatorname{Cov}_{q_t}(b_t)\big)
  +\sum_t D_{\rm KL}(q_t\Vert\pi_t).
$$

The gap $F(q)+\log p(y)$ equals
$D_{\rm KL}(\prod_t q_t\Vert p(u\mid y))$. An independent test evaluates
the same objective directly from the joint Gaussian densities of the goal
observations for every two-step path.

The implementation uses Kalman innovations to avoid storing the stacked
covariance. Let $z_t=y_t-d_t$ be the goal minus its measurement offset,
$S_t$ the innovation covariance, $K_t$ the Kalman gain and
$D_t=A_{t+1}(I-K_t C_t)$. Using the suffix mean offsets, accumulate the
quadratic and linear terms of the future cost on the predicted state:

$$
\begin{aligned}
J_{tt} &= C_t^T S_t^{-1}C_t+D_t^T J_{t+1,t+1}D_t,\\
h_t &= C_t^T S_t^{-1}z_t+
D_t^T\big[h_{t+1}-J_{t+1,t+1}(A_{t+1}K_t z_t+E[b_{t+1}])\big].
\end{aligned}
$$

At the terminal step the suffix terms vanish. Go forward, using the
updated filtered mean $m_{t-1}$ for the prefix. The log weight for choice
$k$ is $\log\pi_t(k)+b_{tk}^T(h_t-J_{tt}A_t m_{t-1})
-\tfrac12 b_{tk}^T J_{tt}b_{tk}$. Normalize on the declared support and
advance the filter with the updated mean offset. Each coordinate update
minimizes $F$ with the other action marginals held fixed. One sweep needs
one backward and one forward pass with fixed-size work per step at fixed
state, observation and action dimensions. The number of sweeps to a fixed
point can vary. A fixed point can be a poor fit to a correlated action
posterior. The compact candidate's objective belongs to this variational
family. Ordinary `Engine.run` continues to use the D3 mixture ledger.

### D3.6 Adjacent action pairs for shared affine dynamics

**In plain English.** A plan can call for a left push followed by a right push,
or a right push followed by a left push. Reporting only the odds of each push
loses that instruction. Give each action a distribution conditional on the
preceding action. Overlapping pairs then agree about their shared action.
The paired calculation in `Engine.plan_hybrid` uses the same observed affine
Gaussian model as D3.5. It can encode any two-step action distribution.

Write $K_t(k\mid j)$ for an action conditional, using a single dummy
predecessor at the first step. The joint approximation is
$q(x,u)=p(x\mid u,y)\prod_t K_t(u_t\mid u_{t-1})$. Let $f(u)=-\log p(y\mid u)$
include all Gaussian normalizers. Its variational free energy is

$$
F=E_q\!\left[f(u)+\sum_t\log\frac{K_t(u_t\mid u_{t-1})}{\pi_t(u_t)}\right],
\qquad F+\log p(y)=D_{\rm KL}(q(u)\Vert p(u\mid y)).
$$

For a forward evaluation, propagate the mean and covariance of the predicted
Kalman mean across action histories conditional on the last action. When paths
meet at an action, use the law of total covariance. The innovation score then
has the usual squared residual at the conditional mean plus a trace term for
its spread. The Kalman innovation covariance already integrates process,
measurement and initial-state uncertainty. The extra spread accounts for
uncertainty in the action history. This procedure retains cross-time action
covariances in the score.

For a backward update, subtract a reference predicted trajectory obtained
using prior-mean pushes. Write $z_t$ for the resulting predicted-mean
displacement and $d_k$ for the centered push. With $D_t=A(I-G_t C)$ and
Kalman gain $G_t$, the next displacement is $z_{t+1}=D_t z_t+d_k$ when the
next action is $k$. Conditional on the current action $j$, future expected
cost starting at the current observation has the form

$$
V_{tj}(z)=\tfrac12 z^\top J_t z+\ell_{tj}^\top z+c_{tj}.
$$

At the last step this is the local innovation cost. For earlier steps add to
the local innovation cost the following expectation over the next action:

$$
\sum_k K_{t+1}(k\mid j)
  \left[V_{t+1,k}(D_t z+d_k)+\log\frac{K_{t+1}(k\mid j)}{\pi_{t+1}(k)}\right].
$$

The curvature $J_t$ is shared by all actions, as in D3.5. In a forward pass
let $\mu_j=E[D_{t-1}z_{t-1}\mid u_{t-1}=j]$, using the updated prefix.
The best response is $K_t(k\mid j)\propto\pi_t(k)\exp[-V_{tk}(\mu_j+d_k)]$.
Averaging the quadratic over the prefix adds a covariance term common to
every choice in that row, which cancels in normalization. The first row has
$\mu=0$. The algorithm keeps the old suffix while updating successive rows
in time order. Each coordinate minimizes the declared objective conditional
on the others. At fixed state and observation dimensions a sweep and score
take $O(TK^2)$ work for $T$ steps and $K$ live actions. A fixed point
certifies neither a global minimum nor a bound on the required sweep count.
The paired solver reports budget exhaustion and raises on unrepresentable
positive conditional or adjacent probabilities.

**Bad news for delayed coordination.** In a three-step example the transition
swaps two state coordinates and each push adds $3s_t$ to the first, where
$s_t=\pm1$ has equal prior odds. The initial mean is zero, all three goals
observe zero on the first coordinate, and the initial, process and observation
covariances are identity. The joint observation mean is
$3(s_1,s_2,s_1+s_3)$. Its covariance has diagonal $(3,4,5)$ and only the
first and last observations have nonzero cross-covariance, equal to 2.
Consequently the exact action posterior is proportional to
$\exp[-\beta s_1s_3]$, with $\beta=9/11$. Every adjacent pair is uniform.
The exact chance of opposite endpoint pushes is $1/(1+e^{-2\beta})=0.83704$.

Even the *best* first-order Markov approximation here is fully uniform.
Conditional on the middle action the endpoints are independent. For each
endpoint with conditional mean $m_i$, its divergence from uniform is at
least $m_i^2/2$ (Pinsker's inequality). The sum of these two bounds plus
$\beta m_1m_3$ is nonnegative since $\beta<1$. A uniform middle action and
uniform endpoints attain equality. The resulting endpoint-opposition probability
is 0.5 and the unavoidable free-energy gap is $\log\cosh(\beta)=0.30292$ nat.
The dense checks in `tools/paired_goal_score_check.py` cover this case, the
adjacent opposite-push case, arbitrary action conditionals and row optima.

---

#### Wider action cliques

At width $w$ the row index is the suffix $h$ of at most $w-1$ preceding
actions. Write $h'=\\mathrm{suffix}_{w-1}(h,k)$. A forward pass assigns
mass $q(h)K_t(k\\mid h)$ to the extension $(h,k)$ and sums extensions with
the same $h'$ to form its marginal. Normalize those incoming masses to
obtain the weights for the conditional mean and total covariance at $h'$.
The entropy contribution is $\\sum_h q(h)H(K_t(\\cdot\\mid h))$. A prefix
shorter than $w$ retains all its actions.

The same quadratic value recursion uses $V_{t+1,h'}$ in place of the
single-label value. All histories share the curvature, so the prefix
covariance cancels in the conditional best response. Compare the resulting
costs across $k$ for each $h$, then advance the prefix moments with the
updated row. In the wider implementation a reference suffix always takes
the first live action. Its common quadratic and linear terms can be removed
from comparisons; the expected deviations and their rounding-error scales
propagate with the actual conditional probabilities.

The implementation visits at most $K^w$ one-action extensions per stage,
for $O(TK^w)$ work at fixed continuous dimensions. It stores the extensions
in C order, so summing out the oldest label is a reduction along the first
axis. `tests/test_hybrid_goal_paired.py` compares full three- and four-action
cliques against independent path integration and checks overlapping
marginals at horizon 30. In the three-step swap, the width-three endpoint
opposition probability is 0.8370395293, equal to the full joint.
