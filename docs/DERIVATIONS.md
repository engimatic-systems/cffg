# Derivations

Formal derivations of message updates and free-energy terms that go beyond
the papers, each paired with a plain-English companion for readers who know
active inference practically (e.g. via pymdp) but don't want to fight the
notation. One section per derivation; update in place; every claim that can
be executable is pinned by a named test.

---

## D1 — Dynamics curiosity: P-substitution on the transition node (cff-fk2u)

### D1.1 The plain-English version

**What pymdp does.** When you enable `pB` learning in pymdp, policies get an
extra additive score — the "B-novelty" bonus (the `spm_wnorm` term): policies
that visit state-action pairs whose transition counts are low get a bump.
It works, but it is *bolted on*: a separate quantity computed outside the
inference machinery and added to the expected free energy by hand.

**Why CFFG can't just bolt it on.** This engine's contract is that every
number comes out of one variational objective (the constrained Bethe free
energy) and its message-passing fixed points. A bonus term with no place in
the objective would corrupt the FE ledger — the quantity we use for
convergence, model comparison, and policy scoring.

**The papers' one trick, in plain terms.** For *future observations*, the
LAIF papers use P-substitution. Ordinary inference treats a variable's
posterior as something to be inferred from evidence — but a future
observation has no evidence yet, and pretending it does means smoothing your
plan against imagined data. P-substitution instead pins the node's belief
about that variable to *whatever the model itself predicts*:
q(x|z) := p(x|z). That single constraint changes the node's free-energy
contribution from "surprise about x" into "**expected** surprise", and
expected surprise provably splits into two pieces: how far predictions sit
from goals (the pragmatic/risk term) *minus* how much the observation would
teach you (the epistemic term). Exploration is not added; it *falls out* of
the substituted objective. With a Dirichlet belief over the observation
model A, a second channel falls out too: observations that would update
uncertain columns of A are worth seeking (parameter novelty).

**What we did.** We applied the identical constraint to the *transition*
node p(z′|z,u) with a per-action Dirichlet belief over B. Running the same
three-step algebra the papers run for the observation node, the node's local
free energy becomes (§D1.2, Prop. 1–2):

    G_tm = − H[q(z,u)] − I(z′ ; (z,u), B)

The mutual-information term is the epistemic value, and it splits by the
chain rule into two channels:

1. **State-transition information** I(z′; (z,u)) — actions with distinctive
   outcomes carry information about the trajectory;
2. **Parameter novelty** I(z′; B | z,u) — and this term is *exactly* (not
   approximately) the expected size of tomorrow's Bayesian update of the
   B-column you'd touch: the expected KL between your B-posterior after
   observing the transition and before it (Prop. 3, by Dirichlet
   conjugacy). Low counts ⇒ big expected update ⇒ attractive. This is the
   quantity pymdp's W-term linearizes — here it appears exactly, in nats,
   inside the ledger.

**Why the machinery came for free.** Solving the substituted node's
stationarity conditions (Prop. 4) produces a fixed-point equation of exactly
the same shape as the papers' Corollary 1 — just over the *joint*
(state, action) belief, with the incoming message from the future standing
where the goal prior stood. So the existing Newton solver runs it verbatim,
and the observation composite's local solve is a special case of the
transition one. There is one crucial interior-edge difference: the transition
composite must send a *cavity* `log q_w - mu_down`, because the downstream
factor remains in the graph. Their product, not either message alone, is the
substituted next-state marginal.

**The honest caveat.** z′ is a latent state — you never observe it directly;
you observe y through the sensor model. The channel prices information as if
z′ were going to be revealed. By data processing (Prop. 6) the *realizable*
gain is at most the scored gain: the term is an **optimistic bound**, tight
when sensors pin the state down, loose when they don't. (pymdp's B-novelty
has the same semantics; it is just rarely stated.)

**What it looks like in behavior** (all pinned in
`tests/test_b_epistemics.py`): the agent's first act probes the unfamiliar
action; the preference decays like 1/counts as experience accumulates; and
the ablation without the composite is not merely indifferent but
ambiguity-*averse* — the digamma point-estimate E[log B] penalizes low-count
columns, so plain BP actively avoids exactly the actions it most needs to
learn. The composite corrects a bias, not just an absence.

### D1.2 The formal derivation

**Setting.** Discrete CFFG node a with factor f(z′, z, u) = p(z′|z, u, B),
z′, z ∈ [K], u ∈ [U]; mean-field parameter belief
q(B) = ∏_{u,z} Dir(B_u[:,z] | α_u[:,z]) held fixed within a sweep (as for
the A-composite). Incoming log-messages: μ_in(z), μ_e(u), μ_down(z′).
Notation: B̄ = E_q(B)[B]; for a column α with α₀ = Σα,

    ĥ(z,u) := − Σ_{z′} E_{q(B)}[ B log B ]_{z′,z,u}
             = − Σ_{z′} (α/α₀)(ψ(α+1) − ψ(α₀+1))     (closed form)

**Definition (substituted joint).** P-substitution on 𝒫 = {z′} with
parameter uncertainty constrains node a's belief to

    q̃(z′, z, u, B) := q(z,u) · q(B) · p(z′|z,u,B),

and replaces the substituted variable's log-belief inside the entropy by its
predicted marginal: log q_a(z′,z,u) → log q_w(z′) + log q(z,u), where
q_w(z′) := Σ_{z,u} q(z,u) B̄_u[z′,z]. (This is precisely the recipe the
learned-A composite implements: mean weights B̄ outside the log, coupled
expectation E[B log B] inside.) The node-local objective becomes

    G_tm[q(z,u)] = E_q̃[ log q_w(z′) + log q(z,u) − log p(z′|z,u,B) ].

**Proposition 1 (closed form).**
G_tm = −H[q_w] + E_{q(z,u)}[ĥ] − H[q(z,u)].
*Proof.* Three terms of the definition. (i) E_q̃[log q_w(z′)]: the
z′-marginal of q̃ is Σ_{z,u} q E_B[p(z′|z,u,B)] = q_w, giving −H[q_w].
(ii) −E_q̃[log p] = −Σ_{z,u} q(z,u) Σ_{z′} E_B[B log B] = +E_q[ĥ].
(iii) E_q̃[log q(z,u)] = −H[q(z,u)]. ∎

**Proposition 2 (epistemic decomposition).**
G_tm = −I_q̃(z′ ; (z,u), B) − H[q(z,u)], and
I(z′; (z,u), B) = I(z′; (z,u)) + E_{q(z,u)}[ I(z′; B | z,u) ].
*Proof.* I(z′; (z,u), B) = H[z′] − H[z′ | (z,u), B] = H[q_w] − E_q[ĥ],
since H[z′|(z,u),B] under q̃ is E_{q(z,u)}E_{q(B)}[H[p(·|z,u,B)]] = E_q[ĥ].
Substitute into Prop. 1; the split is the chain rule for mutual
information. ∎

**Proposition 3 (novelty = expected Bayesian update).** For the Dirichlet
column α at (z,u): I(z′; B | z,u) = H[B̄_u[:,z]] − ĥ(z,u), and

    I(z′; B | z,u) = E_{z′ ~ B̄}[ KL( Dir(α + e_{z′}) ‖ Dir(α) ) ]  ≥ 0.

*Proof.* First equality: I = H[z′|z,u] − H[z′|z,u,B] with H[z′|z,u] =
H[B̄-column] under q̃. Second: mutual information equals expected
posterior-to-prior KL, I(z′;B) = E_{z′}[KL(q(B|z′) ‖ q(B))], and by
Dirichlet–categorical conjugacy q(B|z′) = Dir(α + e_{z′}). Nonnegativity is
Jensen (the "uncertain columns have lower expected entropy" gap). ∎
*Executable:* `test_novelty_identity` verifies the two sides to 1e-8 for
random α. This is the exact quantity pymdp's `spm_wnorm` B-novelty
approximates.

**Proposition 4 (stationarity ⇒ fixed point and messages).** Adding the
Lagrangian couplings of the incoming messages (μ_down enters through the
node's z′-marginal, which the substitution fixes to q_w), stationarity of

    L = G_tm − E_q[μ_in + μ_e] − Σ_{z′} q_w(z′) μ_down(z′) + λ(Σq − 1)

with respect to q(z,u) gives log q(z,u) = ρ(z,u) + μ_in(z) + μ_e(u) + const:

    q̄ = softmax( ρ(q̄) + μ_in ⊕ μ_e ),
    ρ(z,u) = Σ_{z′} B̄_u[z′,z] ( μ_down(z′) − log q_w(z′) ) − ĥ(z,u).

*Proof.* Differentiate: ∂(−H[q_w])/∂q(z,u) = Σ_{z′} B̄(log q_w + 1) (chain
rule through q_w, which is linear in q); ∂E_q[ĥ]/∂q = ĥ; ∂(−H[q])/∂q =
log q + 1; the message couplings contribute −μ_in − μ_e − Σ B̄ μ_down.
Collect and exponentiate. ∎
Outgoing messages drop each edge's own incoming term from log q̄ (it is
additive and constant along the marginalized axes, so it cancels exactly):
to the selector, logsumexp_z(ρ̄ + μ_in); to the in-edge,
logsumexp_u(ρ̄ + μ_e). The substituted out-edge is interior, so its
outgoing message must divide out the facing message:

    μ_to_out(z′) = log q_w(z′) − μ_down(z′) + const,
    softmax(μ_to_out + μ_down) = q_w.

On exact-zero support the subtraction is masked: q_w=0 remains a zero cavity;
q_w>0 against μ_down=−∞ is infeasible. The node-local FE contribution is
Proposition 1 evaluated directly,

    G_tm(q̄) = Σ q_w log q_w + Σ q̄ ĥ + Σ q̄ log q̄.

It is not −q̄ᵀρ̄−H[q̄]: because ρ contains μ_down, that stationary
Lagrangian value equals G_tm−E_qw[μ_down]. Scoring it as node energy would
count the downstream coupling once here and again in the downstream node plus
edge correction.
*Executable:* `test_fixed_point_satisfies_its_equation`,
`test_out_edge_cavity_reconstructs_substituted_marginal`,
`test_energy_is_direct_node_local_gfe`, and
`test_two_composite_chain_matches_constrained_objective` (the latter solves
the coupled objective independently and checks beliefs, messages, and ledger).

**Proposition 5 (consistency).** (a) Existence of a fixed point: T(q) =
softmax(ρ(q) + log d) is continuous on the (K·U)-simplex, so Brouwer
applies (uniqueness is not claimed, matching Part II). (b) The observation
composite of Part II (Corollary 1) is the special case s = z (drop u),
μ_down = log c (an absorbed goal leaf), B̄ → Ā: identical local equation
and solver, but not identical exterior/interior cavity bookkeeping.
(c) As α₀ → ∞, ψ(α+1) − ψ(α₀+1) → log(α/α₀), so ĥ → H[B̄-column] and the
novelty channel vanishes: fully-learned dynamics generate no curiosity.
*Executable:* `test_novelty_channel_prefers_unexplored_action` (decay),
`test_agent_curiosity_decays_with_experience` (in the loop).

**Proposition 6 (optimistic-bound semantics).** Given (z,u), the actual
evidence about B arrives through observations y with B → z′ → y a Markov
chain, so by data processing I(y; B | z,u) ≤ I(z′; B | z,u): the channel
scores an upper bound on the single-step realizable information gain, with
equality iff y determines z′. Recorded in LIMITATIONS S1c; the term is a
GFE contribution (no −log Z identity is claimed for models containing it).

**Cost.** The Newton solve is over K·U logits: O((K·U)³) per member per
sweep. Fine at planning scale; a structure-exploitation ticket if colonies
ever need it at hundreds of states × many actions.

### D1a. Learning a transition that can change

A door that always opened yesterday may be locked today. One surprising
failure can mean an unlucky outcome under the familiar rule, or a change
to the rule itself. The probability of the failure under each explanation
determines how much evidence to keep. A transition learnable opts into
this model with `change_hazard`. D1 remains the planner's objective.

**Event and clock.** Let θ be one column of a named transition table. On
each physically committed observation boundary for that block, draw an
independent Bernoulli change indicator for each column. With probability
\(h\) replace θ by a fresh draw from its original Dirichlet prior;
otherwise keep θ. All columns of the declared block share this clock.
A column with no observation advances in *prediction* at that boundary.
Other blocks keep their previous clock. A planning query can read a
prediction any number of times without advancing it. Tied factors at a
single boundary share one change draw per column and pool their counts.
Separate physical transitions require separate boundaries.

This model assumes each reset draws a new law independent of the past.
A persistent latent regime could instead recover an earlier rule when
conditions recur. A fixed discount erodes previous counts even when
observations confirm the old rule. The event model gives confirmation
and contradiction different effects through the likelihood of the data.

**One update.** Write \(a\) for the carried concentration vector,
\(a_0\) for its immutable reset prior and \(C\) for this event's outcome
counts. Both concentrations must be positive and finite on the same
declared support. Work on that simplex face, keeping all excluded entries
exactly zero. A positive count outside the face is impossible. An empty
face, an invalid hazard or a nonfinite count cannot define this update.

Set \(a_b\) to \(a\) or \(a_0\) with prior branch weights \(1-h,h\).
For ordered categorical observations with counts \(C\), integrating the
likelihood \(\prod_j\theta_j^{C_j}\) under each prior gives

    Z_b = Beta(a_b + C) / Beta(a_b)
    w_b = prior_weight_b Z_b / Σ_c prior_weight_c Z_c
    posterior = Σ_b w_b Dir(a_b + C).

Here Beta is the multivariate beta function. The common multinomial
coefficient for unordered observations cancels from the weights.
An unobserved outcome contributes likelihood one. With fractional
expected counts this derives a *power likelihood* update. Its normalizer
does not give the marginal probability of observations with hidden paths.

**Bounded carry.** An exact filter can retain a component for each
possible last reset. Its storage grows with the number of events. To keep
one vector per column, project the mixture to the Dirichlet that matches
its mean and total variance (the sum of the per-outcome variances). For
component concentrations \(d_b=a_b+C\), define

    A_b = Σ_j d_bj,    m_b = d_b/A_b,    m = Σ_b w_b m_b
    T_b = Σ_j m_bj (1 − m_bj)
    V = Σ_b w_b [ T_b/(A_b+1) + ||m_b − m||² ]
    κ = [Σ_b w_b A_b T_b/(A_b+1)] / V,    a_new = κ m.

The within- and between-component variances add to \(V\). For a Dirichlet
with mean \(m\), the variance trace is \(\sum_j m_j(1-m_j)/(\kappa+1)\).
Equating the two traces and expanding the variance of the component means
gives the displayed positive ratio. A singleton face is a deterministic
outcome with zero novelty for every concentration. Use the prior's
concentration as its canonical interior-hazard representative. At \(h=0\)
return \(a+C\) directly, recovering the existing stationary update. At
\(h=1\) return \(a_0+C\) directly. With \(C=0\) this same formula predicts
the *next* event from committed carry. Posterior updates start from
committed carry so the hazard applies exactly once. A rollout reusing
one such forecast across future slices freezes learning over its horizon.
The work and storage per projection are linear in the allowed outcomes.

**What the planner learns.** D1 evaluates next-outcome novelty for the
projected column. The reference under the full mixture is
\(H(m)-\sum_b w_b E_{Dir(d_b)}H(\theta)\). Trace matching preserves the
one-step mean of that mixture and can lose information about higher
moments, multimodality and the last reset. The projected novelty has no
general upper or lower guarantee relative to the reference. Information
about today's law also need not persist through tomorrow's reset.

For example, start with reset prior (1,1), carry (8,2) and hazard 1/4.
Observing the second outcome raises reset probability from 1/4 to 5/11.
Exact and projected posteriors both predict 0.54821 for the first outcome
under the current law. Their current-law novelty is 0.16490 and 0.16721
nats respectively. After outcomes 2,1,2,2 the means for the first outcome
are 0.35271 and 0.34612, and novelty is 0.12688 and 0.10978 nats.
Repeated projection can change both the mean and the sign of the novelty
error. These numbers describe parameter inference on a fixed sequence.
The behavioral corridor comparison has its own protocol.

**Executable checks.** `tests/test_transition_change_derivation.py`
enumerates complete reset histories with rational categorical probabilities,
checks mixture entropy and fractional observations by beta-density
quadrature, and exercises both hazard endpoints, exact zeros, a singleton
face, a missing observation and a 64-outcome column.

---

## D2 — The exponential-family message contract (cff-8s6a)

### D2.1 The plain-English version

Every message family this engine already runs is secretly the same trick.
Discrete messages are vectors of log-probabilities: multiplying two of them
means *adding* the vectors. Gaussian messages are (η, Λ) information pairs:
multiplying means *adding* the pairs. Both are instances of one fact: for
any exponential-family distribution p(x|η) = h(x)·exp(ηᵀT(x) − A(η)),
products of densities add their natural parameters η. And everything else
message passing needs is algebra on A(η): the moments any VMP rule or FE
term wants are the gradient ∇A(η) = E[T(x)]; entropy and KL are one-line
combinations of A and ∇A. So "adding a new distribution" should never mean
new engine machinery — it means a *table entry*: the family's T, A, ∇A, and
domain. `cffg/ef.py` is that table (Gamma and Beta first — rates/precisions
and probabilities), NumPy-pure, with every closed form pinned against
numerical quadrature, and the conjugate-update identity (natural addition ==
exact Bayes: Gamma+Poisson counts, Beta+Bernoulli flips) tested exactly.
Conditioned observations work like the Gaussian convention from cff-4e5z:
an observed count/flip contributes a closed-form energy term and a constant
likelihood message — never a δ-clamp.

### D2.2 Contract and integration plan (formal part is the table itself)

**Contract.** A family is (T, h, A) with: message = η; product = η₁+η₂;
vacuous = 0; moments = ∇A(η); H = A(η) − ηᵀ∇A(η) − E[log h];
KL(η₁‖η₂) = (η₁−η₂)ᵀ∇A(η₁) − A(η₁) + A(η₂); propriety = η in the domain of
A. Gamma: T=(log x, x), η=(α−1, −β), A=lnΓ(α)−α ln β. Beta:
T=(log x, log(1−x)), η=(a−1, b−1), A=lnB(a,b). Executable anchors:
`tests/test_ef.py` (gradient identity, quadrature moments/entropy/KL,
conjugate addition, observation energies).

**Integration (landed 2026-07-09, the engine-facing half of cff-8s6a):**
1. `VariableSpec` carries a tagged domain (discrete k | gaussian d | ef
   family name); serialization is additive (`{"ef": "gamma"}`), mirroring
   cff-4e5z. Message families (gamma, beta) live in `ef.FAMILIES`;
   observation families (poisson, bernoulli) in `ef.OBS_FAMILIES` — the
   latter tag edges that exist only to hang a conditioned DATA port on
   (their unobserved predictives leave the exponential family, so no
   message ever flows there).
2. The third arena is `ef_eta [n_efslots, 2]` with per-group family tags
   (`EfGroupPlan`); vacuous = zeros; same slot discipline as the Gaussian
   arena, independent numbering. The entire update vocabulary: priors and
   observed likelihoods send constants, equality sums the other legs —
   conjugate BP converges in one sweep per graph diameter.
3. Factor vocabulary v1: `gamma`/`beta` prior leaves (scalar shape/rate,
   a/b blobs; propriety is a compile error, not a runtime surprise);
   `poisson_obs`/`bernoulli_obs` conditioned likelihoods (the out edge must
   be a DATA port; missing data drops the node exactly as in the Gaussian
   convention). The ledger is exact and loud: closed-form node energies and
   interior-edge entropies (`cffg/efrules.py`), improper beliefs → +inf
   (never NaN), and `tests/test_ef_engine.py` pins BFE = −log evidence
   (negative-binomial / Beta-Bernoulli marginals) to 1e-12. The mixed
   `gaussian_prec` node (Gaussian with a Gamma precision edge) belongs to
   cff-7c5o as the abstraction's first mixed client.
4. Cat/Dir/Gaussian re-expression landed under cff-l6i5: their dedicated
   arenas remain intact, while `ef.py` / `efrules.py` family entries own
   natural addition, log-partition gradients, and entropy algebra. HMM,
   Kalman, and T-maze messages and BFE values remain bit-identical to the
   pre-refactor implementation.

---

## D3 — Gaussian mixtures: hybrid collapse rules and the bounded ledger (cff-pksr)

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
public planner. [Planning tests](../tests/test_hybrid_goal_planning.py)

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

## D4 — Gaussian conjugate learning: sufficient stats, NIW/MNIW/Gamma, gaussian_prec (cff-7c5o)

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
noise scale, including a reversed input center. [Executable checks](../tests/test_square_root_mniw.py)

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

## D5 — Hybrid GFE epistemics: where continuous curiosity lives (cff-dfpi)

### D5.1 The plain-English version

**The open problem, stated honestly.** Koudahl, Kouw & de Vries (Entropy
23:1565, 2021) proved that in a linear-Gaussian state-space model with
*additive* controls, the epistemic terms of the expected free energy are the
same for every policy — a Kalman agent scored by EFE/GFE has nothing to be
curious *about*, because no action changes what it would learn. This is not
an implementation gap; it is a property of the model class. The same paper,
and Collis et al. (arXiv:2409.01066, 2024), point at the door left open:
controls that enter *multiplicatively* — switching dynamics or emissions —
do carry policy-dependent information.

**The position this derivation takes (the cff-dfpi decision).** CFFG does
not promise a "curious Kalman agent", because none can exist (Prop. 5 below
re-proves the negative result inside our own objective, so it is pinned by a
test rather than folklore). Instead, **continuous epistemics live on the
discrete regime/selector variables of hybrid models** — exactly the
variables the switching-KF factors (D3) already carry. The recipe is the
same single trick as everywhere else in this engine: put the P-substitution
bead on a *hybrid mixture* observation composite. The substituted objective
then splits into

1. a **regime channel** I(x; s) — "which mode is the world in?" — the term
   Koudahl's negative result says is missing from pure Gaussian models, and
   the one that makes probing/sensing actions valuable;
2. a **state channel** I(x; z | s) — a per-regime log-det ratio, closed form,
   which prices sensor precision (and is constant across policies exactly
   when the negative result says it must be);
3. the **goal term** — the cross-entropy of the predictive mixture against a
   Gaussian goal, which stays *exactly* closed form (a mixture against a
   quadratic log-density integrates term by term).

**The one approximation, declared.** The regime channel needs the entropy of
a Gaussian mixture — the known non-closed-form (LIMITATIONS S1d's sibling).
We score it with the moment-matched collapse the D3 rules already compute.
The collapsed Gaussian is the max-entropy density for its moments, so the
surrogate *over*-states information gain and the reported GFE *lower-bounds*
the exact substituted objective — the same optimistic-bound stance as S1c
and S1d, with the direction pinned by quadrature tests. Two exact
consistency anchors: coincident components ⇒ the surrogate is exact and the
channel is exactly zero (so the negative control is *inside* the formula,
not a special case); and the exact channel can never exceed H[q(s)] ≤ log K
— a cap the diagnostics report alongside the surrogate, because for
well-separated regimes the surrogate exceeds it (measured: 1.86 nats scored
vs log 2 = 0.69 realizable in the probe experiment).

**What the experiment shows** (all in `tests/test_hybrid_epistemics.py`,
formulas in `cffg/experiments/hybrid_epistemics.py`): a plant with an
unknown binary regime and a Gaussian latent state, where a PROBE action is
strictly *worse* than IDLE on risk alone. The GFE scorer probes in 100% of
episodes and commits correctly in 100%; probing collapses the regime channel
to ~0 (satiation) so a second probe is never valued. The KL-control ablation
(same formulas, MI terms dropped) never probes and scores 44.5% — a coin
flip. Purposeful exploration, attributable to the derived term and nothing
else. A second experiment re-runs the *same* general formulas on an
additive-control LGSSM and finds every epistemic/entropy term identical
across random policies to 1e-10 — Koudahl 2021, reproduced through our own
code path.

**What this is not.** The exterior fixed-Gaussian-goal composite is executable
in `cffg.hybrid_gfe`; this remains neither a claim about arbitrary nonlinear
MI nor exact mixture entropies (impossible in closed form — any future
nonlinear channel enters through declared quadrature/MC bounds per H8), and
not contingent planning (the commit slice is mean-field, H5 as always).

### D5.2 The formal derivation

**Setting.** Hybrid composite: emission node f(x|z,s) = N(x; A_s z + b_s, V_s)
with discrete selector s ∈ [K] (regime or control), Gaussian state
z ∈ ℝ^{d_z}, substituted future observation x ∈ ℝ^{d_x}, facing an absorbed
Gaussian goal p̃(x) = N(g, Γ). Beliefs: the labelled-mixture family the D3
rules hold, q(z,s) = q(s) q(z|s) with q(s) = ρ, q(z|s) = N(m_s, S_s).
Per-regime predictive: x̄_s = A_s m_s + b_s, P_s = A_s S_s A_sᵀ + V_s;
substituted marginal q_w(x) = Σ_s ρ_s N(x; x̄_s, P_s) — a mixture.
Notation: 𝒩H(P) := ½ log det(2πe P); h_s := 𝒩H(V_s).

**Definition (substituted objective).** P-substitution on {x} constrains the
node belief to q̃(x,z,s) = q(z,s) f(x|z,s) and replaces log q(x) by
log q_w(x) inside the expectation (papers Part II Eq. 6–8, as in D1):

    G[q] = E_q̃[ log q_w(x) + log q(z,s) − log f(x|z,s) − log p̃(x) ].

**Proposition 1 (closed form up to one term).**

    G = −H[q_w] + Σ_s ρ_s h_s − H(ρ) − Σ_s ρ_s 𝒩H(S_s) + C(q_w, p̃),
    C(q_w, p̃) = ½ log det(2πΓ)
              + ½ Σ_s ρ_s [ (x̄_s−g)ᵀΓ⁻¹(x̄_s−g) + tr(Γ⁻¹ P_s) ].

*Proof.* (i) the x-marginal of q̃ is q_w, giving −H[q_w]; (ii)
−E[log f] = Σ_s ρ_s E_{q(z|s)} H[N(A_s z+b_s, V_s)] = Σ ρ_s h_s (the Gaussian
entropy is mean-independent); (iii) E[log q(z,s)] = −H(ρ) − Σρ_s 𝒩H(S_s);
(iv) −E_{q_w}[log p̃] is the expectation of a quadratic under each mixture
component — exact. Every term except H[q_w] is closed form. ∎

**Proposition 2 (two epistemic channels).**
G = −I(x; z,s) − H[q(z,s)] + C(q_w, p̃), with the chain rule split

    I(x; z,s) = I(x; s) + Σ_s ρ_s I(x; z|s),
    I(x; z|s) = ½( log det P_s − log det V_s )          (exact),
    I(x; s)   = H[q_w] − Σ_s ρ_s 𝒩H(P_s)               (mixture entropy).

*Proof.* I(x; z,s) = H[q_w] − E_{q(z,s)}H[f] = H[q_w] − Σρ_s h_s; substitute
into Prop. 1. The split is the MI chain rule; the conditional term is the
log-det ratio of a joint Gaussian. ∎
Unlike D1's transition channel, x here is the variable that will actually be
observed — there is **no data-processing gap** (no S1c-style optimism in the
channel itself); the only approximation is Prop. 3's surrogate.

**Proposition 3 (mixture-entropy surrogate and sandwich).** Let
(x̄̄, P̄) = Σρ_s(x̄_s, ·) be the moment-matched collapse (D3), and
Ĥ := 𝒩H(P̄). Then

    max( Σ_s ρ_s 𝒩H(P_s),  −Σ_s ρ_s log Σ_t ρ_t N(x̄_s; x̄_t, P_s+P_t) )
      ≤ H[q_w] ≤ min( Ĥ,  H(ρ) + Σ_s ρ_s 𝒩H(P_s) ),

so the surrogate regime channel Î(x;s) := Ĥ − Σρ_s 𝒩H(P_s) satisfies
0 ≤ I(x;s) ≤ Î(x;s), and the exact channel obeys I(x;s) ≤ H(ρ) ≤ log K.
Scoring G with Ĥ gives Ĝ ≤ G: the reported GFE is a lower bound
(optimistic), the S1c/S1d stance. Tight iff the components coincide, where
Î = I = 0 exactly.
*Proof.* Upper-left: Gaussian is max-entropy at fixed moments. Upper-right:
H[x] ≤ H[x,s] = H(ρ) + Σρ_s H[x|s]. Lower-left: conditioning reduces
entropy. Lower-right: Jensen inside each component (Hershey–Olsen), with
E_{N_s}[q_w] = Σ_t ρ_t N(x̄_s; x̄_t, P_s+P_t). Î ≥ 0 because
P̄ ⪰ Σρ_s P_s and log det is Loewner-monotone and concave. I(x;s) ≤ H(ρ)
because MI with a discrete variable is capped by its entropy. ∎
*Executable:* `test_entropy_sandwich_against_quadrature`,
`test_sandwich_strict_when_separated_tight_when_coincident`,
`test_gfe_hat_lower_bounds_exact_objective`.

**Proposition 4 (stationarity over the regime simplex ⇒ same solver shape).**
Hold the per-regime Gaussians (m_s, S_s) at their D3 message-passing values
(decision: continuous edges keep BP/collapse messages — see remark below)
and add the selector's incoming log-message μ_e. Stationarity of
Ĝ[ρ] − Σ_s ρ_s μ_e(s) on the simplex is the fixed point

    ρ̄ = σ( r(ρ̄) + μ_e ),
    r_s(ρ) = ∂Ĥ/∂ρ_s − h_s + 𝒩H(S_s) − c_s,
    ∂Ĥ/∂ρ_s = ½ tr( P̄⁻¹ [ P_s + x̄_s x̄_sᵀ − x̄_s x̄̄ᵀ − x̄̄ x̄_sᵀ ] ),
    c_s = ½[ (x̄_s−g)ᵀΓ⁻¹(x̄_s−g) + tr(Γ⁻¹P_s) ].

Same shape as D1 Prop. 4 / Part II Corollary 1: a K-logit solve the existing
Newton machinery runs unchanged; T(ρ) = σ(r(ρ)+μ_e) is continuous on the
simplex so Brouwer gives existence (uniqueness not claimed, matching Part
II). Outgoing selector message: μ_out(s) = r_s(ρ̄) (own incoming dropped,
the D1 convention). Node ledger term: Ĝ(ρ̄) evaluated directly — not the
stationary Lagrangian value (the cff-hp3y lesson: message couplings are not
node energy). The substituted x-edge is exterior with the goal absorbed in
v1; an interior variant must send the collapsed cavity
collapse(q_w) ⊘ μ_down in information form (D1's cavity rule + D3's
collapse), which remains a separately derived follow-up.
*Proof.* ∂/∂ρ_s of Prop. 1 with Ĥ: the goal and entropy terms are linear or
−Σρ log ρ in ρ; the Ĥ gradient is the chain rule through (x̄̄, P̄), which
are linear/quadratic in ρ. Exponentiate the multiplier equation. ∎
*Executable:* `test_collapse_entropy_gradient_matches_finite_differences`,
`test_fixed_point_satisfies_its_equation`,
`test_fixed_point_is_constrained_minimum` (dense simplex search oracle).

**Proposition 5 (the negative result, GFE form — Koudahl 2021 restated).**
Additive-control LGSSM slice: z′ = F z + B u + w, w ~ N(0,Q), emission
x = C z′ + e, e ~ N(0,R), deterministic policy u_{1:T}, prior N(m₀, S₀).
This is the K = 1 case of Prop. 1–2, where the covariance recursion
S_t = F S_{t−1} Fᵀ + Q contains no u, hence at every slice

    I(x_t; z_t) = ½( log det(C S_t Cᵀ + R) − log det R ),   and all of
    I(x;s) = 0,  H-terms,  tr(Γ⁻¹P_t)

are identical for every policy; only the goal quadratic
(C m_t(u) − g)ᵀΓ⁻¹(C m_t(u) − g) varies. argmin over policies of the GFE
therefore equals the KL-control optimum: **no purposeful exploration exists
in this class**, at any horizon. (Remark: with *stochastic* q(u) entering
the mean, Var(u) inflates S_t — the agent is rewarded for keeping its own
controls entropic, which is noise-seeking, not information-seeking; the
per-policy statement is the meaningful one.) Any of C, R, F, Q made
s-dependent through a discrete selector (multiplicative/switching control,
action-dependent sensing) re-opens the regime channel of Prop. 2 —
policy-dependent again. Nonlinear observation maps and state-dependent
(heteroscedastic) noise are the non-closed-form generalizations; the regime
mixture is their tractable discretization.
*Executable:* `test_additive_lgssm_epistemics_constant_across_policies`
(runs the *general* hybrid formulas per policy — the constancy is measured,
not assumed), `test_switching_emission_restores_policy_dependent_epistemics`.

**Proposition 6 (parameter novelty, the continuous mirror of D1 Prop. 3).**
If a regime's emission mean is uncertain, p(x|s,μ_s) = N(x; μ_s, V_s) with
conjugate q(μ_s) = N(n_s, U_s) (D4), the substituted objective acquires

    I(x; μ_s | s) = ½( log det(V_s + U_s) − log det V_s )
                  = E_x[ KL( q(μ_s | x) ‖ q(μ_s) ) ]  ≥ 0,

exact and closed form: the expected size of tomorrow's Bayesian update of
that regime's mean. As evidence accumulates U_s → 0 and the channel
vanishes — the same satiation law as the Dirichlet channel (D1 Prop. 5c).
With full NIW uncertainty the predictive is Student-t: its entropy and
E_IW[log det V] are still closed form (digamma family), so the channel stays
exact — recorded here for a parameter-novelty follow-up, not exercised by the
current fixed-parameter composite.
*Proof.* Gaussian–Gaussian MI is the log-det ratio; MI = expected
posterior-to-prior KL always. ∎

**Cost.** The regime solve is K logits — O(K³) Newton per composite per
sweep, plus one d_x×d_x collapse (already computed by the D3 rules). Cheaper
than the discrete GFE-TM composite (K·U logits); nothing new to exploit.

### D5.3 The decision and the experiment

**Decision (acceptance criterion of cff-dfpi):** CFFG adopts the
**discrete-regime epistemic mechanism**: P-substitution composites attach to
hybrid mixture nodes and score Î(x;s) + Σρ_s I(x;z|s) with the collapse
surrogate (declared optimistic bound, H(ρ) cap reported as a diagnostic);
continuous edges keep their exact/collapsed BP messages and no
Gaussian-only GFE message family is added — Prop. 5 says there is nothing
for one to express. Purposeful continuous exploration is modelled by making
the relevant uncertainty discrete (regimes, sensor choices, operating
modes), which is also what the post-2023 literature converged on (Collis et
al. 2024's rSLDS abstractions).

**Probe-then-commit experiment** (`cffg/experiments/hybrid_epistemics.py`):
binary regime (prior ½/½), scalar latent state z ~ N(0, 0.25), step-1 choice
between PROBE (emission x = 0.3z ± 1, σ = 0.05 — separates regimes; slightly
*higher* risk than idling) and IDLE (regime-blind emission), step-2 forced
commit scored N(+1, 0.2²) if correct / N(−1, 0.2²) if wrong. Measured
(200 episodes, seed 0): GFE scorer — probe rate 1.0, success 1.0, post-probe
Î < 1e-5 (satiation); KL-control ablation (identical formulas, MI dropped) —
probe rate 0.0, success 0.445. Scored margins: probe wins by ≈3.0 nats with
the epistemic terms, loses by ≈0.0025 nats without. The surrogate's optimism
is visible and bounded exactly as Prop. 3 predicts: Î = 1.857 nats scored,
exact channel log 2 ≈ 0.693, sandwich [0.540, 0.693].
*Executable:* `test_probe_experiment_gfe_explores_and_wins`,
`test_probe_experiment_ablation_never_explores`, plus the float32 /
degenerate-belief / improper-covariance contract tests.

## D6a — VMP Dirichlet parameter edges and their VFE ledger (cff-l29q)

### D6a.1 The plain-English version

A categorical table can be an uncertain variable in the graph instead of a
fixed blob. The useful conjugacy is specifically **mean-field VMP
conjugacy**. A likelihood node sees the current beliefs over its ordinary
categorical edges and sends their outer product to the table as fractional
counts. A proper Dirichlet prior plus all such counts gives another proper
Dirichlet; in the other direction, the likelihood uses the posterior expected
log table, not the log posterior mean.

This is the same algebra used by the out-of-graph `Learnables` fold, but that
does not make the two procedures interchangeable without conditions. They
agree when they start from the same proper prior, integrate the same
mean-field node beliefs exactly once, use the same parameter tying and axis
layout, and compare at the same inference fixed point. The in-graph form can
feed the updated expected log table back into inference during a trial;
`Learnables` normally folds a converged trial afterwards.

Ordinary sum-product BP does **not** supply this message. Marginalizing a
latent categorical assignment gives a weighted sum of table entries, while a
Dirichlet-shaped message is a product of powers of those entries. They agree
only when all roles selecting a table cell are hard (or, equivalently, every
assignment with nonzero incoming mass selects the same cell). The Part II
`mu3(A)` planning message is also not Dirichlet-shaped and is deliberately
absent from this contract.

The free-energy ledger must retain the parameter belief. A likelihood node
contributes its expected negative log likelihood, the prior contributes its
cross-entropy, and the parameter belief contributes its negative entropy.
In the node-local CFFG spelling both adjacent nodes initially contain the
parameter negative entropy; the parameter-edge correction removes one copy.
Dropping that correction, or dropping the parameter entropy altogether,
changes the VFE and therefore changes both convergence and policy scores.

### D6a.2 Formal VMP updates

**Layout and notation.** Every conditional table normalizes over its output
axis. Let `c` index one output cell and `j` the remaining column indices:

    categorical:        θ[c]
    matrix_cat:         A[c, i]
    transition_mixture: B[u, c, i]     (serialized/blob parameter layout).

Each column has an independent Dirichlet prior
`p(θ_.j | α⁰_.j) = Dir(α⁰_.j)`, with every concentration finite and strictly
positive. Define

    L[c,j] := E_q[log θ[c,j]]
            = ψ(α[c,j]) − ψ(Σ_d α[d,j]).

There is no numeric floor in this definition. Positive concentrations may
produce very negative finite expected logs, especially in float32; exact
zero support belongs to categorical beliefs and contributes an exact zero
count.

**Factor-to-parameter message.** For
`f(s,θ) = θ[cell(s)]`, the mean-field constraint
`q_f(s,θ) = q(θ) ∏_r q_r(s_r)` gives

    log μ_{f→θ}(θ)
      = E_{∏q_r}[log f(s,θ)] + const
      = Σ_{c,j} n[c,j] log θ[c,j] + const,

so, under the Dirichlet natural convention
`log Dir(θ|α) = const + Σ(α−1)log θ`, the message natural parameter is the
fractional count `η_f = n` (not `n−1`). The three sufficient statistics are

    categorical:        n[c]     = q_out(c)
    matrix_cat:         n[c,i]   = q_out(c) q_in(i)
    transition_mixture: n[u,c,i] = q_sel(u) q_out(c) q_in(i).

For clamped variables the corresponding `q` is a one-hot vector, so
impossible cells receive exactly zero. Shapes above are parameter layout;
the engine's transition node-belief layout `[c,i,u]` is transposed to
`[u,c,i]`.

With likelihood nodes `a = 1…N`, the parameter marginal is

    q(θ) = Dir(α),                 α = α⁰ + Σ_a n_a.             (D6a.1)

The parameter-to-likelihood cavity message excludes that likelihood:

    η_{θ→a} = (α⁰ − 1) + Σ_{b≠a} n_b.

The VMP update *from* likelihood `a` to any structural role uses the complete
current marginal `q(θ)` and replaces the fixed `log θ` table in the ordinary
geometric rule by `L = E_q log θ`. For example,

    log μ_{f→out}(c) = Σ_i q_in(i) L[c,i] + const,

with the analogous two- or three-way contractions for the other roles.
This use of the complete marginal is the coordinate-ascent VMP update; the
cavity expression above defines edge-message bookkeeping, not a directive to
discard `a` while taking `E_q log θ`.

**Why BP is not closed.** Exact sum-product instead sends

    μ^BP_{f→θ}(θ) = Σ_s w(s) θ[cell(s)],

where `w` is the product of incoming structural messages. A Dirichlet-shaped
message would be `C ∏_{c,j} θ[c,j]^{η[c,j]}`. The former has nonzero mixed
curvature in `log μ = log Σ_s w(s)θ[cell(s)]`; the latter is affine in
`log θ`. They cannot agree on an open subset when two distinct cells have
positive weight. If all nonzero weight selects one cell `k`, the sum reduces
to `Cθ_k`, the hard-count special case `η_k=1`. Thus a latent-state BP
parameter edge is rejected rather than silently approximated.
*Executable:* `test_exact_bp_parameter_message_is_not_dirichlet_closed`.

### D6a.3 Parameter VFE and the complete ledger

For one column define the multivariate beta function

    log B(α) = Σ_c log Γ(α_c) − log Γ(Σ_c α_c)

and `ℓ_c = ψ(α_c) − ψ(α_+)`. The three parameter-related terms are

    Q term (negative entropy):
      E_q log q = −log B(α) + Σ_c (α_c−1)ℓ_c

    prior energy:
      −E_q log p(θ|α⁰) = log B(α⁰) − Σ_c (α⁰_c−1)ℓ_c

    likelihood energy:
      −E_q log f = −Σ_c n_c ℓ_c.

They sum over columns for matrix and transition tables. At the coordinate
optimum `α = α⁰+n`, all expected-log terms cancel:

    F_θ,prior,lik = log B(α⁰) − log B(α⁰+n).                    (D6a.2)

The **complete** mean-field VFE also includes the ordinary state-belief terms
and all other factors. For this likelihood block, with no other terms shown,

    F_block = Σ_r Σ_{s_r} q_r(s_r) log q_r(s_r)
              + E_q log q(θ) − E_q log p(θ|α⁰)
              − E_{q(θ)∏q_r} log f(s,θ).                       (D6a.3)

Zeros in `q_r` use the continuous convention `0 log 0 = 0`.

In node-local CFFG form, the prior and likelihood node beliefs each contain
the parameter marginal:

    F_prior-node = E_q log q(θ) − E_q log p(θ|α⁰)
    F_lik-node   = E_q log q(θ) + Σ_r E log q_r − E log f.

The parameter-edge correction is `−E_q log q(θ)` (equivalently `−` the
negative entropy), leaving exactly (D6a.3). Equality trees used to share one
parameter repeat this accounting mechanically: every internal edge removes
the one extra marginal-entropy copy introduced by its incident node terms.
*Executable:* `test_categorical_fractional_counts_and_total_vfe`,
`test_matrix_cat_fractional_counts_and_total_vfe`,
`test_transition_mixture_fractional_counts_and_total_vfe`.

**Conjugate-equivalence theorem.** An in-graph posterior (D6a.1) equals an
out-of-graph `Dirichlet.fold` posterior iff:

1. both start from the identical proper `α⁰`;
2. every source likelihood carries the declared mean-field constraint;
3. both consume the same converged structural marginals, whose product is
   the VMP node belief, once per factor instance;
4. blob/edge tying, source restrictions, and the output-axis layout route
   every statistic to the same posterior column; and
5. no update is interleaved on one side before the compared structural fixed
   point, and no extra functional message such as `mu3` is present.

Under these assumptions both sides are definitionally
`α⁰ + Σ_a E_q[t_a]`; equality follows entrywise. Without (2), the exact BP
node belief can carry correlations and its parameter message has the
non-closure above. Without (3–4), a statistic is duplicated, omitted, or
transposed. Without (5), the two algorithms are being compared at different
coordinate-ascent iterates, not at the same posterior.

**Hostile-input contract.** Missing, non-finite, zero, or negative prior
concentrations are not vacuous messages; they make the Dirichlet base
improper and compilation must fail loudly. Sparse *positive* concentrations
remain valid without a literal floor. Exact-zero state mass remains an exact
zero statistic. Expected logs must stay finite at float32, and contractions
must operate at category/action sizes 10–100 times the tiny anchors without
dimension-dependent guards. These cases are pinned by
`test_dirichlet_vmp_hostile_inputs_and_scale`.

## D6b — The functional `mu3(A)` message and importance sampling (cff-almk)

### D6b.1 The plain-English version

The planning message back to an uncertain observation matrix is a function,
not a familiar probability distribution. Given a possible matrix `A`, a state
belief `z`, and an observation goal `c`, it scores how well that matrix makes
the substituted future-observation objective. The score contains predictive
entropy and `A log A` terms, so it cannot be reduced to fractional Dirichlet
counts. The proper Dirichlet posterior supplied by perception is instead the
**base distribution**; the planning function tilts that base.

CFFG evaluates the tilted belief with importance sampling. It draws matrices
from the proper base posterior, evaluates every future slice's functional
log-message on the same draw, adds those log-messages, and normalizes the
weights in log space. Sharing a draw is what combines future slices as one
posterior rather than pretending each slice contributed a conjugate count.
The result supplies weighted expectations of `A`, column entropy, the
backward-message function, and the parameter part of the free-energy ledger.

Randomness is explicit and replayable. One inference attempt draws its
particles from a caller-provided JAX key and reuses them until the conditional
message fixed point is reached. A fresh sampling epoch splits the returned key
and draws a new set. Reusing particles gives a falsifiable convergence test;
averaging independent post-burn-in policy scores reduces Monte Carlo noise but
does not turn an unconverged or collapsed inference attempt into a converged
one.

The serialized graph stores a registered evaluator identity and the graph
sources of `A`, `z`, and `c`; particles and weights are derived runtime state.
For the built-in observation composite the identity is
`cffg.mu3_is.v1`. A P-substitution constraint names it through
`parameter_message=mu3_is_v1`; `A` is the likelihood's matrix parameter
blob/base posterior, `z` its `in` edge, and `c` the facing categorical goal
blob. Multiple composite instances reading the same `A` blob form one
functional-message group. This representation survives JSON and `.cffgz`
round trips without serializing a Python closure or a sample array.

### D6b.2 Functional message

Let `A ∈ [0,1]^{M×K}` be column-stochastic,
`zbar ∈ Δ^{K−1}`, and `c ∈ Δ^{M−1}`. Let
`Abar=E_q(A)[A]` be the current matrix marginal mean and
`pbar=Abar zbar` the current posterior-predictive observation belief. The
P-substituted observation model is `p(x|z,A)=Cat(x|Az)`. Part II §5.2,
Fig. 5 and Appendix C.6 define

    h(A) := −diag(Aᵀ log A)
    r(Abar,zbar,c) := log c − log(Abar zbar)
    ξ(A;Abar,zbar,c) := Aᵀ r(Abar,zbar,c) − h(A)
    log μ3(A;Abar,zbar,c) := zbarᵀ ξ(A;Abar,zbar,c).           (D6b.1)

The overbars are essential and are easy to lose in PDF text extraction: the
denominator is the current marginal predictive `Abar zbar`, not the
sample-specific `Azbar`. During one coordinate update it is held fixed while
`μ3` is evaluated as a function of `A`; the outer message iteration brings
`Abar` to self-consistency. A scalar form is

    φ(A;Abar,zbar,c) := log μ3(A;Abar,zbar,c)
      = Σ_{x,k} zbar_k A_{xk} log A_{xk}
        + Σ_x (Azbar)_x [log c_x − log pbar_x].                (D6b.2)

Every `0 log 0` and zero-times-log-ratio term is exactly zero. If a sampled
predictive `(Azbar)_x>0` while `c_x=0`, the score is `−∞`, correctly assigning
zero functional weight. A positive sampled predictive with `pbar_x=0` makes
the score `+∞` and exposes an incoherent cavity instead of being floored.
When `(Azbar)_x=0`, that coordinate contributes zero even at a support
boundary. No probability floor changes support.

**Non-closure.** A Dirichlet natural log-message is
`const + Σ_{x,k} η_{xk} log A_{xk}`, affine in `log A`. Equation (D6b.2)
contains both linear `A_{xk}` and `A_{xk} log A_{xk}` terms; the effective
coefficient of `log A_{xk}` therefore varies with `A`. Its Hessian cannot
equal that of a Dirichlet log monomial on an open subset. A column with
`zbar_k=0` is the vacuous exception, but there is no Dirichlet family that
represents the general message. It must not enter the D6a concentration/count
slots or be silently moment-matched.
*Executable:* `test_mu3_log_density_matches_expanded_formula_and_is_not_dirichlet`.

For planning slices `t=1…T` that share `A`,

    Φ(A;Abar) := Σ_t φ(A; Abar,zbar_t,c_t),                    (D6b.3)
    q*(A) := q0(A) exp Φ(A;Abar) / Z,
    Z := E_{q0}[exp Φ(A;Abar)],   Abar=E_q*[A].                (D6b.4)

where the base
`q0(A)=∏_k Dir(A_.k|α_.k)` must be finite and strictly proper. A missing,
vacuous, non-finite, zero, or negative base concentration is a hard error.
The same draw `A_s` is evaluated against every slice before weights are
normalized; normalizing slice-by-slice would define a different posterior.

Equation (D6b.4) is a fixed-point definition: a coordinate update evaluates
weights with the previous `Abar`, and repeated updates with reused particles
must make both weights and `Abar` stationary.

The Figure 5 GFE composite needs only two primitive weighted moments:

    Abar       = E_q*[A]
    hbar       = −E_q*[diag(Aᵀ log A)]
    r_t        = log c_t − log(Abar zbar_t)
    rhobar_t   = Abarᵀ r_t − hbar
    Ephi_t     = zbar_tᵀ rhobar_t
    EΦ         = Σ_t Ephi_t.                                  (D6b.5)

`Abar zbar_t` is the posterior predictive observation belief. `rhobar_t`
drives the state-side fixed point/message and gives the Figure 5 average
energy `U_x,t=−zbar_tᵀrhobar_t`. There is no `E[log A]` in this local
composite; it belongs to the separate Dirichlet base/prior ledger. Because
(D6b.4) is the coordinate-optimal parameter belief for the held cavity,

    KL(q* || q0) = E_q*[Φ(A;Abar)] − log Z,
    KL(q* || q0) − E_q*[Φ(A;Abar)] = −log Z.                  (D6b.6)

Thus the complete parameter ledger is one prior/posterior KL correction plus
all slice energies, or equivalently `−log Z`; it is not just `−EΦ`.

### D6b.3 Importance-sampling and status contract

**Proposal and weights.** Draw `S` independent matrices
`A_s ~ q0(A)` in canonical column order. The proposal is exactly the proper
base, so no proposal-density subtraction remains:

    ℓ_s = Φ(A_s;Abar)
    log ŵ_s = ℓ_s − logsumexp(ℓ_1,…,ℓ_S)
    ŵ_s = exp(log ŵ_s)
    log Zhat = logsumexp(ℓ_1,…,ℓ_S) − log S.                  (D6b.7)

`−∞` scores have exactly zero weight. NaN or `+∞` scores are divergence. If
every score is `−∞`, normalization is undefined and the result is divergence,
not a uniform fallback. `Abar` and `hbar` in (D6b.5) are weighted sums with
`ŵ_s`; the resulting `Abar` is the next fixed-point iterate. The
finite-sample ledger uses
`KLhat = Σ_s ŵ_s ℓ_s − log Zhat` and total parameter contribution
`−log Zhat`, preserving the identity in (D6b.6) for the empirical base
measure.

**Diagnostics and collapse.**

    ESS := 1 / Σ_s ŵ_s²,        ESS fraction := ESS/S.         (D6b.8)

The runtime configuration supplies a dimensionless minimum ESS fraction.
Below it, the attempt is `budget_exhausted`: diagnostics and particles may
be inspected, but its beliefs/score cannot be required as converged.
Resampling weighted particles would duplicate existing information without
improving the importance estimate, so the built-in evaluator does not hide
collapse behind SIR. The response is to increase `S`, improve the proposal in
a future registered evaluator, or start an independent refresh epoch; a
refresh consumes a new split key and replaces all particles.

**PRNG and reuse.** An attempt receives one explicit key. At each refresh,
exactly

    next_key, sample_key = jax.random.split(key)

is performed; `jax.random.split(sample_key, K)` then assigns one subkey to
each of the `K` columns in canonical order and each subkey draws `S`
Dirichlet columns. `next_key` is returned. The particles and weights are reused through
every deterministic message sweep of that attempt (common random numbers).
Identical evaluator metadata, arrays, configuration, and input key must replay
bitwise. Samples/weights are runtime state, not template/blob state; a runtime
checkpoint may store them for mid-attempt replay, while a fresh reconstruction
needs only the template, blobs, configuration, and key.

For the rolling trial lifecycle, the proper base is the exact raw A posterior
written by `Learnables` before preparation. `RollingAgent` owns a small planning
runtime `(epoch, key_cursor, RunResult, invalidation flags)`. A solved unchanged
trial returns the same result and consumes no key. Perception accumulates the A
sufficient statistic once, then invalidates planning; exact equality between
the next written count rows and stored `base_alpha` is required before any
particle reuse. The `trial` policy draws a new set at that boundary. Under the
explicit `posterior` policy a context-only rollover reconstructs a fresh
message state with the stored samples and base moments, then solves the same
sample objective without another split. Checkpoints store the full prepared
state rather than regenerating samples, so continuation does not depend on a
later JAX sampler implementation.

*Executable:* `test_trial_loop_matches_direct_engines_and_checkpoint_replays`,
`test_metadata_key_and_fixed_epoch_are_explicit`, and
`test_float32_ten_slice_agent_keeps_one_shared_evaluator_finite`;
`test_rolling_agent_two_plans_match_binary_quadrature_and_parameter_ledger`
supplies the independent two-plan quadrature and ledger anchor.

**Reference-implementation boundary.** Part II requires a functional message,
importance-sampled expectations, a stochastic GFE trace, and post-burn-in
policy averaging; it does not prescribe the proposal, particle count, ESS
threshold, resampling, reuse, or RNG protocol. LAIF commit `9453782`
represents `mu3` as a Julia closure, requests 20 `LeftProposal` particles,
and relies on RxInfer/BayesBase's global-RNG bootstrap sampler and
linear-space weights. BayesBase reuses particles while multiplying further
factors and resamples below ESS `S/10`, but neither ESS nor weight-collapse
status reaches the LAIF result. Those are reference choices, not paper
requirements. CFFG keeps the useful left/base proposal and particle reuse,
but makes the evaluator serializable, normalization log-space, the key
explicit, and collapse loud; it does not copy the reference's hidden
resampling/global-RNG behavior.

**Termination and policy scores.**

- `converged`: with one fixed particle set, the ordinary FE/message
  stationarity checks pass, every required expectation and FE is finite, and
  the ESS threshold passes.
- `budget_exhausted`: the deterministic sweep budget ends before stationarity,
  or weights are finite but ESS collapses below the configured threshold.
- `diverged`: the base is improper; inputs, deltas, expectations, or FE become
  non-finite; a score is NaN/`+∞`; or all scores are `−∞`.

A policy-score estimator may run independent refresh epochs, discard a
configured burn-in prefix, and average `log Zhat`/complete FE over the
remaining **converged** epochs. Burn-in length is estimation policy (Part II
uses ten iterations), never a convergence criterion. Any diverged epoch makes
the enclosing result diverged; a budget-exhausted/collapsed epoch prevents a
converged label even if an average looks stable.

**Hostile-input contract.** Proper sparse Dirichlet bases are accepted without
floors. Boundary samples with exact-zero `A` entries use (D6b.2)'s exact
support conventions. A goal zero yields either a zero contribution when the
sample predictive is zero or `−∞` weight when it is positive; a zero marginal
predictive facing positive sampled mass is incoherent and diverges. Float32
uses dtype-derived validity checks, and matrix/state dimensions 10–100 times
the binary oracle must remain finite.
*Executable:* `test_mu3_importance_sampling_matches_binary_quadrature`,
`test_mu3_replays_from_explicit_key_and_combines_slices`,
`test_mu3_hostile_support_weight_collapse_float32_and_scale`.

## D6c — The conjugate `mu1(c)` learned-goal message (cff-gjjk)

### D6c.1 The plain-English version

A fixed goal vector says which future observations are desirable. A learned
goal instead carries a proper Dirichlet belief over that vector. One future
GFE composite predicts observation mass `n=Abar zbar`; that mass is one soft
categorical count, so its message to the goal is an ordinary Dirichlet
message. Composites sharing the same serialized goal prior add their soft
counts before forming one posterior.

Inference sweeps refine that one trial's prediction. They do not represent
new trials: every sweep replaces `n`, while the incoming `alpha0` remains
fixed. Only an explicit completed-trial boundary may carry the converged
posterior forward as the next prior.

### D6c.2 Message, state coordinate, and shared goals

For future slice `t`, let

    n_t := Abar_t zbar_t,                 Σ_x n_t,x = 1.

Then Part II Fig. 5/App. C.3 gives

    log mu1,t(c) = n_t^T log c + const,
    mu1,t(c) proportional to Dir(c | n_t + 1).                (D6c.1)

The `+1` describes the message distribution itself. Multiplication by the
proper prior `q0(c)=Dir(alpha0)` adds natural parameters, so for every slice
sharing that goal prior,

    n := Σ_t n_t,             q(c)=Dir(alpha),  alpha=alpha0+n. (D6c.2)

There is no additional `+1` in `alpha`. The GFE state coordinate consumes

    ell := E_q[log c] = digamma(alpha)-digamma(Σ_x alpha_x),
    rho_t = Abar_t^T[ell-log(Abar_t zbar_t)]-hbar_t.           (D6c.3)

It is `E[log c]`, not `log E[c]`. In the serialized graph, each categorical
goal connects its `statistic` role through a parameter edge to a Dirichlet
prior, carries an explicit mean-field bead, and its facing P-substitution
declares `goal_uncertainty=dirichlet`. Reusing one prior blob name ties the
composites even when their hidden-state cardinalities put them in different
execution groups. Equal prior values under distinct blob names do not tie them.
One `GoalParameterPlan` collects original predictive contributions across all
groups and writes `n` back to every derived carrier edge. Its runtime owner is
`goal_parameters.py`. Every local solve reads the pre-sweep shared coordinate;
pooling follows all those solves and precedes damping. The trust-region chart
also gives each shared message side one coordinate, copied to every alias in
trial states. The template and prior blob are source truth;
posterior messages are runtime state.

### D6c.3 Complete ledger and rollover boundary

The goal-specific complete contribution is

    KL[Dir(alpha)||Dir(alpha0)] - n^T ell.                    (D6c.4)

Combining likelihood, prior, posterior entropy, and parameter-edge correction
before evaluation gives the stable form

    log B(alpha0)-log B(alpha)
      +(alpha-alpha0-n)^T ell.                                (D6c.5)

At the coordinate update (D6c.2), the expected-log coefficient is exactly
zero. This is the same cancellation as D6a and is essential for sparse
float32 priors. The remaining per-slice GFE terms—predictive entropy,
`hbar(A)`, state entropy, and ordinary state-factor/edge terms—remain in the
structural ledger; `-n_t^T ell` must not be counted a second time.

Away from that coordinate relation, retain the entire coefficient in D6c.5.
The ledger holds the evaluated state's `alpha` fixed and recomputes its local
predictions. Their sum is not generally the stored count message, nor the
stored predictive output after damping. `shared_goal_energy` charges this
full expression once across shape groups.

`Engine.goal_prior_updates` reads the converged posterior keyed by serialized
prior blob. `Engine.with_goal_priors` accepts it only on a fresh state, making
the trial boundary explicit and refusing within-trial accumulation.
`RollingAgent` stages the latest converged planning posterior and rolls it
once in `reset_episode`; checkpoints preserve both current and staged values.

This implements the generic unobserved Fig. 5 message. The particular Part II
section 7.2 reference experiment instead rolls the final *observed* outcome
message at trial completion. CFFG does not silently equate those protocols:
observed categorical learning remains the ordinary D6a path, while predicted
goal rollover is this explicit API.

Exact-zero predicted mass contributes exactly zero count. Proper positive
`alpha0` keeps the coordinate proper; missing/improper priors are compile
errors. No absolute probability floor is introduced, and float32 plus
observation cardinality tens of times larger than the tiny oracle must remain
finite.
*Executable:* `test_mu1_shared_goal_posterior_and_complete_fe_match_direct_algebra`,
`test_sweeps_replace_mu1_and_explicit_rollover_adds_one_new_trial`,
`test_float32_sparse_zero_mass_and_uncomfortable_observation_scale`.
Cross-group authorities in `test_shared_goals.py`:
`test_mixed_shape_step_pools_one_shared_goal`,
`test_off_coordinate_energy_charges_one_shared_parameter_term`,
`test_outer_trial_coordinates_keep_goal_aliases_equal`, and
`test_float32_sparse_support_with_32_shared_composites`. The off-coordinate
oracle deliberately changes both count and stored predictive messages; its
constant channels make the expected complete energy independent of the
production local solver.

---

## D6d. Static nonlinear parameter inference with particles

Suppose a sensor measures an effect of an unknown physical parameter.
`FiniteHypotheses` answers an exact question when the prior itself has
only the listed possibilities. A continuous parameter can have values
between them. Drawing sample values from its prior represents that
continuum approximately. Resampling copies plausible draws. A proposed
move to a new value needs to explain **all** the readings acquired so far.

**Target.** The first continuous contract uses independent proper beta
priors on declared finite intervals, and normalized Gaussian observations
with known positive-definite covariance. A deterministic, versioned
model maps each physical parameter vector and recorded input to the
conditional observation mean. Inputs, actions and missingness are
conditioned upon. An observation interval that is itself informative
would require an explicit sampling model. For observations through event
t, write

    L_t(θ) = Normal(y_t | f(θ,x_t), R_t)
    γ_t(θ) = p_0(θ) × product of observed L_s(θ) through t
    Z_t = integral γ_t(θ) dθ,    π_t = γ_t / Z_t.

The Gaussian normalization contributes to evidence, including when it
cancels in posterior odds. A general approximate graph free energy cannot
replace the conditional log likelihood in this identity. A missing reading
has likelihood one and consumes no event or random draw in this contract.

For each coordinate use θ_j = l_j + (u_j−l_j) sigmoid(z_j), with
u_j > l_j. Define the beta prior on the unit fraction. In z coordinates
the interval width in the Jacobian cancels the inverse width of its
physical prior density. The log prior plus Jacobian then contributes
a_j log sigmoid(z_j) + b_j log sigmoid(−z_j) − log Beta(a_j,b_j).
This admits only the declared open interval and includes the volume
correction once. External clipping would change the target.

**One observation.** Initialize independent draws from the prior with
weights 1/N and evidence 1. Use the existing normalized weights W_i to
compute c_t = Σ_i W_i L_t(θ_i) by log-sum-exp. Accumulate log c_t once,
then weight each draw by W_i L_t(θ_i)/c_t. Compute ESS = 1/Σ_i W_i².
If ESS falls below a declared fraction of N, draw one independent uniform
in each stratum [j/N,(j+1)/N), look it up in the cumulative weights and
give each selected child weight 1/N. Its expected offspring counts,
conditional on those weights, are N W_i. Otherwise retain the weighted
population. Saving a special place for the best draw changes those counts.

After either branch apply the **same** Metropolis kernel to each draw.
Use a symmetric Gaussian random walk in z whose scale and number of
proposals were set before seeing the population. Accept with probability

    min(1, γ_t(θ') |dθ'/dz'| / [γ_t(θ) |dθ/dz|]).

Rejection keeps the previous parameter. The accepted and rejected outcomes
both retain their incoming weight. Symmetry gives detailed balance because
each direction transports the smaller of the two unnormalized target
densities times the common proposal density. A move must reevaluate the
likelihood of the retained observations or an exactly sufficient summary.
Reusing the old proposal's cached likelihood evaluates a different target.

**Which evidence is unbiased?** Let M_t be this data-defined kernel and
let η_t^N denote the weighted empirical measure after the move. Conditional
on the previous particles, in *both* resampling branches the expectation
of the new unnormalized estimate on any test function g is

    Zhat_(t−1) η_(t−1)^N [ L_t M_t g ].

Induction from independent prior draws, and π_t M_t = π_t, give
E[Zhat_t η_t^N(g)] = ∫ γ_t g. In particular E[Zhat_t] = Z_t in exact
arithmetic. Self-normalized posterior estimates and individual evidence
ratios can be biased at finite N. Jensen gives E[log Zhat_t] ≤ log Z_t.
Neither resampling nor a move adds a second evidence increment.

Even a valid Metropolis move can break this proof if applied only when
the sampled ESS is low. With two particles, prior P(1)=1/4, first
likelihood potentials (1,2), then (0,1), the true normalizer is 1/2.
A symmetric flip at the first posterior accepts with probabilities
2/3 from 0 and 1 from 1. Using that flip in both branches preserves the
expected estimate of 1/2. Moving only mixed initial samples, the only
ones resampled at ESS < 1.9, gives 1/4. The historical PCGym prototype
keeps an elite and jitters the other resampled parameters. Its resultant
ensemble has a distinct search interpretation.

**Failure and restart.** Exact log zero denotes an excluded outcome.
When all sampled likelihoods vanish, the estimated evidence is zero.
This establishes a lack of sample support. Claiming true impossibility
requires a separate support proof. Keep zero estimates in ensemble
evidence averages. Invalid NaN or positive infinite evaluations, malformed
covariance and unrepresentable finite log densities fail atomically.
Retain the last committed state on failure and expose the failed step and
its reason. Keep log weights even when a probability readout rounds to
zero. Rejecting an out-of-support proposal leaves its parent in place.

A checkpoint binds the prior, transformation, registered mean identity
and version, covariance, observation dtype, population size and kernel
configuration. It retains the applied input/observation history, particles
in z, normalized log weights, accumulated log evidence, event counter and
the explicit random key. A restored run on the same backend must reproduce
the next ancestors, proposals and accepted particles. Use separate keys
for prior draws, stratified positions, proposals and acceptance uniforms.
With t observations and N particles, a move costs O(Nt) likelihood
evaluations without an exact sufficient statistic. A bounded history that
drops old observations changes this target.

**Executable reference.** `tests/test_static_particle_derivation.py` checks
nonlinear Gaussian evidence against numerical integration and the existing
finite-bank likelihood. A second likelihood, 4θ(1−θ) for a binary
success, gives an exact polynomial integration oracle and two
indistinguishable parameter values. It checks the transformed density,
finite-population means and evidence with 128 and 1,280 particles, and
rank calibration on 128 simulated prior-predictive data sets. These
experiments establish tolerances for this fixture. The proof above gives
the evidence result under the stated assumptions.

---

## D7 — Mixed-GFE outer stationarity and globalization (cff-wafy, cff-weff)

### D7.1 The plain-English version

The Newton solve inside one GFE composite answers a local question: given all
of its incoming messages, which local belief satisfies the P-substituted
stationarity equation? A graph with several such composites asks a second,
coupled question: are all of those local answers, the ordinary factor
messages, and the beliefs on their shared edges mutually consistent? Repeating
one damped sweep is only a fixed-point iteration for that second question.
Part II proves what its fixed points mean, but deliberately does not prove
that the iteration reaches one.

This section turns the complete undamped mixed sweep into an explicit
nonlinear residual. Categorical message scales are removed, exact zeros stay
on a named support face, and Gaussian and exponential-family messages use
minimal natural coordinates. On a proper fixed-support chart, a zero residual
is exactly a stationary point of the original constrained Bethe/generalised
free energy, subject to the assumptions below. The residual does not replace
that free energy; it is a numerical representation of its stationarity
equations.

The familiar convergent-Bethe double loop does not cover the complete
supported GFE objective. Its entropy bound is valid, but learned/facing
beliefs and parameter mean fields introduce multilinear P-substitution terms
that can remain non-convex after every concave Bethe edge entropy is bounded.
Route A is therefore rejected for the general engine contract. Route B is a
gauge-reduced trust-region least-squares solve of the original stationarity
residual. Trust-region globalization guarantees progress toward a stationary
point of the numerical merit under standard assumptions; only a zero residual
is inference convergence. A nonzero stationary merit is a solver failure, not
an approximate belief and never a policy score.

### D7.2 The complete constrained problem

Let \(\mathcal V\) contain every node-local belief and \(\mathcal E\) every
interior edge belief represented by a sum/GFE plan. This includes ordinary
factor beliefs, P-substituted composite beliefs, mean-field parameter beliefs,
and Gaussian or other minimal exponential-family beliefs. Write the unchanged
ledger assembled by `ledger.make_belief_energy` as

    F(b) = sum_{a in V} F_a(b_a) + sum_{e in E} H_e(b_e).       (D7.1)

`F_a` is the node-local term already registered for the factor: an ordinary
Bethe/VMP term, the direct Part-II or D1 P-substituted term, or a parameter
prior/posterior term from D6. The positive edge entropy is the Forney
overcounting correction. Equation (D7.1) is notation for the existing
complete ledger, not a new objective or a replacement decomposition.

Let \(h(b)=0\) collect an independent basis of:

- normalization and node-to-edge marginal consistency;
- Gaussian/EF moment consistency in the family's minimal sufficient
  statistics;
- P-substitution, mean-field, parameter-tying, observed-data, and active hard
  constraints; and
- the exact BP-island boundary conditions represented by scheduled messages.

Structural zeros and forbidden hard-factor configurations are removed from
the domain. Any remaining probability inequality is written \(b_i\geq0\).
The complete Lagrangian is

    L(b, lambda, nu) = F(b) + lambda^T h(b) - nu^T b,
    h(b)=0, b>=0, nu>=0, nu_i b_i=0.                           (D7.2)

This includes the node and edge equations whose multipliers are represented
by messages. It also makes the support qualification explicit: removing a
structural zero is an equality-domain choice, while setting an otherwise
feasible probability to zero is an active inequality and needs the
corresponding complementary multiplier.

#### Fixed-support charts

Choose one support stratum \(\Omega_S\). Every allowed categorical node and
edge belief is strictly positive relative to \(S\), every required
normalizer and entropy is finite, and every aggregate continuous-family
belief is proper. A categorical message \(m\) with support \(S_m\) has one
irrelevant additive scale. With a deterministic reference
\(r_m\in S_m\), pack

    c_m(m) = (m_i - m_{r_m})_{i in S_m \ {r_m}}.               (D7.3)

Coordinates outside \(S_m\) are absent, not floored. Thus
`c_m(m + kappa)=c_m(m)` exactly. Gaussian messages pack their information
vector and the independent entries of the symmetric precision matrix; the
aggregate edge precision, not every individual cavity, must be positive
definite. Other EF messages pack only the natural coordinates of a minimal
family whose aggregate parameter lies in the interior of its proper domain.
Parameter-message and fixed-particle `mu3` coordinates that change during an
outer sweep are part of the state too; immutable model parameters are not.

For numerical scaling, the continuous blocks are first made dimensionless.
A Gaussian block uses a fixed affine whitening from the proper initial edge
belief. A minimal EF block uses the Fisher metric at a fixed proper reference
belief. Categorical log ratios are already dimensionless (nats). These
changes are invertible coordinate choices; they do not alter a belief or
stationarity equation.

Let \(C\) concatenate these reduced coordinates and let \(C^{-1}\) choose the
canonical representative of every message class. The admissible chart
\(\mathcal Y_S\) contains exactly the states for which every local rule,
ledger term, and scheduled propagation is defined and proper. Marginal
consistency need not hold away from a root.

#### One complete outer map

For fixed model parameters, fixed particle samples, fixed support, and a fixed
hard-constraint phase, define \(T\) as:

1. solve every Part-II/D1 local P-substituted belief to its reported
   stationary solution;
2. execute every other non-eliminated iterative factor/parameter update;
3. refresh scheduled BP islands (a complete two-pass on each forest and one
   colored sweep on each cyclic island); and
4. put every message and auxiliary outer coordinate in its canonical gauge.

There is no damping in \(T\). Damping changes the path but not a fixed point
when it is a finite convex combination; it is not part of the equations being
solved. A stochastic `mu3` refresh defines a new sample objective and hence a
new \(T\); one residual solve reuses one particle set as required by D6b.
Define

    R(y) = C(T(C^-1(y))) - y.                                  (D7.4)

Forest BP messages may be absent from \(y\) only when their conditional
fixed point is unique up to gauge and the schedule reconstructs it exactly.
Cyclic BP messages remain coordinates. A composed schedule is not allowed to
hide a block whose intermediate equation is unsatisfied.

### D7.3 Zero-set equivalence

**Assumptions.**

1. **Fixed relative interior.** \(\Omega_S\) is constant in a neighborhood,
   all allowed categorical beliefs are positive on it, no positive predicted
   mass faces an exact-zero likelihood/goal, and all normalizers are finite.
   Structural support is nonempty.
2. **Proper minimal continuous families.** Aggregate Gaussian precisions are
   positive definite; aggregate EF natural parameters lie in the interior of
   a minimal proper family; the required log partitions and moments are
   twice continuously differentiable.
3. **Regular constraints.** The selected equalities in (D7.2) are an
   independent local basis (LICQ after normalization and multiplier gauges
   are removed), and `F` and those constraints are \(C^2\) on the chart.
4. **Complete local equations.** Every registered update used by \(T\) is
   algebraically equivalent in both directions to its block stationarity and
   consistency equations. Its conditional stationary belief is unique on
   the chosen branch and depends smoothly on the incoming coordinates. For
   the fixed-channel Part-II and D1 discrete composites this follows from the
   positive tangent Hessian

       diag(1/q) + P^T diag(1/(Pq)) P;

   `_gfe_solve_result` selects that gauge-reduced solution. Ordinary positive
   sum-product updates and proper minimal-family conditional updates have the
   analogous unique normalized solution. A future rule that cannot establish
   branch completeness must retain its local belief as an unknown and add its
   direct stationarity equation instead of hiding it behind a selected solve.
5. **Faithful scheduling.** One application of \(T\) covers every
   non-eliminated block. An eliminated forest has a unique conditional BP
   solution and is reconstructed by the exact directed pass. Fixed points of
   a colored or flooding sweep are the simultaneous ordinary update
   equations.
6. **Determinism and exact local status.** Particles, data, active constraints,
   and parameters are fixed during the solve. Every local inner status is
   `converged`; an exhausted/diverged local solve leaves \(T\) undefined for
   purposes of a convergence claim.

**Theorem 1 (fixed point iff constrained stationarity on
\(\Omega_S\)).** Under Assumptions 1–6,

    R(y)=0

if and only if the beliefs reconstructed from \(C^{-1}(y)\) and their message
multipliers satisfy every local Part-II, D1, ordinary-factor, parameter, and
edge consistency equation, and therefore the first-order KKT equations
\(\nabla_b L=0,\ h(b)=0\) of (D7.2) relative to \(\Omega_S\).

*Proof.* Because \(C\) is a bijection on message gauge classes, \(R(y)=0\)
means \(T(m)\) and \(m\) differ only by harmless categorical scales. By
faithful scheduling, every non-eliminated outgoing message is therefore a
fixed point of its registered update and every eliminated forest message is
its unique conditional BP solution. Assumption 4 converts each of those
relations, in both directions, into the corresponding node-local
stationarity equation and its outgoing marginal/moment consistency
equations. The cavity messages are precisely the independent Lagrange
multipliers for those consistencies; P-substitution and mean-field updates
supply their declared constraint equations. Collecting all blocks gives
\(\nabla_bL=0\) and \(h(b)=0\). Conversely, KKT stationarity gives every
registered local relation by the Part-II/D1 and ordinary message
derivations. Conditional uniqueness makes each update return the same belief
and outgoing multiplier class, while exact forest elimination reconstructs
the same island solution. Hence \(T(m)\) is gauge-equivalent to \(m\), so
\(R(y)=0\). ∎

The fixed-support qualification is material. If a zero coordinate is an
optimizer-chosen active inequality rather than a structural zero, Theorem 1
proves only tangent stationarity on that face. Full KKT additionally requires
the excluded-coordinate dual inequalities and complementarity in (D7.2).
Support changes therefore use an active-set certificate and restart with a
new exact chart; they never add a probability floor. A hardening-phase change
likewise creates a new active problem and restarts \(T\).

The theorem is first order only. With an independent constraint Jacobian
\(A\), let \(Z\) span its tangent/null space. A negative eigenvalue of
\(Z^T\nabla^2_{bb}LZ\) rules out a local minimum; positive definiteness is a
sufficient second-order condition for a strict constrained local minimum.
Positive semidefiniteness alone is only necessary. A stationary or strict
local point is not a global minimum of the generally non-convex GFE. Global
optimality needs a separate convexity or comparison proof.

### D7.4 Route A: why the available double-loop proof does not close

For an ordinary Kikuchi objective, the non-convex entropy allocation can be
written

    F_K = sum_a (E_a(b_a) - H(b_a)) - sum_e c_e H(b_e),

where every potential energy \(E_a\) is linear and the constraints are
linear marginal consistencies. Whenever a counting number makes
\(+|c_e|H(b_e)\) concave, KL nonnegativity supplies

    H(b) <= -sum_i b_i log b_i^(old).                          (D7.5)

This affine cross-entropy bound touches in value and first feasible
variation: the omitted `+1` multiplies `sum_i delta b_i=0`. Replacing all such
concave entropies gives the convex inner problem used by convergent
Bethe/Kikuchi double loops. Exact zeros already require a fixed support,
because crossing a zero of the reference belief makes (D7.5) infinite.

The fixed-channel, fixed-goal P-substituted discrete term is not itself the
obstruction. With \(\pi\) the state-side belief, \(r=P\pi\), and fixed
conditional entropy/goal terms, its nonlinear part is

    -H(pi) - H(r),

whose Hessian is the positive matrix in Assumption 4. The ordinary positive
edge entropies could still be bounded by (D7.5).

The complete supported Part-II objective can vary both facing beliefs and
parameter mean fields. With
\(\pi(a)=q(z)q(\theta)\), \(\tau(b)=q(w)q(\phi)\),
\(r=P\pi\), and \(C(x,b)=-\log\tilde p(x|b)\), the local form contains

    G(pi,tau) = -H(pi) - H(tau) - I_pi(a;x) + r^T C tau.       (D7.6)

The last term is bilinear in \(r,\tau\), while \(r\) is multiaffine in the
actual mean-field coordinates. It need not be convex after all concave edge
entropies are bounded. A binary counterexample makes \(x=a\) deterministic
and uses a binary facing channel that matches \(x=b\) with probability
\(1-\epsilon\). At \(\pi=\tau=(1/2,1/2)\), scalar simplex coordinates give

    Hessian(G) = [[8, Delta_C], [Delta_C, 4]],
    Delta_C = 2 log(epsilon/(1-epsilon)).

For `epsilon=0.01`, `Delta_C^2 > 32`, so this node-local Hessian is
indefinite. Lifting \(a,b\) into one region belief makes the energy linear
only by retaining the non-convex independence/P-substitution constraint;
dropping it changes the variational family. Freezing the recursive
predictive marginal also has the wrong direction:

    sum r log r - sum r log r_old = KL(r || r_old) >= 0,

so the cross term is a lower bound on `-H(r)`, not the needed upper bound.

Therefore the Heskes/Zoeter construction does not prove a tight convex
majorizer for the unchanged general supported objective, and no cited result
supplies a support-safe Gaussian/EF factor-local replacement. This is the
precise failed assumption for Route A; it is not an impossibility theorem for
every future quadratic or Bregman majorizer on a restricted chart. Route B is
the selected production contract for cff-weff.

### D7.5 Route B: gauge-reduced trust-region residual solve

Let the dimensionless reduced coordinates be divided into natural blocks.
At the start \(y_0\), freeze a positive diagonal residual scale \(D\). For
block \(j\),

    d_j = max(rms(R_j(y_0)), sqrt(finfo(dtype).eps) * u_j),    (D7.7)

where \(u_j\) is one unit in the block's dimensionless chart. The second term
only prevents division by zero at the dtype's resolution; it is not a model
ridge or probability floor. Recomputing \(D\) after each step would silently
change the merit and invalidate the standard theorem. Define

    f(y) = D^-1 R(y),       phi(y) = 0.5 ||f(y)||_2^2.         (D7.8)

Every `R=0` point is a global minimum of this numerical merit and, by
Theorem 1, a stationary point of the original constrained GFE. The converse
for stationary merit points is false:

    grad phi = J_f^T f = 0

allows a nonzero `f` orthogonal to the range of \(J_f\). Consequently `phi`
never enters `ledger.make_belief_energy`, a node ledger, a learned parameter, or a policy
score. It is only step-acceptance machinery.

At iteration \(k\), approximately solve the Gauss--Newton trust-region model

    min_s 0.5 ||f_k + J_k s||^2
    subject to ||S_k s|| <= Delta_k,                           (D7.9)

where \(S_k\) is a uniformly positive dimensionless coordinate scaling. Use
the standard ratio of actual to predicted merit reduction to accept/reject
the trial and shrink or grow `Delta`. Levenberg--Marquardt is the equivalent
normal equation

    (J_k^T J_k + lambda S_k^T S_k) s = -J_k^T f_k,

with `lambda` chosen as the trust-region multiplier, not by an independent
ridge schedule. Truncated Steihaug CG needs only `Jv` and `J^T v`; it must
return at least a uniform fraction of the Cauchy decrease. A dense global
Jacobian, normal matrix, or Hessian is outside this contract.

The local Corollary-1/D1 Newton loop must not be differentiated by unrolling
its iteration count. Its gauge-reduced stationarity equation supplies an
implicit JVP solve, and the transposed local system supplies the VJP. This
keeps global products matrix-free, preserves the exact local equation, and
batches the existing small factor-local linear solves under `vmap`.

**Theorem 2 (honest globalization claim).** Suppose the initial merit
sublevel set is compact and remains a positive distance inside one admissible
\(\mathcal Y_S\); \(f\) is continuously differentiable there with a bounded,
Lipschitz (uniformly continuous is sufficient for weaker forms) Jacobian; the
trust-region scaling is uniformly bounded and positive; and every subproblem
step achieves the required Cauchy decrease. Then the standard trust-region
iteration from any admissible initial point drives
`||grad phi||` to zero (or has `liminf=0` under the weaker hypotheses), and
every accumulation point is first-order stationary for `phi`.

This is globalization from an admitted start, not global minimization. It
implies `R -> 0` only with an additional error bound, for example a uniform
positive lower bound on the smallest singular value of \(J_f\) at limit
points (a nonsingular square residual Jacobian is sufficient). Near a
zero-residual root with a Lipschitz full-rank Jacobian, Gauss--Newton/LM has
its usual fast local convergence. Without that rank/error-bound condition, a
nonzero stationary merit, rejected-step radius collapse, or exhausted Krylov
budget is `budget_exhausted` with a diagnostic such as
`stationary_nonroot`; it is never `converged`.

Numerical convergence requires all of:

- the existing dtype-scaled componentwise fixed-point certificate for `R`;
- a finite, stationary original `ledger.make_belief_energy` ledger at the same accepted
  state;
- every local inner status `converged`; and
- support/propriety and predicted-reduction checks passing.

A non-finite current residual, derivative product, belief, or original FE is
`diverged`. An empty/inconsistent structural support is `infeasible`.
Improper/vacuous input for which a registered local rule is undefined is
`diverged` unless the compiler can prove structural infeasibility. A finite
trial that leaves the proper chart is rejected and shrinks the trust region;
repeated rejection to a dtype-derived radius floor is exhaustion, not
success. Root, gradient, rank, predicted-reduction, and radius floors use the
active dtype, chart units, block norms, and problem dimension. A relative
rank threshold has the form
`finfo(dtype).eps * max(m,n) * operator_scale`; no literal numerical ridge is
introduced.

### D7.6 Runtime realization and executable anchors

The cff-weff production implementation follows the
**Runtime numerical or status invariant** row of `ARCHITECTURE.md`.

- `rules._gfe_solve_result` keeps its Part-II/D1 equations and truthful local
  status. Its returned solution has a custom implicit JVP through the reduced
  local stationarity system; JAX transposes that rule for the VJP. Newton
  iterations are stopped before the implicit solution is attached, so their
  iteration count is not unrolled into the outer derivative. On an exact
  support face, supported incoming logits are normalized before the
  dtype-scaled finite workspace guard is applied; the guard therefore cannot
  turn a categorical gauge shift into a different local root or derivative.
- `execution.synchronous.make_sweep` and the mixed `ScheduleProgram` define
  the pure undamped \(T\). `ledger.make_belief_energy` remains the sole
  scientific objective. `OuterTrustRegionStrategy` owns phase control above
  the numerical solver in `outer.py`; `Engine.run` selects it for GFE plans and
  rejects nonzero `damp` unless `outer_solver="picard"` explicitly requests
  the historical diagnostic.
- `RunResult` retains the original FE trace/residual and local status, and
  exposes outer residual/merit, merit-gradient norm, trust radius,
  accepted/rejected steps, outer-map/trial/Krylov counts, solver compilations,
  and a termination reason distinguishing root, stationary-nonroot/stagnation,
  trust/Krylov budget exhaustion, rejected improper trials, infeasibility, and
  divergence. A terminal root check also requires finite merit and merit-gradient
  norm. An undefined derivative returns `nonfinite_evaluation` even when the
  forward residual is zero. `require_converged` continues to reject every non-root outcome.
- Host/JIT implementations share one residual, packing, support, and
  acceptance kernel. Flooding and mixed schedules have different maps but
  the same fixed-point equations under Theorem 1; both need parity tests.
  Exact two-pass schedules are N/A because they contain no iterative GFE
  structure. A hardening phase freezes its active constraints and restarts
  the solve.
- Packing shapes and support masks are static per active-set solve. A
  compiled Steihaug/JVP/VJP kernel accepts per-instance coordinates, scales,
  radii, Krylov masks, parameters, and observations under `vmap`. Engine-local
  caches key those kernels by exact support, dtype, continuous chart metric,
  and hardening phase; changed runtime values remain dynamic arguments. The
  current host controller owns each instance's active-set/status transitions;
  cff-wbhu can put that same carry in `lax.scan` rather than inventing another
  numerical method. Checkpoint decoding is N/A for this change.
- Before compiling a trust kernel, at most 128 half-damped Picard steps, and
  never more than half the caller's budget, may propose a root on the current
  exact support face. Mu3 plans skip this phase because their total budget
  must cover repeated outer-root and particle-moment block alternations. For
  other plans this is only a candidate phase: success still requires an
  independently evaluated undamped residual, converged inner status, feasible
  unchanged support and finite stationary `ledger.make_belief_energy` ledger.
  By default the host evaluates the matrix-free merit gradient unless the
  categorical certificate below proves its finiteness. Failure to find a root transfers the remaining
  iteration budget and latest valid state to the unchanged trust-region
  controller.
- For a fixed positive categorical sensor with column-stochastic channel
  $A$, write $z$ for the latent softmax and $q=Az$ for the prediction.
  Differentiating the local stationarity equations in logit coordinates
  gives $I+M$ modulo constants, with
  $M_{ij}=\sum_o A_{oi}A_{oj}z_j/q_o$. Every row of $M$ sums to one and
  dominates $\beta z^T$, where $\beta=\min_o\min_i A_{oi}/\max_i A_{oi}>0$.
  On the quotient by constants the oscillation of $Mx$ is bounded by
  $(1-\beta)$ times that of $x$. The inverse of $I+M$ therefore exists
  there, with oscillation norm at most $1/\beta$. Centering and fixing the
  reference coordinate gives a conservative inverse bound $k/\beta$
  for $k$ latent states. The implicit function theorem and composition with
  ordinary sum-product updates give a finite derivative on the fixed face.
  In plain English, positive sensor entries keep each predicted outcome
  reachable and bound the sensitivity of the inner solution to its inputs.
  For a normalized sum-product row on a fixed support face, each of the
  other input roles contributes at most two in the infinity norm (the
  difference of two conditional expectations). A separate Gaussian forest
  contributes no coordinates to this derivative after exact elimination.
  The executable check also bounds floating-point error in forming the
  local Jacobian and solving with pivoted LU, then checks exponent headroom
  along the actual schedule and in the squared gradient norm. It rechecks
  support, feasibility and the ledger at the representative decoded from the
  chart. An inconclusive bound requests the existing derivative diagnostic.
  The sparse-prior test in `tests/test_outer_gfe_formalism.py` compares both
  controllers with explicit differentiation, and `tests/test_outer_failures.py`
  exercises a finite root with an undefined derivative in both precisions.
- Forest factor-written messages are eliminated only on exact conditional
  islands; external half-edges remain fixed, and cyclic BP messages remain in
  the chart. Hard δ support is frozen once for its phase; multiple δ variables
  activate in deterministic sequence so a later decision conditions on the
  earlier fixed support. Fixed-particle `mu3` moments are refreshed as an exact
  factor-local block between fixed-scale trust solves, and convergence
  additionally requires that block to stop changing at the requested
  tolerance.
- A bounded Anderson/Picard shadow sequence is isolated from the production
  iterate. Its nonroot candidates enter only through the same Cauchy/model and
  actual-reduction safeguards as a trust step. A shadow state may be selected
  directly only after it independently passes the complete raw-root, local,
  support, and unchanged-ledger convergence certificate.
- The horizon-8 cycle fixture has 24-logit GFE-TM-scale members but is caused
  by eight ordinary observation-GFE composites coupled through a learned
  non-epistemic transition. The frozen state is an exact 8-position by
  2-mode corridor with beliefs `position=[1,0,...]`, `mode=[0,1]`, and one
  conjugate increment over a `6x8x8` Dirichlet prior:
  `alpha[5,0,0] += 1`. It contains no novelty schedule or behavioral result.
  The existing `32x4` D1 hostile case remains the larger local-rule anchor.

Executable anchors:

- `test_packed_outer_residual_is_gauge_invariant_at_checked_fixed_points`
  checks the chart, gauge invariance, and zero residual on the analytical
  T-maze and D1 fixed points.
- `test_two_composite_chain_matches_constrained_objective` independently
  optimizes the complete simplex objective, checks KKT consistency and the
  ledger, and classifies its selected point with the projected Hessian.
- `test_one_update_corridor_is_globalized_without_changing_the_equations`
  freezes the reusable one-update state, certifies its trust-region root, and
  retains explicit Picard mode as the bounded-cycle reproducer.
- `test_inner_solution_uses_implicit_stationarity_derivative` compares the
  local implicit JVP with an independent central difference.
- `test_matrix_free_trust_kernel_has_single_and_vmap_parity` checks that the
  compiled per-instance kernel preserves steps and diagnostics under `vmap`.

References: Part II Sections 4.4--4.5 and Appendix B; Heskes, Albers, and
Kappen, *Approximate Inference and Constrained Optimization* (2012);
Heskes and Zoeter, *Generalized belief propagation for approximate inference
in hybrid Bayesian networks* (2003); Yedidia, Freeman, and Weiss,
*Constructing Free-Energy Approximations and Generalized Belief Propagation
Algorithms* (2005); Moré, *The Levenberg--Marquardt Algorithm:
Implementation and Theory* (1977); Conn, Gould, and Toint,
*Trust Region Methods*; and Steihaug, *The Conjugate Gradient Method and
Trust Regions in Large Scale Optimization* (1983).

## D8 — Recurrent stick-breaking transitions via Pólya–Gamma VMP (cff-k9ws)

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

## D9 — Structured categorical smoothing for recurrent transitions (cff-s6yy)

### D9.1 The plain-English version

D8 treats the regime before a transition and the regime after it as
independent categorical beliefs. That makes every recurrence update cheap,
but it discards the main fact a transition is meant to express: adjacent
regimes are correlated. The cff-nbo9 oracle shows that the implemented D8
messages and learning readout are correct for that independent family, while
their consecutive-state responsibilities differ materially from exact chain
smoothing.

The repair is to keep one structured belief over the complete regime path.
For a fixed set of current Gaussian moments, each recurrence factor supplies
a table of bounded expected log transition scores. Ordinary forward/backward
sum-product then gives one singleton belief per time and one consistent pair
belief per transition. Those pair beliefs, not products of singletons, supply
the at-risk and signed-success masses used by the Gaussian message and by
coefficient learning.

This does not remove the separate Pólya–Gamma/Jaakkola–Jordan approximation.
With an uncertain Gaussian drive, the transition table is still a lower bound
on the expected log transition. The categorical coordinate is exact for that
bounded table. With a fixed observed drive, the bound is tight and the
categorical coordinate reduces to ordinary exact chain smoothing.

The selected production owner is the existing set of time-local recurrence
factors, using hybrid sum-product categorical messages and a factor-local pair
belief. On an acyclic regime chain, those local pair beliefs are the globally
consistent marginals of one path belief. Their ordinary Bethe node entropies
and categorical edge corrections already equal the chain entropy. A new
monolithic chain region would encode the same junction tree a second time,
would need special boundary and counting-number suppression, and would not
improve the objective. A scheduler may fuse a chain's local messages into one
forward/backward pass, but that is an execution optimization, not a new belief
or energy owner.

### D9.2 Structured family and bounded pair potential

Let `z_0,...,z_N` be the categorical regime path and let transition `t`
connect source `z_t=i` to destination `z_{t+1}=j`. The structured inference
family is

    q(z_0:N) q_G(X) product_til q(omega_til)
                    product_il delta(theta_il - theta_hat_il).       (D9.1)

`q_G(X)` denotes the Gaussian/collapsed belief already held by the engine. It
may contain structure outside the recurrence block, but recurrence transition
`t` reads only the marginal mean `m_t` and covariance `S_t` of its drive.
Each Pólya–Gamma coordinate remains independent across time, source, and
stick and is eliminated into the JJ bound. During inference the installed
coefficient `theta_hat_il=[R_il;r_il]` is a point value. The independent
Gaussian coefficient posteriors used between trials remain outside this
within-sequence objective; their means are installed on the next coordinate,
as in D8.4. Thus the only newly structured belief in (D9.1) is the complete
categorical path.

For transition `t`, source `i`, and stick `l`, define

    mu_til = R_il^T m_t + r_il,
    c_til^2 = mu_til^2 + R_il^T S_t R_il,
    omega_bar_til = tanh(c_til/2) / (2 c_til),                (D9.2)

with the analytic `1/4` limit at zero. Use the success and failure
scores in (D8.6) with `(mu_il,xi_il)` replaced by `(mu_til,c_til)`. Their decision-list
prefix gives the bounded expected log pair potential

    ell_t(i,j) = sum_l b_jl s_til^- + a_jl (s_til^+ - s_til^-),
    ell_t(i,j) <= E_qG[log p(z_{t+1}=j | z_t=i, x_t)].       (D9.3)

The algebraic form in (D9.3) says “failure for every at-risk stick, then
replace the chosen stick's failure by success.” It is the same score table D8
already computes. No generating state, regime, or parameter enters it.

Let `u_t(i)` collect the ordinary unary log potential and incoming evidence
on `z_t`. The structured categorical objective is

    F_Z^JJ[q_Z]
      = -H[q_Z]
        - sum_tij rho_t(i,j) ell_t(i,j)
        - sum_ti gamma_t(i) u_t(i),                           (D9.4)

where `gamma_t(i)=q_Z(z_t=i)` and
`rho_t(i,j)=q_Z(z_t=i,z_{t+1}=j)`. Since (D9.3) is a pointwise lower bound,

    F_Z^JJ[q_Z] >= F_Z^exact[q_Z] for every feasible q_Z,
    min_q F_Z^JJ >= min_q F_Z^exact.                          (D9.5)

The direction is conservative: the bounded negative free energy is above the
exact value. This comparison holds at the same `q_G` and installed
coefficients. It does not claim the bounded and exact objectives select the
same Gaussian beliefs.

### D9.3 Stationary messages, singleton beliefs, and pair beliefs

Stationarity of (D9.4) on the path simplex gives

    q_Z(z_0:N) = exp(
        sum_t u_t(z_t) + sum_t ell_t(z_t,z_{t+1}) - log Z_JJ
    ).                                                        (D9.6)

The normalized log-space forward and backward recursions are, up to an
additive gauge at each time,

    a_0(i)       = u_0(i),
    a_{t+1}(j)   = u_{t+1}(j) + logsumexp_i[a_t(i)+ell_t(i,j)],
    b_N(j)       = 0,
    b_t(i)       = logsumexp_j[ell_t(i,j)+u_{t+1}(j)+b_{t+1}(j)].   (D9.7)

They give

    gamma_t(i) proportional to exp(a_t(i)+b_t(i)),
    rho_t(i,j) proportional to exp(
        a_t(i)+ell_t(i,j)+u_{t+1}(j)+b_{t+1}(j)
    ).                                                        (D9.8)

Every pair obeys both marginal constraints exactly:

    sum_j rho_t(i,j)=gamma_t(i),
    sum_i rho_t(i,j)=gamma_{t+1}(j).                          (D9.9)

Equations (D9.7--D9.8) are also the time-local recurrence factor rules. If
`lambda_L(i)` and `lambda_R(j)` are the two incoming categorical cavity
messages, the factor sends

    log m_to_out(j) = logsumexp_i[lambda_L(i)+ell_t(i,j)],
    log m_to_in(i)  = logsumexp_j[ell_t(i,j)+lambda_R(j)],     (D9.10)

and owns the factor-local belief

    rho_t(i,j) proportional to
        exp(lambda_L(i)+ell_t(i,j)+lambda_R(j)).              (D9.11)

On an acyclic categorical recurrence component, the fixed point of (D9.10)
is (D9.7), and (D9.11) is the globally consistent pair marginal in (D9.8).
On a categorical loop the same rules define ordinary Bethe pseudomarginals,
not one exact path belief. The structured-chain claim therefore requires an
acyclic recurrence component; a compiler or model validation surface must
establish that condition rather than infer exactness from convergence alone.

If every drive is fixed, `S_t=0` and `c_til=|mu_til|`. The JJ success and
failure scores become the exact log logistic probabilities, so
`ell_t(i,j)=log p(j|i,x_t)`. Equations (D9.6--D9.11) then are ordinary exact
sum-product smoothing. For uncertain drives they remain exact for the JJ
potential, while (D9.5) records the remaining approximation.

### D9.4 One pair belief for Gaussian messages and learning

For each transition, source, and stick define its pair-derived at-risk and
signed-success masses

    E_til = sum_{j>=l} rho_t(i,j),
    K_til = rho_t(i,l) - E_til/2.                             (D9.12)

The recurrence message to its Gaussian drive is

    Lambda_xt = sum_il E_til omega_bar_til R_il R_il^T,
    eta_xt    = sum_il (K_til - E_til omega_bar_til r_il) R_il. (D9.13)

For augmented feature moments `h_t=E[[x_t;1]]` and
`M_t=E[[x_t;1][x_t;1]^T]`, the coefficient-statistic increments are

    Delta eta_til    = K_til h_t,
    Delta Lambda_til = E_til omega_bar_til M_t.               (D9.14)

The same `rho_t` supplies (D9.12) to both equations. There is no product
`gamma_t(i) gamma_{t+1}(j)` fallback in messages, diagnostics, checkpoints,
or learning. Exact zero pair mass gives exact zero exposure and natural
statistics. If a source/stick has zero total exposure, its between-trial
Gaussian posterior retains the prior coordinate.

### D9.5 Entropy, counting numbers, and the BFE relationship

For any consistent positive-support chain marginals, the junction-tree
entropy identity is

    H[q_Z] = sum_t H[rho_t] - sum_{t=1}^{N-1} H[gamma_t].     (D9.15)

The pair regions have entropy counting number `+1`; each repeated interior
singleton separator has entropy counting number `-1`. In free-energy signs,
the recurrence part of (D9.4) is therefore

    F_rec^JJ
      = sum_t { -H[rho_t] - sum_ij rho_t(i,j) ell_t(i,j) }
        + sum_{t=1}^{N-1} H[gamma_t].                         (D9.16)

Equation (D9.16) is exactly the existing CFFG ledger shape once a recurrence
factor's node belief changes from the D8 singleton product to `rho_t`:

- each time-local recurrence factor contributes the braced pair-region term;
- each categorical edge shared by two adjacent pair regions contributes the
  ordinary `+H[gamma_t]` interior-edge correction;
- equality branches and external unary factors telescope through their normal
  node and edge terms, so no chain-specific correction is added;
- the factor's independent Gaussian-drive entropy remains `-H[q_t(x)]`, and
  the ordinary Gaussian edge correction removes its duplicate as before.

Thus time-local factor regions already realize the chain objective. A named
chain region would have to remove the same local node and internal-edge terms
before adding `-H[q_Z]`, creating a second counting-number owner with no
mathematical benefit on a tree.

At the stationary belief (D9.6), the complete categorical objective satisfies

    F_Z^JJ[q_Z^*] = -log Z_JJ.                                (D9.17)

With fixed drives this is the exact categorical-chain BFE and exact negative
log evidence for the held unary potentials. With uncertain drives it is the
exact BFE of the JJ factor potentials and, by (D9.5), an upper bound on the
corresponding exact-transition variational objective. Other approximations in
the full rSLDS, including Gaussian-mixture collapse, retain their separately
documented bound directions; (D9.17) does not combine them into a new global
evidence guarantee.

The old D8 node term is recovered when every pair factorizes as
`rho_t=gamma_t outer gamma_{t+1}`. Away from independence, replacing `rho_t`
by that product changes both the mutual-information part of the entropy and
the expected transition energy. Changing only the learning readout would
therefore not be stationary for either D8 or D9.

### D9.6 Ownership decision and GFE boundary

Two ownership candidates were evaluated:

1. **Selected: time-local hybrid sum-product recurrence factors.** The
   recurrence rule owns (D9.10--D9.14), its pair belief, and its node energy.
   Standard categorical edges own the separator corrections. This reuses the
   existing factor type, parameter blobs, slot addresses, equality behavior,
   serialization, and Bethe ledger. A scheduled forward/backward pass may
   fuse the local updates for `O(T K^2)` execution without changing ownership.
2. **Rejected: a named monolithic chain region.** It would own a duplicate
   path belief and entropy, require compiler topology fusion across equality
   branches, suppress the existing recurrence node and edge ledger terms, and
   invent new boundary serialization. On a tree it yields the same equations
   and no stronger consistency than candidate 1.

The selected design is ordinary BFE only at the recurrence owner. A model may
still contain supported GFE/P-substituted factors elsewhere; the recurrence
terms then remain ordinary bounded BFE contributions inside the mixed global
ledger. P-substitution on a recurrence factor or any of its roles has no D9
objective or message derivation and must keep failing at compile time. It must
not reuse (D9.16) under a GFE label. Supporting recurrence-owned
P-substitution would require a separate derivation of its substituted path
belief, boundary messages, and counting numbers.

### D9.7 Implementation change path and executable anchors

The **New factor or rule family** and **BFE or GFE objective** change paths in
`docs/ARCHITECTURE.md` apply conservatively even though the serialized factor
name stays `recurrence_link`:

- authority: `cffg.recurrence` owns pair-potential, sum-product, pair-belief,
  Gaussian-statistic, and node-energy algebra;
- compiler/arena: existing recurrence parameter packing and slot addresses
  remain, while acyclic categorical-component classification and any fused
  forward/backward schedule must agree with unfused execution;
- engine: host/JIT, synchronous/scheduled, single/`vmap`, support/status,
  `execution.synchronous._recurrence_sweep`/`make_sweep`,
  `schedule_program._batch_stage_fn`/`_scan_stage_fn`, and
  `ledger.make_belief_energy` are paired surfaces;
- beliefs/learning: `gaussian_node_stats`, a structured pair readout,
  `recurrence_weight_stats`, `Learnables`, and checkpoint consumers all use
  (D9.12), never reconstructed singleton products;
- IR/serialization: no new field or factor spelling is selected, but bundles,
  executable identities, and restored runtime states must reject pre-D9
  behavior where a checkpoint could otherwise claim the new semantics;
- GFE: ordinary coexistence is applicable; recurrence-owned P-substitution is
  an explicit compile-time rejection; arbitrary new GFE messages are N/A;
- model/consumer: `cffg.models.rslds`, fit checkpointing, experiment retention,
  and heterogeneous recovery diagnostics must preserve pair identity and
  cannot infer it later from singletons.

The independent NumPy anchors remain in
`tests/test_structured_recurrence.py`. The independently callable JAX rule
authority is anchored in `tests/test_structured_recurrence_rule.py`:

- `test_structured_messages_beliefs_and_free_energy_match_enumeration` checks
  (D9.6--D9.11) and (D9.17) for K=2 and K=3.
- `test_time_local_pair_regions_are_globally_consistent` checks the selected
  ownership boundary and both constraints in (D9.9).
- `test_pair_regions_and_edge_corrections_equal_chain_entropy_and_energy` and
  `test_path_entropy_matches_literal_enumeration` check (D9.15--D9.16).
- `test_pair_responsibilities_drive_all_recurrence_statistics` checks
  (D9.12--D9.14) and rejects singleton-product responsibilities.
- `tests/test_structured_recurrence_learning.py` checks the public pair,
  Gaussian message, and pooled coefficient statistics against the same
  independent K=2/K=3 consecutive-state authority.
- `test_uncertain_drive_retains_the_jj_bound_boundary` separates structured
  categorical exactness from the PG/JJ approximation.
- the remaining tests preserve literal log-zero support, normalize vacuous
  evidence, reject empty/non-finite support, derive float32 tolerance from the
  dtype, and run K=8/T=100 with `O(T K^2)` dynamic programming rather than
  path enumeration.
- `test_fixed_drive_rules_match_exact_chain_oracle` and
  `test_pair_node_and_separator_energy_equal_negative_log_normalizer` pin the
  callable-authority equations and energy ledger to the independent oracle.
- `test_pair_masses_and_gaussian_message_use_joint_responsibility` checks that
  the Gaussian message reads the pair directly, while the hostile-input,
  transform, and K=8 tests pin the public rule's status and scaling boundary.
- `tests/test_structured_recurrence_engine.py` applies the same identities to
  compiled flooding and mixed schedules. It checks compiler acyclicity,
  factor-local pairs, Gaussian writes, the pair/separator BFE ledger,
  fixed-drive `-log Z`, loop claim boundaries, and `O(T K^2)` batch storage.

## D11 — Pair-conditioned Gaussian recurrence regions (cff-iur0)

### D11.1 Plain English and the decision

**Decision: no new production coordinate is authorized.** The local
pair-conditioned Gaussian EC candidate below has sound stationary equations,
but fails a source-association counterexample at its ordinary boundaries.
cff-ocxl is rewritten as a hybrid-separator derivation gate before any
implementation. D10 remains the name of the retired historical whole-model
candidate; the equations below do not revive that dispatch path.

D9 remembers which regimes occurred together, but forgets which continuous
states went with those regime transitions. For example, two equally likely
source regimes can favor positive and negative positions respectively. Their
overall mean position is zero. Multiplying each source's responsibility by
that zero loses both learning signals. Learning which regime labels explain
observations does not recover the missing positions automatically.

The candidate region remembers a mean and covariance for each source/destination
pair. It sends their combined mean and covariance to ordinary Gaussian
neighbors. Those neighbors retain one Gaussian belief, while the recurrence
region retains its labeled mixture. The two beliefs agree on moments, not
on their probability densities. This distinction is an explicit constraint
choice, not an exact Gaussian representation of the mixture. It can remember
association induced by its own recurrence factor, but cannot receive
association that another factor inferred between source and position. That
remaining information loss is the reason for the negative decision.

Part I §5.4, Eq. (31), permits replacing marginal consistency by
sufficient-statistic consistency and obtains expectation propagation (EP).
We apply that construction to this recurrence region. The term
*expectation consistent* (EC) below names this moment constraint.
Sources: [Part I](https://biaslab.github.io/pdf/arxiv/2306.08014.pdf),
[Opper and Winther, 2005](https://www.jmlr.org/papers/volume6/opper05a/opper05a.pdf).
The recurrence-specific equations and minimality comparison below are our
derivation, not claims that those sources analyzed this recurrence rule.

Two consequences remain useful for the next derivation. A Gaussian **message** can have
negative precision; the beliefs and integrals used by the rule must remain
proper. Also, the complete EC objective has no general bound direction against
the true negative log evidence. The JJ bound retains its precise direction
against the same EC objective with literal logistic factors (D11.9).

### D11.2 What D9 removes; the factor-local candidate

Use D9's transition indexing, with `T` regimes, `T-1` drives, `K` regimes
per slice, dimension `d`, and fixed installed `theta_il=[R_il;r_il]`.
Let `h=[x;1]`, `b_jl=1(j>=l)`, and `k_jl=1(j=l)-b_jl/2`, for
`l=0,...,K-2`. The learning coordinates require

    A_til = sum_j k_jl E[1(z_t=i,z_{t+1}=j) h_t],
    B_til = omega_til sum_j b_jl E[1(z_t=i,z_{t+1}=j) h_t h_t^T]. (D11.1)

D9 replaces the expectations by `rho_tij E_qG[h_t]` and
`rho_tij E_qG[h_t h_t^T]`. It sets both the indicator/feature covariance
and the indicator/second-moment covariance to zero. Preserving `rho` alone
does not restore either covariance. D11 changes the auxiliary as well as
the learning statistic; using its moments with D9's unconditional auxiliary
would not solve the declared coordinate.

Consider one region per recurrence factor:

    b_t(i,j,x) = rho_tij N(x; m_tij, S_tij),                 (D11.2)
    rho >= 0, sum_ij rho = 1, S_ij positive definite on active pairs.

Retain `rho`, `m`, `S`, `h_ij=[m_ij;1]`, and
`M_ij=[[S_ij+m_ij m_ij^T,m_ij],[m_ij^T,1]]`. The last two are derived,
not independent coordinates. All required cross-moments are `rho h` and
`rho M`. Retain categorical edge beliefs `gamma_L=sum_j rho`,
`gamma_R=sum_i rho`, and Gaussian edge belief `q_x=N(mu,V)`, constrained by

    mu = sum_ij rho_ij m_ij,
    V + mu mu^T = sum_ij rho_ij (S_ij+m_ij m_ij^T).          (D11.3)

No continuous cross-time covariance is stored in this region. An external
Gaussian dynamics factor retains its own joint Gaussian covariance under
its own node and edge ownership. There is no global `q(Z,X)` asserted by
(D11.2--3).

The auxiliary coordinates are one `xi_il=c_il^2>=0` per source/stick,
shared across at-risk destinations. This is a deliberate tying constraint
on the JJ bound. No random coefficient posterior or extra independent PG
entropy is included: coefficients are installed point values and the PG
coordinate is eliminated into the bound, as in D9.

| Candidate | Decision |
| --- | --- |
| D9 pair times one unconditional Gaussian | Cannot represent either covariance in D11.1. |
| One Gaussian per source, with `q(x\|i,j)=q(x\|i)` | Cannot distinguish success/failure positions even when the source is clamped. |
| Pair-conditioned Gaussian triplet | Smallest recurrence-factor scope with unrestricted local conditional moments, but rejected as a sufficient source-learning repair by D11.15. |
| Per-destination auxiliaries `c_ijl` | Can tighten JJ, but add an `O(K^3)` coordinate inventory without retaining another required cross-moment. Deferred. |
| Hybrid separator `(z_t,x_t)` between grouped/overlapping regions | Necessary to communicate source-conditioned moments across the counterexample boundary, unless the coupled factors share one owner. Full construction deferred to cff-ocxl. |
| Whole-trajectory mixture / dense continuous trajectory | Not justified: a hybrid separator is a smaller candidate to evaluate first; path enumeration/dense covariance violates the required scaling. |

This is minimality among those stated region/conditional-Gaussian candidates,
not a proof of optimal recovery or a comparison against every possible
approximation or an accepted composable trajectory approximation. Keeping only moment numbers without a density does not define
the required region entropy.

### D11.3 One objective, counting numbers, and the bound

For `psi_il(x)=R_il^T x+r_il`, put

    w_il = tanh(c_il/2)/(2 c_il), with w(0)=1/4,
    L_il(x) = log(2 cosh(c_il/2)) + w_il (psi_il(x)^2-c_il^2)/2,
    log f_t^JJ(i,j,x) = sum_l [k_jl psi_il(x) - b_jl L_il(x)]
                     = a_ij + h_ij^nat x - x^T P_ij x/2.   (D11.4)

Here `h^nat` is a row/vector natural coefficient, distinct from augmented
feature `h`. Explicitly,

    P_ij = sum_l b_jl w_il R_il R_il^T,
    h_ij^nat = sum_l (k_jl-b_jl w_il r_il) R_il,
    a_ij = sum_l { k_jl r_il - b_jl [log(2 cosh(c_il/2))
                                  + w_il (r_il^2-c_il^2)/2] }. (D11.5)

Every `c>=0` gives a pointwise lower bound on the literal log factor.
All constants in (D11.5) belong in the node energy. With
`G(S)=d(1+log(2 pi))/2+logdet(S)/2`, the recurrence node owns

    H(b_t) = H(rho_t) + sum_ij rho_tij G(S_tij),
    F_t = -H(b_t) - sum_ij rho_tij [a_ij + h_ij^nat m_ij
                         - tr(P_ij(S_ij+m_ij m_ij^T))/2].   (D11.6)

For a factor graph after equality expansion, or its equivalent variable-node
representation with variable degree `d_v`, the **single** objective is

    F_EC^JJ = sum_f { -H(b_f) - E_bf[log f_f^JJ] }
                           + sum_v (d_v-1) H(q_v).         (D11.7)

Only recurrence factors use the JJ replacement. Other declared node
objectives retain their own factors/constraints. Region entropy counting
numbers are `+1`; variable-separator entropy counting numbers are `1-d_v`.
Their free-energy signs are respectively minus and plus. A Forney internal
edge has `d_v=2`; a dangling edge has `d_v=1`. Normal categorical equality
expansion telescopes to these counts. Gaussian equality expansion must carry
the same moment constraints, rather than assert mixture-density equality.
For a categorical recurrence chain the interior correction is `+H(gamma_t)`;
each recurrence drive also gets the Gaussian corrections dictated by its
actual incidence. There is no second trajectory entropy owner.

Minimize (D11.7) subject to normalization, categorical marginal consistency,
and the Gaussian first/second-moment constraints (D11.3) at each incidence.
Other included regions must have their own compatible stationary rules.
The entropy of the Gaussian edge is exact for `q_v`; it is not substituted
for the mixture entropy in (D11.6).

For local solving with categorical cavities `lambda_L,lambda_R` and Gaussian
cavity `log m_c(x)=eta_c^T x-x^T J_c x/2`, use

    F_local = F_t - E_b[lambda_L(i)+lambda_R(j)+log m_c(x)]. (D11.8)

This is the complete cavity-inclusive local objective. It is **not** an
additional graph ledger term: remove cavity expectations to recover (D11.6).
Canonical Gaussian cavities omit an arbitrary log scale. A known normalized
prior's scale must be counted once when reporting its evidence; the oracle
uses explicitly stated, unnormalized canonical potentials on both sides.

At any identical feasible region/edge beliefs and held auxiliaries,

    F_EC^JJ - F_EC^literal
       = sum_t E_bt[log f_t - log f_t^JJ] >= 0.             (D11.9)

The inequality also holds between infima over the same feasible set. Neither
EC value has a general bound against true `-log Z`: moment consistency does
not establish a globally consistent joint density. In the isolated local
problem, however, `F_local = KL(b || normalized tilted f_JJ)-log Z_JJ`.
Its fixed-c minimum is exactly `-log Z_JJ >= -log Z_literal`. The independent-
drive categorical chain below also has a genuine tree joint and this stronger
evidence statement. Do not extend that special case to coupled Gaussian
dynamics or arbitrary loops. No GFE/P-substitution is derived here.

### D11.4 Every coordinate and boundary equation

For held cavities and auxiliaries, define

    J_ij = J_c + P_ij, eta_ij = eta_c + h_ij^nat,
    S_ij = J_ij^-1, m_ij = S_ij eta_ij,
    log I_ij = a_ij + d log(2 pi)/2 - logdet(J_ij)/2
                                         + eta_ij^T m_ij/2,
    log rho_ij = lambda_L(i)+lambda_R(j)+log I_ij-log Z,
    log Z = logsumexp_ij[lambda_L(i)+lambda_R(j)+log I_ij]. (D11.10)

Each active `J_ij` must be positive definite. These are the unique
fixed-cavity, fixed-c stationary Gaussian and simplex coordinates. The
auxiliary stationarity condition is

    e_il = sum_j b_jl rho_ij,
    xi_il = sum_j b_jl rho_ij theta_il^T M_ij theta_il / e_il,
    c_il = sqrt(xi_il),                                    (D11.11)

on positive exposure. Zero exposure gives exact zero learning increments;
choose `xi=0` to fix the otherwise unidentifiable auxiliary. Use
`xi - conditional E[psi^2]` as the residual. Differentiating in `c` alone
creates a spurious zero at `c=0`: the derivative in `xi` is
`(e_il/2) (dw/dxi) (conditional E[psi^2]-xi)`, with
`dw/dxi|0=-1/48`. At the nonnegative boundary `xi=0` stationarity requires
zero squared-logit moment. This handles the KKT condition as well as positive
auxiliaries.

All outgoing messages are

    log m_to_L(i) = logsumexp_j[lambda_R(j)+log I_ij] + C_L,
    log m_to_R(j) = logsumexp_i[lambda_L(i)+log I_ij] + C_R,
    J_to_x = V^-1-J_c, eta_to_x = V^-1 mu-eta_c,            (D11.12)

using (D11.3). Constants `C_L,C_R` normalize on the active categorical face.
These categorical formulas use the held optimized auxiliary; its dependence
on cavities is not differentiated again (stationarity eliminates that term).
Gaussian natural messages omit their log scale. Incoming cavities are sums
of other incident outgoing natural/log messages, exactly as for ordinary
factor boundaries. An attached likelihood changes these sums without changing
the chosen region. A quotient precision can be negative and must not be
clamped: with unit Gaussian cavity, equal source weights, observed success,
and logits `4x-4,-4x-4`, the converged pair means are approximately
`+/-1.25954`, their variances `0.25954`, and total variance `1.84599`.
The required outgoing precision is approximately `-0.45828`.

For completeness, the graph stationary equations can be expressed without a
hidden internal coordinate. Let each directed message have natural coordinate
`theta_fv`, let `chi_fv=sum_{g!=f} theta_gv`, and let
`q_v` have coordinate `sum_f theta_fv`. Form (D11.10) from `chi` at recurrence
nodes and the declared tilted beliefs at other compatible nodes. Neighbors
with additional internal constraints must also supply their internal
stationarity equations; this inventory assumes unrestricted tilted beliefs
for those neighbors. The residual
has, at **each** factor/variable incidence,

    R_fv = E_bf[phi_v] - E_qv[phi_v],
    R_il = xi_il - sum_j b_jl rho_ij theta_il^T M_ij theta_il/e_il, (D11.13)

where categorical `phi` drops one active indicator and Gaussian `phi` contains
`x` and the independent entries of `xx^T`. On zero exposure replace the
second residual by `xi_il`. Normalize/drop one categorical log coordinate
per message to remove its additive gauge. Setting off-support entries to log
zero is a fixed feasible-face restriction, not an additive gauge; all
stationarity claims are conditional on that face. Gaussian symmetric natural
coordinates have no gauge after discarding the log scale. Absent pairs have
no mean/covariance coordinates. There is no regime-label gauge with fixed
installed source-specific coefficients. Inactive auxiliaries are the only
additional unidentifiable coordinates and the zero convention fixes them.

To see completeness, introduce incidence multipliers for the constraints in
(D11.7). Variation in `b_f` gives `b_f proportional to f_f^JJ exp(sum chi_fv phi_v)`;
variation in `q_v` gives the exponential-family edge with natural coordinate
`sum_f chi_fv/(d_v-1)` when `d_v>1`. With the message parameterization above
this is exactly `sum_f theta_fv`. At degree one the cavity is vacuous and
the sole site's moment equation sets `q_v`. Variation in `xi` gives
(D11.11). Thus (D11.13), positivity, and the support/normalization constraints
are the full gauge-reduced stationarity system. Equation (D11.12) is its
ordinary message fixed-point form.

Alternating (D11.10) and (D11.11) performs exact minimizations of (D11.8);
it needs no Newton globalization claim. Require both its finite FE change
and auxiliary residual to meet tolerance; return `budget_exhausted` when
the declared budget ends. At graph level this local descent is not a
convergence proof. A future implementation would need a damped/backtracked solve of the scaled
residual (D11.13), checking integrability and finite FE at proposed iterates.
The residual norm is a solver merit function, never free energy. Graph
convergence requires a small residual and stable finite (D11.7), not merely
small parameter changes. A non-finite objective or residual is divergence.

The existing D3 switching-Gaussian rule is **not** automatically a compatible
neighbor. Its outgoing mixture is collapsed before the receiving Gaussian
cavity is included; its node energy uses the full tilted labeled mixture.
These operations generally leave a nonzero moment-consistency residual.
For example, a prior mixture `0.5 N(-2,1)+0.5 N(2,1)` facing `N(0,1)` gives
edge variance `5/6` under collapse-first messaging. The full tilted region
has equal components `N(-1,1/2),N(1,1/2)` and variance `3/2`.

The needed companion keeps D3.2's **same factor scope** and full tilted
blocks, `b(s,y,x)=rho_s N([y;x];m_s,S_s)`. Its selector output is still the
integrated Gaussian log mass without the selector cavity. For each Gaussian
role `v` extract that role's block and set

    mu_v = sum_s rho_s m_sv,
    V_v = sum_s rho_s [S_svv+(m_sv-mu_v)(m_sv-mu_v)^T],
    J_to_v = V_v^-1-J_cavity_v,
    eta_to_v = V_v^-1 mu_v-eta_cavity_v.                    (D11.14)

All role cavities participate in `rho_s,m_s,S_s`. There is no JJ auxiliary
at this companion. D3.2 already gives its factor precision, linear term,
constant, selector integral, and exact labeled node entropy/energy. Together
with (D11.14) and ordinary edge corrections these are its complete stationary
coordinates under (D11.7). The example's outgoing precision is `-1/3`.
Cost is `O(K(d_in+d_out)^3)` per node and storage
`O(K(d_in+d_out)^2)`. cff-ulbz tracks this distinct mixture boundary issue,
conditional on the region design from cff-ocxl. It does not change existing
D3 behavior and does not solve the source-association obstruction below.

**Decisive boundary falsifier.** Consider the source-dependent prior
`p(i)=1/2, p(x|i)=N(a_i,1)`, with `a=(2,-2)`, and an observed destination
success under `R=r=0`. Recurrence success is exactly `1/2`; JJ at `c=0` is
exact. Exhaustive pair enumeration and independent quadrature give

    rho_i0 = 1/2, E[x]=0, E[x^2]=5,
    E[1(i=0,j=0)x]=1, E[1(i=1,j=0)x]=-1,
    Delta eta_weight = (1/2,-1/2).                         (D11.15)

Swap the two prior means. Both ordinary singleton boundaries stay identical:
uniform source and Gaussian moments `(0,5)`. The required source-conditioned
first moments and weight updates change sign. D11.10 receives identical
inputs for both models and returns all conditional means zero. Its local
residual is zero and its JJ bound is exact; neither fact detects this lost
information. This is not a numerical-tolerance or approximation-bound issue.

Consequently **no factor-local function of those separate singleton cavities
can return both models' correct source-conditioned moments**. Allowing the
recurrence region to hold such moments internally is insufficient. A
companion EC mixture rule fixes its own moment projection, but the two
regions still share only separate regime and continuous moments; they do not
constrain `E[1_i x]` to agree. Gaussian source-dependent variances produce the
analogous second-moment obstruction.

The next candidate must retain a joint hybrid separator over `(z_t,x_t)`,
including `gamma_i`, `E[1_i x]`, and `E[1_i xx^T]`, or place the factors that
infer and consume those statistics inside one owner with equivalent internal
constraints. Ordinary Gaussian/categorical external ports can remain only
where they do not cut that required association. The full entropy, messages,
gauge-reduced residual, and complexity of that larger construction are **not
established here**. This is the explicit negative branch of cff-iur0's
acceptance criterion 11, rather than authorization based on local exactness.

### D11.5 Cost, hostile inputs, and reductions

For one region, prefix accumulation of (D11.5) costs `O(K^2 d^2)`, its
`K^2` dense factorizations/solves cost `O(K^2 d^3)`, and reverse cumulative
pair moments compute (D11.11) and learning statistics in `O(K^2 d^2)`.
There is no `K x K x (K-1)` stick tensor. Across `T-1` regions,
persistent region/message/auxiliary storage is `O(T K^2 d^2)`; streamed
transient storage is `O(K^2 d^2)` (batching all times uses another
`O(T K^2 d^2)`). Parameters take `O(K^2 d)` when shared across time.
Objective and residual evaluation are linear in `T` with these polynomial
local costs. A declared budget of `I` local updates and `J` graph residual
evaluations costs `O(J I T K^2 d^3)`, plus the stated costs of external
regions. The experiment is NumPy; it makes no production JIT claim.

These are bounded-work costs, not a claim that convergence takes constant
`I,J` as horizon grows. Flooding a chain may itself require a horizon-dependent
number of sweeps. Production must publish its budgets/status and avoid a
dense numerical Jacobian: directional derivatives or local blocks preserve
linear storage; a dense global Newton solve would violate this contract.
No complete regime paths or dense continuous trajectory covariance are
materialized by this local candidate. Only the tiny oracle may do so.

| Hostile input | Required behavior |
| --- | --- |
| Literal log-zero regime support | Work on the active face, retain exact zero masses/statistics, and never take `-inf-(-inf)`. Outgoing categorical coordinates outside the face are fixed to log zero. |
| A previously impossible regime becomes possible | Invalidate affected messages and reinitialize support/auxiliaries; inactive auxiliary values do not define a unique counterfactual message. No silent support revival from cached values. |
| Empty supported component | Error; never normalize an all-zero region. |
| Vacuous or improper Gaussian cavity | Accept only if every active **bounded tilt** is positive definite and the projected edge belief is proper. A vacuous cavity with an unconstrained direction fails. This local integrability claim is for JJ, not proof that the literal logistic integral is finite. |
| Signed Gaussian output | Preserve it. Validate aggregate beliefs and the next tilted integrals; a consumer requiring positive site precision is incompatible and must reject the composition. |
| Float32 / unresolved precision | Reject eigenvalues at or below `32 d eps * max(abs(eigenvalues))`; no ridge or absolute floor. This is a relative resolution check, not a repair. |
| Small `c`, roundoff in a squared moment | Use `w=1/4-c^2/48` below `sqrt(eps)`; clip only negative roundoff bounded by `32 eps` times the sum of absolute quadratic terms. Larger negatives fail. |
| Non-finite coordinates/objective/residual | Error or explicit `diverged`, never convergence or a vacuous-message substitute. |
| Long horizon / larger state | The executable case uses `T=100,K=8` (50 times the smallest horizon), plus a separate `d=10` local case in both dtypes. |

With a fixed drive, condition on that value rather than inserting a singular
Gaussian density into the entropy formula. Setting `c_il=abs(psi_il(x))`
makes JJ exact, and categorical messages/statistics reduce to D9. With
`R_il=0`, the pair conditionals equal the Gaussian cavity, the Gaussian output
is zero, and the local rule equals D9 even with uncertain continuous states.
That is not global source-learning exactness when another factor couples
source and drive, as (D11.15) shows. **Identical
source rows with nonzero `R` are not a D9 reduction**: destination/drive
dependence can remain. Source relabeling/invariance must still hold there.

### D11.6 Independent executable anchors and implementation handoff

`tests/regime_trajectory_reference.py` imports no CFFG code. It enumerates all
discrete paths for `K=2,d=1,2<=T<=6`, integrates fixed-JJ paths by independent
dense Gaussian completion, and separately uses adaptive scalar quadrature for
literal logistic and JJ node integrals, moments, and trial-belief objectives.
The reference uses float64 arithmetic even when checking a float32 candidate.
Comparison budgets are declared before evaluating the candidate:
`256 n eps(dtype)` absolute and relative tolerance for `n` accumulated terms;
central-difference gradient tolerance is `2048 eps(float64)^(2/3)`, with
step `eps(float64)^(1/3)`. Quadrature requests absolute and relative error
`2e-11`; the Gaussian-JJ analytic enumeration supplies an independent check
below that requested quadrature budget. These tolerances are comparison
budgets, not numeric floors in the rule.

`cffg.experiments.regime_pair` is an unregistered executable derivation.
`tests/test_regime_pair_derivation.py` anchors:

- `test_all_boundary_messages_moments_and_local_energy_match_quadrature`:
  all three messages, both weighted moments, full (D11.8), and `-log Z_JJ`.
- `test_literal_logistic_reference_exposes_lost_d9_and_source_only_moments`:
  nonzero indicator/drive covariance and destination-conditioned means,
  measured JJ approximation error, and the local bound directions.
- `test_drive_independent_reduction_is_d9_exact` and
  `test_fixed_drive_and_multistick_learning_contract`: the genuine D9
  reductions and augmented learning statistics, including multiple sticks.
- `test_complete_chain_region_objective_and_moments_match_path_enumeration`:
  `T=5`, independent Gaussian drives, full node/chain-separator counting,
  pair moments, and exact bounded-path normalization.
- `test_complete_objective_gradient_and_stationary_auxiliary_match_quadrature`:
  gauge-reduced probability, Gaussian mean/variance, and auxiliary coordinates,
  both at stationarity and at a nonstationary perturbation.
- The remaining named tests pin the source-homogeneity counterexample,
  signed output, literal support, invalid/vacuous cavities, separate budget
  status, float32, and the `T=100,K=8,d=10` inventory above.
- `test_existing_mixture_collapse_requires_a_distinct_ec_binding` pins the
  D3/EC second-moment mismatch and D11.14's signed Gaussian quotient by
  independent adaptive quadrature.
- `test_separate_boundaries_erase_external_source_association` pins D11.15
  in both dtypes: the exact source moments are opposite while all available
  singleton cavities are equal. This is a passing test of a rejected candidate,
  not a production recovery success.
- `test_separate_boundaries_also_erase_source_conditioned_second_moments`
  repeats the obstruction with swapped variances and the precision statistic.

**Implementation is not authorized by this result.** cff-ocxl now derives
the smallest hybrid separator/grouping that passes D11.15 and provides a
complete objective and ordinary exterior boundary contract. It must decide
the grouping from serialized local semantics, never a whole-rSLDS classifier.
Its positive outcome must create a separate bounded implementation ticket;
its negative outcome must leave the mathematical blocker explicit. cff-ulbz
tracks the independently discovered D3/EC projection issue and remains
conditional on that decision. cff-x0if cannot qualify source recovery before
both mathematical boundaries and their implementation dependencies are met.

The local candidate meets the requested local equation, objective, oracle,
hostile-input, and bounded-cost checks. It does **not** meet the requested
composable source-association construction; no claim is made that the larger
candidate satisfies criteria 4–8. The negative decision and rewritten
downstream gate are the deliverable. Production selection, engine paths,
public factors, readouts, and checkpoints remain D9 in this ticket.

## D12 — Hybrid regime/state separators (cff-ocxl)

### D12.1 Decision and plain-English companion

**Positive mathematical decision: `hybrid-regime-ec-v1`.** This names the
approximation below, not a shipped executable or checkpoint version. Production
integration requires the separate implementation tickets recorded in cff-ocxl.
D9 remains the public runtime. No source-recovery result is claimed.

A boundary now carries a probability, mean, and covariance **for each regime**.
The switched priors in D11.15 consequently send different boundaries: the two
sources keep their positive and negative positions instead of sharing a zero
mean. Recurrence learning uses those positions with the inferred source and
next-regime pair. The variance twins also retain their different second moments.

This fixes the identified missing association. It still merges different
histories that end in the same regime into one conditional Gaussian. Those
histories can matter to a later observation or learning update. D12.7 gives a
counterexample with exact JJ factors and zero stationarity residual where the
remaining learning error changes sign. The accepted contract is an explicit
expectation-consistent (EC) approximation, not exact temporal inference.

The sufficient-statistic EC construction has the same source basis as D11:
[Part I §5.4](https://biaslab.github.io/pdf/arxiv/2306.08014.pdf) and
[Opper and Winther (2005)](https://www.jmlr.org/papers/volume6/opper05a/opper05a.pdf).
The scopes, elimination identity, adapters, and counterexamples here are our
derivations. Existing D3 collapse-first outputs do not implement these equations.

### D12.2 Smallest scopes, coordinates, and local integration

Let `Y_t=(z_t,x_t)`, `z_t` have K states, and `x_t` have dimension d.
Initially restrict the dynamics to the destination-selected affine channel
`D_t(j,x,y)=N(y;A_tj x+b_tj,Q_tj)` with positive definite noise.
The smallest scopes among the D11 candidates that preserve the required
association form an alternating cluster chain:

    Y_t=(i,x) -- R_t(i,j,x) -- H_t=(j,x)
                                 -- D_t(j,x,y) -- Y_{t+1}=(j,y).

The duplicated x or j at a region's ports is one internal variable. Region
entropy uses the reduced coordinates, not the entropy of continuous copies
with a Dirac equality density. This cluster chain has running intersection.
A construction that attaches separate recurrence and dynamics regions only
to both endpoint Y separators instead introduces a four-cycle and is a
different objective. Singleton categorical/Gaussian ports fail D11.15.

`R` retains `rho_ij N(x;m_ij,S_ij)`, `D` retains `pi_j N([x;y];m_j,S_j)`,
and both H and Y retain `pi_i N(x;mu_i,V_i)`. At every hybrid incidence match
`1_i`, `1_i x`, and the independent symmetric entries of `1_i xx^T`.
Conditional covariance, not just raw second moment, must be positive definite.
All beliefs normalize on their declared active support. There is no independent
unconditional Gaussian trajectory belief. Source/destination pair probabilities,
weighted first/second source moments, and conditional cross-time covariance
are retained; all other readouts are derived from these beliefs.

For evaluation, analytically eliminate D and H to obtain a grouped region

    b_t(i,j,u)=rho_tij N(u;m_tij,S_tij), u=[x;y].             (D12.1)

With D11.5 coefficients `(a,h,P)` and `W_j=Q_j^-1`, its log potential is
`kappa_ij+g_ij^T u-u^T B_ij u/2`, where

    B_ij = [[P_ij+A_j^T W_j A_j, -A_j^T W_j],
            [-W_j A_j,           W_j       ]],
    g_ij = [h_ij-A_j^T W_j b_j; W_j b_j],
    kappa_ij = a_ij-(b_j^T W_j b_j+logdet Q_j+d log(2 pi))/2. (D12.2)

Every Gaussian normalizing constant contributes to label masses and energy.
Given hybrid cavities `(a_Li,eta_Li,J_Li)` and `(a_Rj,eta_Rj,J_Rj)`, add their
block-diagonal precisions and concatenated linear terms to B and g. Call the
result J and eta. Each active block has `S=J^-1`, `m=S eta`, and log mass

    kappa_ij+a_Li+a_Rj+d log(2 pi)-logdet J_ij/2+eta_ij^T m_ij/2.

Normalize over active pairs using logsumexp. This is exact Gaussian integration
for fixed cavities and fixed JJ auxiliaries. It enumerates pairs, never paths.

Why elimination adds no approximation here: for a held right hybrid cavity,

    C_j=(W_j+J_Rj)^-1, L_j=C_j W_j A_j,
    d_j=C_j(W_j b_j+eta_Rj),
    b(y|x,i,j)=N(y;L_j x+d_j,C_j).

This conditional is independent of i. Projecting the x mixture conditional on j
preserves all joint moments through that affine conditional and hence preserves
the quadratic dynamics energy. On the resulting feasible lifted beliefs,

    H(b_D)-H(q_H)=sum_j pi_j G(C_j)=H(b_group)-H(b_R),
    F_R+F_D+H(q_H)=F_group.                                 (D12.3)

The stationary recurrence belief, auxiliary, learning moments, endpoint
messages, and objective agree. The grouped experiment therefore evaluates the
smaller alternating scopes by elimination. This argument requires the stated
destination-selected affine channel; a source- or pair-selected channel needs
its own scope declaration/derivation and cannot reuse this identity silently.
Larger trajectory mixtures or dense covariance are unnecessary for the declared
moments. This is minimality within the compared conditional-Gaussian scopes,
not a theorem that this family is optimal among every possible approximation.

### D12.3 One constrained objective and its bound direction

For hybrid unary canonical potentials `s_t(i,x)` counted once, and `d_t`
incident transition regions, the grouped objective is

    F_EC^JJ = sum_t[-H(b_t)-E_bt log(f_t^JJ D_t)]
             +sum_t(d_t-1)H(q_t)-sum_t E_qt log s_t.        (D12.4)

`H(b)=H(rho)+sum rho G(S)` and `H(q)=H(pi)+sum pi G(V)` use the
**labeled** entropy; `G` is D11's Gaussian entropy. Region counting numbers are
+1; separator counting numbers are `1-d_t`. An interior chain separator adds
`+H(q_t)`, and an endpoint adds none. No separate z or x edge correction is
added for those same incidences. Unary-site entropy cancels its own additional
separator incidence, leaving the expectation shown. D12.3 establishes the
identical alternating-region ledger. Adapters below are extra named regions
with their own ports and counts, not unrecorded entropy corrections.

At identical feasible beliefs and auxiliaries,

    F_EC^JJ-F_EC^literal=sum_t E_bt[log f_t-log f_t^JJ]>=0.   (D12.5)

This also compares infima over the same feasible set. Neither EC objective
has a general bound against true negative log evidence. One isolated grouped
region has the stronger local identity `F=-log Z_JJ` at its tilted optimum,
and `-log Z_JJ>=-log Z_literal`. Local JJ exactness does not extend that statement
to a temporal graph with projected separators.

### D12.4 Stationarity, gauges, and learning

Write a hybrid message as `a_i+eta_i^T x-x^T J_i x/2`. The natural coordinates
of its normalized projected belief are

    J_i=V_i^-1, eta_i=J_i mu_i,
    a_i=log pi_i-logdet(V_i)/2-d log(2 pi)/2-mu_i^T J_i mu_i/2. (D12.6)

Only a **common** additive shift of a is gauge. Dropping different Gaussian
normalizers per regime changes the probabilities. Fix one active a coordinate
per directed message to zero. Symmetric precision uses its independent entries;
there is no extra Gaussian gauge. Fixed installed parameters give no regime-label
gauge. Absent labels have no Gaussian coordinates, and no residual divides by
their zero mass.

For region f and separator v, let `theta_fv` be the outgoing natural message,
`chi_fv=s_v+sum_{g!=f}theta_gv`, and `nat(q_v)=s_v+sum_g theta_gv`.
The complete fixed-auxiliary stationarity equations are

    R_fv=E_bf phi_v-E_qv phi_v=0,
    theta_fv=nat(Proj_v b_f)-chi_fv,                        (D12.7)

where `phi=(1_i,1_i x,1_i vech(xx^T))`, dropping one active indicator for
normalization. Projection includes the covariance **between** pair means at
each fixed endpoint label. Scale conditional moment residuals as well as label
masses; a tiny active label must not hide an unconverged conditional covariance.
The complete natural quotient has the same zero set on proper, fixed support;
the experiment measures that quotient residual with relative coordinate scaling.
Individual message/cavity precisions may be signed. They are never clamped.

There is one tied auxiliary `xi_til=c_til²>=0` for each source/stick. Using the
source x-block of D12.1 and augmented feature `h=[x;1]`, add

    e_til=sum_j b_jl rho_tij,
    R_xi=xi_til-sum_j b_jl rho_tij theta_il^T M_tij theta_il/e_til. (D12.8)

Here `b_jl=1(j>=l)` and `M_tij=E[hh^T|i,j]`. Zero exposure fixes xi to zero
and gives zero learning increments. At xi=0 the derivative/KKT condition is
D11.11: `dF/dxi=(e/2)(dw/dxi)(E[psi²]-xi)`, with `dw/dxi=-1/48`.
A zero derivative with respect to c alone does not certify stationarity.
Learning uses D11.1 with these same pair-conditioned M and first moments.
It never multiplies rho by an unconditional state moment. Reusing D9's
unconditional auxiliary with the new moments changes the meaning again.

Varying normalized regional beliefs in the constrained Lagrangian gives the
tilted densities in D12.2; varying separators gives the message sums above;
varying xi gives D12.8. These, positivity, support, and normalization are the
full stationarity system. No independent component belief may become a second
production state authority.

For fixed auxiliaries, the dual diagnostic on a chain is

    Phi=-sum_t log Z_bt+sum_interior log Z_qt.              (D12.9)

Its derivative in an internal directed natural coordinate is the separator
canonical-statistic moment minus the opposite incident region's moment. For
the stored precision J, a diagonal derivative is -1/2 times the xx moment
difference; an independently varied symmetric off-diagonal has factor -1.
At stationarity Phi equals
D12.4. Away from consistency the separately evaluated primal expression is not
a feasible variational objective. A residual or a dual slope is never relabeled
free energy. The executable solve is a bounded fixed-JJ experiment: it uses
backtracking on the quotient residual, checks properness, and certifies both
finite residual and stable finite energy. It does not claim a completed joint
xi/message optimizer. D12.8 supplies that optimizer's required residual.

### D12.5 Ordinary exterior and the D3 companion

Fixed categorical or Gaussian evidence broadcasts into the hybrid unary site.
An ordinary live neighbor instead connects through an explicit identity adapter
from `Y=(i,x)` to an ordinary **copy** `u=x` or `v=i`. The adapter uses reduced
belief `a(i,x)` on the equality support, owns zero factor energy and `-H(a)`,
and matches hybrid moments at Y and ordinary moments at the copy. It never
computes differential entropy of a delta distribution.

For a Gaussian port the tilt is `a(i,x) proportional to m_Y(i,x)m_u(x)`.
Its hybrid output is the Gaussian cavity broadcast across regimes. Its ordinary
output is `nat(Proj_G a)-nat(m_u)`, projecting the full tilt before dividing.
The categorical adapter similarly sends `log sum_x a(i,x)-log m_v(i)` and
broadcasts its categorical cavity into the hybrid output. Both are closed
stationary equations under D12.4's generic region/port counting.

With n hybrid neighbors and m ordinary neighbors, the adapter adds one
incidence at each port: its `-H(a)` cancels the extra `+H(q_Y)` at consistency,
leaving `(n-1)H(q_Y)+m H(q_u)` before the ordinary neighbors' own terms.
This explicit accounting prevents double-counting nested z, x, and Y entropy.
A mixture `N(+/-2,1)` with a unit Gaussian cavity has tilted variance 3/2;
its required Gaussian quotient precision is -1/3, not D3's collapsed result.

Ordinary linear-Gaussian and categorical factors can use these ordinary ports
with their stationary rules. An exterior mixture requires the full tilted
D11.14 EC binding tracked by cff-ulbz. Grouped internal switching dynamics
eliminates that internal D3 port, but does not remove the need for the companion
at exterior mixture ports. A factor that supplies association between the same
regime and state must enter through a hybrid port or be explicitly grouped;
splitting both its legs into singleton adapters repeats D11.15. Such a cut is
outside the accepted construction and must fail with the named boundary.
General nonconjugate neighbors need their own stationary tilted belief rule.
GFE/P-substitution, nonlinear channels, and unstated constraint combinations
are not covered by this derivation.

### D12.6 Numerical and complexity contract

For T slices, a grouped evaluation costs `O(T K² d³)` and stores
`O(T K² d²)` region blocks plus `O(T K d²)` separators/messages and
`O(T K²)` auxiliaries. Recurrence prefixes avoid a K³ stick tensor. The
alternating representation uses `K²` d-dimensional and K 2d-dimensional
blocks per transition; D12.3 permits either evaluator. One isolated evaluation
needs `O(K² d²)` transient memory; evaluating/storing a whole residual uses
`O(T K² d²)`. No T-by-T continuous covariance or exponential path mixture is
part of the candidate. Adapter cost is polynomial and adds linearly in its
explicit number of incidences.

For I global iterations, B line-search trials, L local auxiliary iterations,
and M matrix-free linear iterations, explicitly budget
`O(I B L (1+M) T K² d³)` work. This is a budget expression, not a
horizon-independent convergence theorem. A forward/adjoint directional
linearization visits local blocks with the same asymptotic work; an adjoint
tape stores local blocks linearly in T. A restarted Krylov solver with restart
r adds `O(r T K d²)` vector storage and at most `O(M r T K d²)` orthogonalization
work per solve. Dense global Jacobians, dense trajectory covariance, and
unbounded differentiation through optimization iterations are excluded.
Finite-difference checks in the tiny oracle do not authorize a dense runtime
Jacobian. The fixed-JJ experiment has L=1, M=0; its forward initialization
requires proper successive tilted blocks and is not a general feasible-start
algorithm. Production must implement the declared budget/status contract.

| Input | Required behavior before numerical work |
| --- | --- |
| Literal log-zero labels | Restrict the fixed active face, omit inactive Gaussian coordinates, keep weighted moments exactly zero. |
| Empty support | Error naming the supported region; no uniform fallback. |
| Support changes | Rebuild the active coordinate inventory; never reuse an old quotient or inactive xi. |
| Tiny positive labels | Keep log mass; the NumPy experiment fails on probability underflow rather than turning a positive label into a structural zero. |
| Inactive auxiliaries | xi=0 and zero learning increments; no zero-exposure division. |
| Signed/vacuous cavity | Allowed when required aggregate and active tilted beliefs are proper; otherwise error, never a ridge. |
| Float32 | Relative spectral resolution `32 d eps * spectral_scale`; squared-logit roundoff guards use D11's finfo rule. No absolute floor. |
| Shape, dtype, asymmetry, NaN/Inf | Reject before claiming a belief. Active non-finite objective or residual is divergence/error. Improper trial steps can be backtracked. |
| Iteration or line-search budget | Return exhaustion separately from convergence. The experiment raises for invalid/non-finite active states; it never returns them as successful results. |

### D12.7 Independent anchors and remaining temporal error

`tests/hybrid_separator_reference.py` imports neither the candidate nor any
production recurrence implementation. It enumerates K=2 scalar paths for
2<=T<=6, integrates fixed-JJ Gaussian paths independently, and also integrates
literal logistic paths by Gauss-Hermite quadrature for T<=3. Dense covariance
and enumeration are confined to this reference. Quadrature refinement checks
its stated tolerance before comparison. Floating-point equality budgets are
`512 * terms * finfo(dtype).eps`; approximation limits are separate constants
fixed before candidate evaluation in each test.

`src/cffg/experiments/hybrid_separator.py` and
`tests/test_hybrid_separator_derivation.py` anchor:

- `test_one_group_all_moments_messages_objective_and_learning_match_reference`:
  every hybrid natural message block, weighted moments, learning increments,
  node/endpoint energy, and dual equality, in float32 and float64.
- `test_d11_twins_cross_hybrid_boundary_with_opposite_learning`: both signs
  of the prior-mean twin and both source-variance assignments, including exact
  zero destination support and vacuous receiving cavities.
- `test_temporal_decoupled_reduction_matches_exact_chain`: a temporal Gaussian
  chain with nonzero cross-time covariance, regime-independent dynamics/state
  evidence and initial independence, and drive-independent recurrence.
- `test_temporal_coupled_case_reports_projection_gap_separately_from_stationarity`:
  T=3 coupled fixed-JJ reference; maximum pair/first/second errors approximately
  `8.08e-6`, `2.78e-5`, `3.79e-4`; objective error `1.21e-5`, with a quotient
  residual below `8e-11` in float64. These are approximation errors.
- `test_dual_gradient_is_incidence_moment_residual` and
  `test_auxiliary_xi_gradient_and_false_zero_at_c_zero`: independent finite
  differences of the complete dual and held-belief energy, respectively.
- `test_alternating_scopes_and_grouped_elimination_have_identical_energy`:
  D12.3 conditional covariance, entropy cancellation, and channel energy.
- `test_ordinary_gaussian_adapter_uses_full_tilt_and_signed_quotient`: D11.14
  projection order, signed output, and extra hybrid entropy cancellation.
- `test_local_jj_gap_is_separate_from_hybrid_projection_gap`: literal versus
  fixed-JJ local moments and the isolated evidence inequality.
- Hostile-coordinate, support rebuild, vacuous/signed cavity, exhaustion,
  T=100, K=20, and d=10 tests pin the numerical and storage inventory.

D9 reductions remain local: a fixed drive is conditioned out before Gaussian
entropy evaluation and gives the exact categorical recurrence table; a
source-independent Gaussian cavity with drive-independent logits recovers
D9's recurrence messages. The existing D11/D9 executable reductions remain
unchanged. `R=0` alone does **not** make source-dependent temporal dynamics
or externally associated learning equal to D9. Identical nonzero source slopes
do not imply exact Gaussian closure either.

For a stronger approximation falsifier, let adjacent reduced temporal factors be

    f_L(h,i,x)=p_h N(x;a_h,1)/2,
    f_R(i,j,x)=N(x;b_j,1/2)/2,
    a=(2,-1), p_0=e/(e+2 exp(1/4)), b=(1,-1)/sqrt(2).

All recurrence logits are zero, so JJ is exact. At the stationary hybrid
separator `q(i,x)=N(x;0,1)/2`, right-to-left precision is 1 and left-to-right
precision is 0. The left tilt has conditional weights `(1/3,2/3)`, means
`(1,-1/2)`, variance 1/2. The right tilt has equal weights, means
`+/-1/sqrt(2)`, variance 1/2. Both match all retained hybrid moments.
Reflecting a preserves those messages and zero residuals. Exact integration
of the four products nevertheless gives:

| Quantity | Original exact | Reflected exact | EC, both |
| --- | ---: | ---: | ---: |
| E[x] | -0.010630665 | +0.010630665 | 0 |
| P(j=0) | 0.480735496 | 0.519264504 | 0.5 |
| E[x²] | 1.029089989 | 1.029089989 | 1 |
| Per-source learning slope A | 0.183824595 | 0.183824595 | 0.176776695 |
| Per-source learning bias A | -0.009632252 | +0.009632252 | 0 |

`B_i=(1/8)[[E x²,E x],[E x,1]]` also loses its signed off-diagonal. This has
an affine temporal realization: a previous hidden label generates x with
means a; a Gaussian transition of variance 1/4 and a destination-conditioned
Gaussian observation of variance 1/4 produce f_R after integration. The
reflected-mixture reference and stationary-cavity tests reproduce the gap.
It is not a collapse-first error, a JJ error, or a failure to solve EC.
Retaining arbitrary conditional history mixtures would violate the chosen
bounded inventory. The positive decision accepts this disclosed approximation;
cff-x0if must judge source recovery empirically after implementation, and can
reject it without reinterpreting D12's mathematical guarantees.

## D13 — Adaptive nonlinear Gaussian conditionals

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

## D13a — Exact zero-noise coordinatewise neural activations

An exact sensor can stretch space unevenly. Suppose its input is uniform
between −2 and 2. The sensor halves negative values and doubles positive
ones. Half the probability then fits between −1 and 0, while the other half
spreads between 0 and 4. There is no sensor noise. The output is uncertain
because the input is uncertain. A reading between −0.5 and 1 tells us that
the input lies between −1 and 0.5. This observation has probability 3/8.

**Map and message family.** For equal finite input and output dimension
\(d\), use one independently parameterized, two-slope activation per
coordinate,

\[
f_i(x_i)=b_i+s_i^-\min(x_i-t_i,0)+s_i^+\max(x_i-t_i,0).
\]

All knots, offsets and slopes are finite. Both slopes are strictly positive.
Each map is invertible, affine on each side of its knot, with positive
Jacobian determinant \(J(x)=\prod_i s_i(x_i)\) almost everywhere. Ordinary
affine scaling is the special case \(s_i^-=s_i^+\). Nonnegative, independent
piecewise-constant interval potentials are closed under this map and
multiplication after splitting intervals at knots and pulled-back
boundaries. Absolute potential scale is retained for evidence.
A constant unit potential may supply a vacuous message. Coordinate mixing,
rank loss (including a zero ReLU slope), coupled beliefs and atomic point
observations need separate message representations. An interval endpoint
or knot alone has zero mass under the continuous laws admitted here.

**Messages.** Use input Lebesgue measure and the directed conditional
\(K(x,dy)=\delta_{f(x)}(dy)\). Given an input density or potential \(u\)
and a likelihood \(v\) on the output, the factor sends

\[
m_{f\to y}(y)=u(f^{-1}(y))/J(f^{-1}(y)),\qquad
m_{f\to x}(x)=v(f(x)).
\]

The first equality follows by changing variables in the mass of any output
interval. The second follows by integrating the likelihood against the
unit-mass conditional at fixed input. An uninformative output likelihood
therefore sends a unit message backward. A unit input potential may send
different densities on the two sides of a bend.

**Beliefs, energy and support.** For \(0<Z=\int u(x)v(f(x))\,dx<\infty\),
the input belief is \(q_x=u(v\circ f)/Z\), and the output belief is its
pushforward. Use the reference measure \(dx\,K(x,dy)\) on the graph for
the joint node belief. Its density in that chart is \(q_x\), giving the
factor contribution \(-H(q_x)\). In the output chart the same contribution
is \(-H(q_y)+E_{q_x}\log J\). Taking a joint differential entropy against
ambient input–output Lebesgue measure would be undefined.

In the tree with unary factors \(u,v\), their node terms are
\(-H(q_x)-E\log u\) and \(-H(q_y)-E\log v\). Each degree-two Forney
edge returns its entropy once, \(+H(q_x)+H(q_y)\). The result, using the
graph node contribution above, is

\[
F[q_x]=\int q_x(x)\log\frac{q_x(x)}{u(x)v(f(x))}\,dx,
\qquad F[q_x^*]=-\log Z .
\]

This sign follows from the Bethe factorization in Part I, Eq. 6, and the
edge correction in Part II, Eq. 1. A prior normalized to unit mass gives
the usual event probability for an indicator likelihood. A unit improper
prior can still yield a proper posterior, with the stated potential scale
fixing \(Z\). If support has zero volume, the model is infeasible and the
energy is positive infinity. An infinite normalizer leaves the belief
improper. An implementation must distinguish both from arithmetic failure
when distinct transformed endpoints collapse at the working precision.
Independent coordinates add their log normalizers and entropies.

**Executable check.** `tests/test_neural_delta_derivation.py` integrates
each affine interval of the opening example. It checks the output mean
3/4 and variance 109/48, both outgoing messages, the five signed tree
terms, an affine control, empty and improper supports, and a 32-dimensional
product in float32 and float64. The oracle uses exact integration formulas
evaluated in the source precision. The existing D13 positive-noise Gaussian
factor remains a different model. The bounded interval forest implementation admits the D13a model through
serialized interval variables. Its public ledger returns the graph-node, boundary
and separator contributions separately. Completed propagation also checks that
all edge integrals agree within each tree and that their representative log
masses sum to minus the ledger. See `tests/test_interval_messages.py` and
`tests/test_interval_forest.py` for numerical and public reconstruction checks.

## D14 — Total derivatives of an adaptive neural fixed point

The network is the conditional mean in D13, with positive Gaussian output
noise. Training minimizes the reported, recomputed approximate energy at a
certified inference root. In plain English, changing a weight changes the
predicted output, the messages, and the Gaussian approximation used by the
messages. All three effects belong in the derivative.

Let `u` be the gauge-reduced message coordinates, `theta` the unique serialized
weight blobs, and `R(u,theta) = T(u,theta)-u` the complete update residual.
At a locally isolated differentiable root with nonsingular `R_u`,

```text
R_u du/dtheta + R_theta = 0,
R_u^T lambda = E_u,
dE/dtheta = E_theta - R_theta^T lambda.                      (D14.1)
```

`E` is the complete ledger, including adaptive coefficients and interior edge
entropy corrections. No frozen-factor envelope argument applies to its total
derivative. Fixed Gaussian whitening matrices only change coordinates; they
do not freeze the approximation coefficients. `fixed_point.RootProgram`
provides the same reconstruction, update and energy composition to inference
and differentiation. `trainable.NeuralParameters` injects each unique weight
blob into every packed reader; reverse differentiation sums tied contributions.

`implicit.py` uses JAX derivative-vector products and restarted GMRES without
materializing a graph Jacobian. It recomputes the original transposed-system
residual, rejecting non-finite or exhausted solves and excessive adjoint
amplification relative to dtype resolution. A fresh residual and energy-change
certificate rejects stale weights and observations. Numerical certificates do
not establish global uniqueness, or prove nonsingularity in unprobed directions;
the local isolated-root assumption remains part of the derivative contract.
Stochastic mu3 updates and discrete point-mass decisions are outside this API.

Executable authority: `test_fixed_point_gradients.py` compares both methods
against independently re-solved central energy differences on two coupled,
tied four-parameter tanh sensors. Halving a difference step preserves agreement.
It also checks original-adjoint budget exhaustion, stale states, tied reader
sums and a float32 difference with dtype-scaled error tolerances.


### D14.2 Reproducible training and recognition qualification

The regression authority in `test_neural_training.py` uses 17 input centers
from -1.6 to 1.6, positive input standard deviation 0.04, generating mean
`tanh(2x)`, and output standard deviation 0.08. Threefry keys 3101 and 3102
generate independent latent and observation noise. A seven-parameter 1-2-1
tanh mean starts from key 71. The frozen rule is 32 full-batch Adam steps with
learning rate 0.03, betas 0.9/0.999 and denominator epsilon `sqrt(dtype eps)`.
The objective and gradient are divided by 17. Every update uses D14.1.

For this fixed-input-cavity fixture, an independent scalar evidence formula is
`mean[log(2*pi*S)/2 + (y-g(c))^2/(2*S)]`, where
`S = 0.08^2 + 0.04^2*g'(c)^2`. The affine baseline minimizes that same
objective by comparing all real stationary slopes, rather than ignoring input
uncertainty. On 16 held-out midpoint centers, the production engine reduced
mean-function RMSE from 0.1721923 to 0.04896684; the affine baseline was
0.2341921. Mean energy changed from 0.6313725 to -1.1958261. These are
fixture-specific results, not a guarantee about arbitrary networks or data.

The sparse complete-graph authority is `test_neural_gfe.py`: a neural mean
feeds an admitted hybrid GFE input with two active regimes and one exactly
excluded regime. Independent re-solved energy differences agree with its total
derivative. Local forward/reverse checks also cover float32 with 32 regimes
and a transition-mixture output row with exactly zero predictive mass.
Inactive logarithm operands are finite before masking; no mass is added.
The optional pairwise entropy bound uses the same fixed-support convention.
`test_hybrid_gfe.py::test_sparse_pairwise_entropy_bound_derivatives` checks
its value and derivatives against analytic Gaussian overlaps on the occupied
labels, including derivatives with respect to weights, means and variances.

The paired recognition authority is `test_amortization.py`. It learns an
affine output layer over powers 0 through 7 of a scaled observation average,
using 17 certified roots of two noisy tanh sensors sharing one Gaussian
latent variable. A single reference chart is fixed at the central case.
The held-out 32 observation pairs come from Threefry key 3201, and every pair
must converge with matching Gaussian means, covariances and ledger values.
The primary work measure is complete outer map evaluations; solver iterations
are also recorded. The predeclared 95% interval uses 10,000 bootstrap
resamples of whole paired differences with NumPy seed 3202, without dropping
failed pairs. The measured mean reduction was 20.3125 map evaluations, with interval
[17.4375, 23.40625]; mean iteration reduction was 1.4375. A positive lower
endpoint qualifies only this bounded domain.

## D15 — Planning with hard actuator bounds (cff-nd1q)

### D15.1 What changes in the decision

A planner can propose a feasible first action while relying on an impossible
second action. Clipping the first command at the plant does nothing about the
second. A hard bound throughout the plan removes every such trajectory before
the planner chooses its first command. If two decisions are correlated, removing
impossible futures changes the distribution of the current action.

D15 specifies a **sum-product decision rule**. Condition a frozen Gaussian plan
on all declared limits, then apply the first coordinate of its joint conditional
mean. The mean is feasible because a box is convex. It minimizes squared error
for estimating the bounded action under that belief. It makes no general
optimal-control claim about nonlinear plant reward. A constrained trajectory
mode answers a different question. D15.5 gives independent numerical answers
for both rules on the same model.

### D15.2 The factor, its message and its free energy

Let $u$ collect the commanded coordinates at all constrained times. Let $x$
collect the rest of a **closed** linear-Gaussian planning block, including the
states and any unconstrained actions. Fix the observations, goals, parameters
and any Taylor coefficients. After exact Gaussian elimination the unnormalized
block is $g(x,u)=Z_G p_G(x,u)$ with a proper, full-rank normalized Gaussian
$p_G$. Its action marginal has mean $m$ and covariance $S$. For finite bounds
$l_i<h_i$, add a single hard factor $f_B(u)=\mathbf1\{l\leq u\leq h\}$. The
factor has value one on the permitted region. There is no division by the
volume of the box. This models conditioning on feasibility; a separately
normalized bounded action prior would be a different model.

Write $\alpha=\int_B p_G(u)\,du$. The exact box-to-action message is the
indicator. The Gaussian block provides the incoming action cavity $p_G(u)$,
i.e. the action distribution before imposing the bounds. Their product gives

$$
q_B(x,u)=\frac{p_G(x,u) f_B(u)}{\alpha},\qquad
Z_B=Z_G\alpha,\qquad F_B=-\log Z_B=F_G-\log\alpha .
$$

The free-energy accounting can be checked at the individual factors. On a
cluster tree with the Gaussian block and the box joined by a single joint
action separator, the Gaussian node contributes
$-E_{q_B}\log g-H(q_B(x,u))$. The indicator node contributes
$-H(q_B(u))$, since its expected negative log potential is zero on the
support. The interior action edge contributes $+H(q_B(u))$, cancelling the
indicator node's entropy. The resulting value is $F_B$. Replacing a larger
exact Gaussian subgraph uses its complete original contribution, including
internal edge corrections. The difference $-\log\alpha$ is a second way to
evaluate that same replacement. Charging it again would duplicate the penalty.

For the entropy of the bounded $d$-component action, let $a=E_{q_B}u$ and
$V=\operatorname{Cov}_{q_B}(u)$. Direct integration of $-q_B\log q_B$ gives

$$
H_B(u)=\tfrac12\left[d\log(2\pi)+\log|S|+
\mathrm{tr}(S^{-1}V)+(a-m)^T S^{-1}(a-m)\right]+\log\alpha .
$$

This is the entropy of the truncated belief. The Gaussian having the same
first two moments puts positive mass outside every proper finite box and has
infinite expected hard-bound penalty. Its Gaussian entropy cannot be substituted
in the exact ledger. A quadrature approximation to a finite integral and a
change of the assumed distribution are distinct approximations.

### D15.3 Computing the block and returning state information

One route to all first and second moments is to tilt the action density by
$\exp(t^Tu)$. Completing the square gives its normalized cumulant generator

$$
K_B(t)=t^Tm+\tfrac12 t^T S t+
\log\alpha(m+St,S)-\log\alpha(m,S).
$$

Thus $a=m+S\nabla_m\log\alpha$ and
$V=S+S(\nabla^2_m\log\alpha)S$. Differentiating the integral or
integrating centered first and second moments gives independent checks. For
one coordinate of standard deviation $s$, put $A=(l-m)/s$, $D=(h-m)/s$,
and let $\phi,\Phi$ denote the standard normal density and CDF. In exact
arithmetic,

$$
\alpha=\Phi(D)-\Phi(A),\quad r=(\phi(A)-\phi(D))/\alpha,\quad
a=m+sr,\quad V=s^2\{1+[A\phi(A)-D\phi(D)]/\alpha-r^2\}.
$$

For a correlated pair, integrate over $u_1$ on its interval. At each
$u_1$, the second conditional is Gaussian with mean
$m_2+S_{21}(u_1-m_1)/S_{11}$ and variance $S_{22}-S_{21}^2/S_{11}$.
Multiply its scalar interval probability by the first-coordinate density.
Integrate this weight for $\alpha$, and its products with $u_1$,
$E[u_2\mid u_1,B_2]$, their cross product and the two second moments for
$a,V$. An independent two-dimensional integration of the original joint
density checks the result. Positive conditional variances require resolvable
positive definiteness. Use covariance factorizations and solves in arithmetic.

State information survives elimination. Write $L=\Sigma_{xu}S^{-1}$ and
$C=\Sigma_{xx}-L\Sigma_{ux}$. Conditioning on $B$ leaves $p_G(x\mid u)$
intact. Its mean is affine in $u$ and its covariance is the constant $C$, so

$$
E_B[x]=m_x+L(a-m),\quad
\operatorname{Cov}_B(x)=C+LVL^T,\quad
\operatorname{Cov}_B(x,u)=LV,\quad
H_B(x,u)=H_B(u)+\tfrac12\log|(2\pi e)C|.
$$

At an open state separator the marginal is proportional to
$p_G(x)P_G(B\mid x)$. The outgoing sum-product message divides that marginal
by the incoming separator message on its live support; equivalently, integrate
the other factors with the recipient's message excluded. This function is
generally non-Gaussian. The v1 contract therefore returns moments and energy
from a closed region. Feeding a fitted Gaussian site to a general loopy graph
would require a separately specified projection, objective and convergence
criterion. D13.6 establishes a frozen plan on its original input cavities.
Changing the bounds can change those cavities in an adaptive graph. Any
relinearizing bounded solver must recheck its own fixed-point equations.

### D15.4 Supported domain and numerical failure

The first implementation can admit any number of nuisance states. For
numerical integration, the marginal Gaussian **over the bounded coordinates**
must factor into structurally independent blocks of size one or two. Each
pair may be correlated. For independent blocks, sum their log masses and
entropies and concatenate their means and block-diagonal covariances. State
lifting still uses the full $L$ and $C$. Support needs a model/elimination
argument for the partition. Diagonal process noise or a sparse *joint
precision* does not establish independent action marginals. Thresholding small
observed correlations could silently change the energy and action.

| Input or numerical outcome | Required behavior |
|---|---|
| Proper Gaussian, finite positive-width box | Preserve exact zero density outside the box. The mathematical mass is strictly positive. Use log mass for scoring even when ordinary probability underflows. |
| Reversed or zero-width interval | The event is empty or has zero Lebesgue mass. Return infeasible/zero mass, with no conditional mean or usable action. A known action at a point requires an explicit point constraint or conditioned observation. |
| Constant unit message on a finite interval | The local normalized density is uniform. Its mean is the midpoint, variance is width squared divided by 12, and entropy is the log width. Its integral is the width in the chosen unit-message gauge. A flat cavity has no normalized Gaussian baseline from which to claim a probability or $F_G-\log\alpha$. |
| Improper, singular or nonfinite Gaussian block | Classify the invalid or unready input. An indefinite precision, an arbitrary ridge, or an additive scale on an improper message cannot define the baseline evidence. Infinite endpoints and point-mass semantics are outside this finite-box interface. |
| Deep tails or very narrow intervals | Differences between two rounded CDFs and subtraction of large raw moments can erase mass or variance. Use symmetry, log differences or an interval-scaled integral relative to its peak; integrate centered moments. Check support and positive variance using dtype-aware numerical error estimates. |
| Unresolvable inputs or exhausted quadrature | If distinct specified endpoints collapse in the target dtype, report lost precision when identifiable from the source. A represented zero-width input still has zero mass. If the requested precision cannot be reached, return a numerical failure or budget exhaustion, never a plausible action certified by a floor or final clip. |
| Correlated block of size greater than two | Reject as unsupported in v1. Long horizons are eligible when their *marginal* bound blocks meet the independence condition. Independent scalar clipping inside a connected block changes the model. |

### D15.5 A two-decision oracle in which the first command changes

Take a scalar action at each of two times with $x_1=u_0$ and
$-1\leq u_0,u_1\leq1$. Use the quadratic cost

$$
J=\tfrac12[u_0^2+(u_1-2)^2+(u_1-x_1-2)^2].
$$

Before imposing the box, $\exp(-J)$ gives mean $(0,2)$ and precision
$\left(\begin{smallmatrix}2&-1\\-1&2\end{smallmatrix}\right)$.
Clipping its mean gives $(0,1)$ and cost 1. The box-constrained mode is
$(-1/2,1)$ with cost $3/4$. At $u_1=1$ the first-coordinate derivative
is $2u_0+1$ and the upper-bound derivative has the admissible sign. Positive
definiteness gives uniqueness. Independent integration of the entire box
gives $\alpha=0.072008064$, the energy increment $2.63097717$, and
a **conditional mean of $(-0.31785829,\ 0.65080977)$**. Thus the first
sum-product command moves from $0$ to $-0.31785829$ despite already being
inside its own bounds. The MAP command moves to $-0.5$. A quadratic
optimizer supplies an oracle for the mode; evaluating the integral supplies
the oracle for the mean.

### D15.6 Relation to the reactor and the next experiment

The ten-seed study measured two controllers which both clip their proposals.
In fifty archived directed windows we independently rebuilt the complete
frozen Gaussian precision from the prior, observation and transition factors,
inverted it and checked all twenty per-time covariance blocks against their
saved values. In normalized units the absolute correlation between neighboring
coolant commands ranged from 0.01934 to 0.52279 across the fifteen commands
used for transitions. Every window has a connected chain of correlations across
all fifteen time points. They cannot be partitioned into independent singles
and pairs. A bound on only today's command is a different experiment from
bounding the full horizon. The executable reconstruction and dense-window check are in
`tools/cstr_box_oracle.py`.

A separate **offline frozen-window estimate** shows the size of this effect
on a real input. With $S=LL^T$ and $u=m+Lz$, the allowed interval for
$z_i$ depends only on $z_{<i}$. Subtract the preceding Cholesky terms and
divide the two bounds by $L_{ii}$ to obtain endpoints $A_i,D_i$.
Set $p_i=\Phi(D_i)-\Phi(A_i)$ and transform an independent unit-cube
coordinate $v_i$ to $z_i=\Phi^{-1}(\Phi(A_i)+v_i p_i)$. The resulting
integration weight is $w=\prod_i p_i$. Its unit-cube integral gives
$\alpha$, and the integral of $u_0w$ divided by that of $w$ gives the
first bounded mean. Conditioning the draws sequentially without retaining
the weights would generally give a different distribution.

For seed 1, decision 0, all fifteen restricted commands jointly fell inside
the box with estimated mass about $5.8\times10^{-7}$, an energy increment
of about 14.36 nats. The unbounded first mean was 296.45972 K. Forward and
reverse coordinate orderings estimated the bounded first mean as 296.14214 K
and 296.14453 K. Each ordering used twelve independently scrambled Sobol
replicates of 131,072 points, after a 16,384-point refinement check and a
two-action quadrature control. Estimated replicate standard errors for the
first mean were 0.000012 K and 0.00147 K respectively. These are estimates of
sampling error, not deterministic error bounds. Different orderings have
different numerical efficiency. This is one frozen surrogate, conditioned
after the solve; no such command was sent to the simulated plant in the
paired experiment. The cloud of samples is unnecessary for storing the
answer. Per-scramble values, input checksums and both refinements are
in the study's `h15-oracle.json`.

For the initial matched ablation, freeze the same Gaussian coefficients and
evidence for both arms on a supported short-horizon fixture. Hold the action
units, horizon, actuator range, mean readout, observation noise, preview,
seeds, timing boundaries and fallback fixed. Compare clipping the unbounded
joint mean with executing the bounded joint mean; log the mass penalty,
both proposals, the applied command, tracking and timing. Check the mean
against direct integration and the mode against a constrained quadratic
optimizer. Any H15 reward claim needs a method for the measured correlated
15-dimensional box, with independent normalizer, moment and action checks,
followed by a matched closed-loop run. The paired study measures the effect
of controller choice under a deadline; it does not measure the effect of
putting the bounds inside either model.

The truncated-normal moment-generating technique and conditional-integration
approach have primary references in
[Tallis (1961)](https://doi.org/10.1111/j.2517-6161.1961.tb00408.x),
[Manjunath and Wilhelm (2021)](https://doi.org/10.35566/jbds/v1n1/p2)
and [Genz (1992)](https://doi.org/10.1080/10618600.1992.10477010).

### D15.7 Executable anchors

| Claim | Independent check |
|---|---|
| The boxed first mean, trajectory mode and clipped plan differ | `tests/test_bounded_action_derivation.py::test_two_step_lq_joint_mean_map_and_clipping` compares tensor integration, conditional integration and a box-constrained least-squares solver. |
| One correction to the objective, with exact support and the tilted entropy | `test_joint_mass_entropy_and_free_energy_require_action_correlations` and `test_joint_and_scalar_messages_keep_box_support_on_information_deletion` check the local and clustered identities. |
| State and action covariances survive elimination | `test_gaussian_lift_matches_full_joint_log_normalizer_derivatives` checks lifted moments against derivatives of a full joint partition function. |
| Fifteen scalar actions can be admitted or rejected according to their dependence | `test_horizon_15_seven_certified_pairs_and_singleton` checks seven independent correlated pairs and one singleton. `test_connected_dense_three_and_adjacent_horizon_15_exceed_v1_width` checks rejection of connected larger blocks. |
| Tail, support and precision behavior | `tests/test_bounded_action_numerics.py` exercises mirrored tails, narrow intervals, mass close to one, vacuity, improper inputs and loss of resolution in float32 and float64. `test_independent_action_horizon_keeps_additive_free_energy` checks the log-domain objective at scale. |

The public frozen-region implementation is `cffg.bounded_actions`. The
`test_public_*` and `test_dense_joint_and_independent_blocks_keep_full_state_correlations`
cases in the two files above exercise its status, moments, energy, declaration
round trip and staged execution. The graph-backed anchor
`tests/test_bounded_chain.py::test_reactor_joint_and_live_data_match_independent_precision`
assembles the complete P4/H2 reactor precision and canonical normalizer
independently, checks two DATA bindings, then integrates the selected action
pair. Run `tools/cstr_bounded_comparison.py` for the matched RK4 comparison.
The quadratic two-command coolant fixture is
`examples/bounded_coolant.py`.

## D16 — Filtering two categorical timescales

Suppose the same hidden regime governs several successive observations. The
child can tell the parent how well each regime explains those observations.
It must send the likelihood under each regime, excluding the regime prior:
the parent already has that prior. At the period boundary, retaining the
joint distribution allows the new regime to inherit information about the
fast state. Resetting the fast state to its unconditional marginal would
erase that information.

Let the start-of-period joint be $p(r)d_r(x_0)$, let $B_r(j,i)$ be the
probability of moving from fast state $i$ to $j$, and let $A(y,j)$ be its
sensor likelihood. Start with $f_{r,0}=d_r$ and $L_{r,0}=1$. Given a
reading $y_t$, form

$$
v_r(j)=A(y_t,j)\sum_i B_r(j,i) f_{r,t-1}(i),\quad
s_r=\sum_j v_r(j),\quad
f_{r,t}=v_r/s_r,\quad L_{r,t}=L_{r,t-1}s_r.
$$

A missing reading integrates the sensor to one. A regime with zero likelihood
gets zero posterior mass. The implementation tracks $\log L_{r,t}$ and
row-normalizes the fast messages. With $Z_t=\sum_r p(r)L_{r,t}$, the posterior
is $q(r,j)=p(r)L_{r,t}f_{r,t}(j)/Z_t$. At rollover the joint becomes
$\sum_r T(r',r)q(r,j)$ before the next fast transition.

**Free energy.** Let $W$ denote the fast trajectory together with any
unobserved emissions. The normalized joint path posterior gives the ordinary
variational energy $F=E_q[\log q(r,W)-\log p(r,W,y)]$. On this tree of
regions the seven ledger contributions are

1. $D_{KL}(q(r)\Vert p(r))$.
2. $E_q[-\log d_r(x_0)]$.
3. The expected negative log fast transitions.
4. The expected negative log emissions.
5. $-H_q(W\mid r,x_t)$.
6. $-H_q(r,x_t)$.
7. $+H_q(r)$, the correction for the regime shared by the two regions.

Together these give $F=-\log Z_t$. For an unobserved emission its expected
energy cancels its conditional entropy. Computing these expectations by
conditioning the old path on the new endpoint requires no stored list of
past paths. The runtime checks the ledger against an independent
log-partition reduction before committing new clocks and statistics.

`tests/test_hierarchy.py::test_joint_every_term_entropies_and_correlation_across_periods`
enumerates complete paths and missing emissions across successive periods in
float32 and float64. The same file checks zero support, budgets, and a long
float32 period with very small likelihood.

## D17. Committing to a categorical action after each reading

Buying a cue is valuable if the two possible readings lead to different
subsequent choices. A policy assigns one action to each available reading
history. At the root the reading has yet to occur, so every branch must
share the same first decision. The builder accepts one or two future
observation layers. It can also tie all choices at a stage to measure
the value of a fixed action sequence on the same physical model.

### Physical history and preference cost

Write $h=(o_0,\ldots,o_{t-1})$ and $x_h=(a_0,\ldots,a_t)$ for the actions
prescribed along that history by a deterministic policy $\pi$. Let
$K_h(o\mid x_h)$ be the sensor law under the prescribed actions. Starting
from $r_{\varnothing}=1$, the physical probability of visiting a child is
$r_{ho}=r_hK_h(o\mid x_h)$. Computing this law uses earlier readings and
interventions. A preference for future observations does not enter it. For
the controlled hidden-state interface, propagate the state belief through
the chosen transition, predict the observation, then condition on each
possible reading to obtain its child belief.

Each history has a preference likelihood $c_h(x_h)\in[0,1]$. With a
preference distribution $c(y)$ over sensor outcomes the rollout uses
$\log c_h(x_h)=\sum_y K_h(y\mid x_h)\log c(y)$. The model observes the
preferred value of a binary factor with likelihood $w_h=c_h(x_h)^{r_h}$.
Set $w_h=1$ on a physically impossible prefix, including $0^0$. A
reachable zero preference gives a literal likelihood of zero. Thus

$$L(\pi)=-\sum_h\log w_h=\sum_{h:r_h>0}r_h[-\log c_h(x_h)].$$

This prices the expected physical outcome of an action taken before a
reading. It gives no advantage to a policy merely for predicting that a
favorable reading will occur.

### Native tree and the two scores

At each observation history a prefix variable stores the actions along
its path. A child copies the parent's entire prefix and appends a fresh
uniform action. All child wires share the same parent through equalities.
This assigns the uniform prior $1/N$ to each complete policy, with
$N=\prod_g A_g$ over distinct action choices $g$. For a fixed sequence,
there is one $g$ per stage. Eliminating every choice in a physically
unreachable subtree contributes one because its preferences are neutral
and its action conditionals normalize. The tree therefore represents the
whole-policy Gibbs law $q(\pi)\propto e^{-L(\pi)}$ without an axis of length
$N$. Ordinary sum-product Bethe free energy on this tree is exact:

$$F=-\log\left(N^{-1}\sum_\pi e^{-L(\pi)}\right),\qquad
  F_{\pi}=L(\pi)+\log N.$$

The second score clamps all policy choices, including arbitrary ties in
unreachable subtrees. The implementation also sums the selected observed
factor terms directly in host double precision and checks $F_{\pi}$ against
the native ledger. This recovers small losses that would be lost by
subtracting two nearly equal floating-point scores.

The passive response leaf emits the local action with probability $r_h$ and
an extra absent symbol with probability $1-r_h$. Summing it out gives one
for every prefix. Do this before native max-product, since maximizing over
the report would also optimize a chance outcome. Decode a joint maximizing
policy top-down, restricting each prefix to the already selected ancestor
actions and choosing the first maximizer in model order on ties. With those
ancestor choices clamped on the sum-product tree, the posterior mass on the
non-absent report is $r_h$; normalizing its action entries gives the
conditional Gibbs action distribution. Other branches at that depth are
independent given their ancestor choices. A stored branch can then execute
without inferring again.

`tests/test_contingent_policy.py::test_native_policy_matches_full_enumeration`
compares these distributions and both native energies with complete policy
enumeration in float32 and float64. The same file's paid-cue test compares a
fixed-sequence optimum of zero with a commitment earning
$.9(4)+.1(-4)-1=2.2$. Its two-reading parity task requires a distinct
action at each level to realize the analytic gain of $0.75$. These are
expected-utility comparisons for the specified preference tables.

### Pruning causal policy trees

For a state belief $b$ and chosen action $a$, form the joint array
$J_a(o,s)=A(o,s)(B_a b)_s$. Its row sums $p_o$ are physical reading
probabilities. The conditional state on a positive row is $b_o=J_a(o,:)/p_o$.
With $n$ actions remaining the Bellman equation is

$$V_n(b)=\min_a\sum_{o:p_o>0}p_o[-\log c_o+V_{n-1}(b_o)],\qquad V_0=0.$$

The shared action at this stage constrains every successor. After a reading,
each successor can choose independently, which justifies moving the minimum
inside its own subtree. Equal complete-policy priors cancel in D17's MAP
comparison, including when two choices have different reachable subtrees.
Visit actions in model order to preserve the first minimizing commitment.

Write $m=\min_o(-\log c_o)$ and $M=\max_o(-\log c_o)$. Each unread
positive-probability subtree with $k$ actions costs at least $km$ and at most
$kM$. The upper bound can be infinite. Summing actual completed losses and
the lower bound on unfinished readings gives an admissible action bound. An
action can be discarded once that bound exceeds an incumbent upper bound.
The implementation allows rounding slack before discarding. A bounded
action counter reports exhaustion even on a fully reachable tree.

Threshold pruning compares cumulative physical reach in log space. At a
skipped positive history, store the posterior and return the interval
$[km,kM]$. A parent action uses the reach-weighted child intervals. Search
selects the smallest lower bound, so its lower endpoint bounds the optimal
loss and its upper endpoint bounds the chosen partial policy's completion.
An unexpanded history has no precommitted action. On observing it, solve
again at reach one. This can report infeasibility if every continuation
reaches a forbidden outcome. The complete-policy Gibbs partition and its
action marginals are available from the shallow tree template.

`tests/test_contingent_search.py` enumerates up to 32,768 complete binary
policies independently and checks first-action ties, both precisions,
unreachable histories and infeasible realized continuations.

For four actions and seven possible readings, the costly-cue task has 400
potential decision histories. An immediate arm choice is irreversible.
With reward magnitude 4, cue accuracy 0.9 and cue price 2.8, search buys
the cue and gains $0.9(4)+0.1(-4)-2.8=0.4$ relative to choosing an arm.
The fixed H5 plan and the every-tick `RollingAgent` both choose an arm
first. Their physical losses are 16.091373 nats each, versus 15.691373
for the contingent plan. At cue price 1, every-tick replanning also buys
the cue and matches the commitment at 13.978375 nats. The fixed H5 loss
is 19.178375. `tools/hierarchy/compare_contingent_search.py` executes
each policy and averages over every reachable observation, including each
filter and replan on the rolling path.

### Measured size and execution cost

The same four-action, seven-reading paid-cue model gives the following costs
on an Apple M2 Max CPU in float32 with JAX 0.10.2. Each depth used a fresh
process. Preparation compiles the template to native execution structures.
The first solve includes JAX compilation. Warm times are medians of three
synchronized complete solves returning the same policy.

| Quantity | One reading | Two readings |
|---|---:|---:|
| Observable histories before selecting actions | 8 | 57 |
| Generated factors / CPT entries over instances | 47 / 1,264 | 341 / 73,392 |
| Unique source array bytes / saved CFFGZ bytes | 3,520 / 6,953 | 95,424 / 37,907 |
| Build / native preparation | 0.008 / 0.157 s | 0.347 / 0.290 s |
| First solve / warm solve | 3.645 s / 3.00 ms | 24.416 s / 14.57 ms |
| Peak live numerical State bytes at Engine boundaries | 40,368 | 1,395,120 |
| Peak process RSS, including compilation | 629,358,592 B | 1,637,433,344 B |

`tools/hierarchy/benchmark_contingent.py` counts distinct live State buffers
at entry and return from public run/bind operations in a separate solve.
Compiler temporaries and native executable storage contribute to process
RSS outside that count. At depth two the largest prefix has 64 categories;
explicitly listing every complete commitment would take $4^{57}$ entries.
The source guard counts dense CPTs, including all uses of shared transitions,
before allocating them. Process memory can be much larger than this guard.

## D18 — Destination-softmax recurrence with a Gaussian drive (cff-dlrj)

### D18.1 Decision and plain-English companion

Some switching models choose a destination by comparing *all* its scores at
once. D8 chooses it through a sequence of yes/no decisions. Both can describe
a binary decision. With three or more choices their dependence on a continuous
state generally differs.

A global quadratic bound gives a tractable Gaussian message and an auditable
node energy for the first model. Its accuracy depends on how many labels
represent the alternatives. In a 32-label example, an exact mean-field
coordinate assigns one source probability **0.40744**. The quadratic coordinate
assigns it **0.000335**. Both use the same drive, observations and external
messages. Splitting equivalent destination labels accounts for the discrepancy.

**Decision.** D18.6 qualifies a replication-invariant alternative and records
the strong-drive counterexample that limits it. The following equations and executable oracle are a research
contract for ordinary sum-product VMP. The implemented decision-list
recurrence uses D8's gate bound and D9's structured categorical pair.
D18 considers a factorized source and destination at the local node.

### D18.2 Conditional law, identifiable coordinates and external mapping

Let $i$ index the source and $j$ one of $K$ destinations. Let $x$ be the drive.
For fixed $i$ the $K$ rows of $W_i$ and vector $b_i$ define

$$z_i=W_i x+b_i,\qquad f(z)=\log\sum_j e^{z_j},\qquad
  \log p(j\mid i,x)=z_{ij}-f(z_i).$$

Adding $\mathbf1(a_i^\top x+c_i)$ to a source's logits leaves its law
unchanged. Use the zero-sum gauge $P=I-\mathbf1\mathbf1^\top/K$ by centering
the weights and offsets over destinations. Equivalently let $U$ have $K-1$
orthonormal columns spanning $\mathbf1^\perp$. For learning, use
$[W_i,b_i]=U C_i$ with exactly $(K-1)(d+1)$ free coefficients. This fixes the
gauge algebraically. Other identification issues, such as a drive that never
varies along one axis, still depend on the data.

In the pinned `ssm` source, `RecurrentTransitions` at step $t$ adds three
terms to each destination logit. The intercept is
`log_Ps[i,j]`, the observed input contributes `Ws[j] @ input[t+1]` and
the drive contributes `Rs[j] @ data[t]`. Normalize over $j$.
Set our rows to `Rs[j]` shared over $i$ and add the known input term to
the intercept, or include the known input as fixed features. In
`RecurrentOnlyTransitions`, set $b_{ij}=$ `r[j]` plus that input term for
every $i$. This second variant repeats the entire row over sources. Apply $P$
after either mapping. Our general $W_i$ also permits source-specific slopes.
These mappings identify the conditional law. Fitted objectives, priors and
learners require their own comparison.
[Pinned source-dependent transitions](https://github.com/lindermanlab/ssm/blob/eb6c8aa33e5311d3564075807dec340759dd8081/ssm/transitions.py#L265-L299)
and [pinned source-independent transitions](https://github.com/lindermanlab/ssm/blob/eb6c8aa33e5311d3564075807dec340759dd8081/ssm/transitions.py#L318-L353).

**Which softmaxes admit an affine binary tree?** At an internal node with
nonempty left and right leaf sets $L,R$, the gate log odds must equal
$f(z_L)-f(z_R)$. Every such difference must be affine in $x$. That condition
is also sufficient, since multiplying the conditional path probabilities
telescopes to the leaf probability. For a decision list the first difference
is one affine score minus the log-sum-exp of the remaining scores.

For a one-dimensional example choose distinct slopes $2^j$ and zero
intercepts. If even the root gate were affine, the sum of exponentials on the
left would equal a positive constant times the sum on the right multiplied
by $e^{a x}$. Exponentials with distinct slopes are linearly independent.
Thus the two slope sets must be translates with equal cardinality.
All nonzero differences of two members of this set are unique (factor the
difference into a power of two times an odd integer). Two or more matched
pairs cannot share the translation. The disjoint root groups therefore cannot
satisfy the identity for $K>2$. Conversely, set a tree's root gate to a
constant and a lower gate to $\sigma(x)$, with all other gates constant. The
odds of a leaf below the varying gate against a leaf outside that subtree have
logarithm $\text{constant}+\log\sigma(x)$ for the accepting branch.
An affine destination softmax has affine log odds for *every* leaf pair.

Overlap includes $K=2$, drive-independent probabilities, and special grouped
logits satisfying the gate criterion at every split. For instance logits
$(0,u,v,u+v)$ with affine $u,v$ describe two independent binary choices on
the balanced four-leaf tree. Conditional equivalence alone does not identify
the variational bound: D8 uses the Jaakkola–Jordan bound at each active gate.

### D18.3 Expected log probability and the bound

Use the factorized local belief $r_i s_j q_x(x)$ with $q_x=N(m,S)$ proper.
VMP needs $\mathbb E\log p(j\mid i,x)$. The Gaussian expectation of
$f(W_i x+b_i)$ is generally nonanalytic. Numerical quadrature gives a
low-dimensional accuracy check, while a sample average can err on either
side. For an objective with a guaranteed sign, use the Hessian
$\nabla^2 f=\operatorname{diag}(p)-pp^\top$ at $p=\operatorname{softmax}(z)$.
Its directional curvature is the variance of the selected entry of a vector
$v$. That variance is at most
$(\max v-\min v)^2/4\leq\|Pv\|^2/2$. Hence for every anchor $a$,

$$f(z)\leq f(a)+p(a)^\top(z-a)+\tfrac12(z-a)^\top H(z-a),
\qquad H=P/2.$$

At $a_i=\mathbb E z_i$ this has the smallest expectation among these
tangencies. Indeed each tangent quadratic majorizes $f(\mathbb E z_i)$ at
the mean, and its expected curvature correction is the same
$\frac12\operatorname{tr}(H\,\mathrm{Cov}(z_i))$. For fixed coefficients put
$a_i=W_i m+b_i$. The per-pair bounded score is

$$T_{ij}=a_{ij}-f(a_i)-\tfrac12\operatorname{tr}(H W_i S W_i^\top)
\ \leq\ \mathbb E\log p(j\mid i,x).$$

For uncertain Gaussian coefficients independent of $x$, use their expected
logits and total logit covariance in the same formula. With
$\phi=(x^\top,1)^\top$, $u=\mathbb E\phi$ and $M=\mathbb E\phi\phi^\top$,
$a_i=U\,\mathbb E C_i\,u$. In the $U$ chart the trace correction is one
quarter the sum over coefficient rows $c$ of
$\bar c^\top\mathrm{Cov}(\phi)\bar c+
\operatorname{tr}(\mathrm{Cov}(c) M)$, where $\bar c=\mathbb E c$.
These positive moment terms avoid subtracting two uncentered energies.
No assumption of independence between entries of a coefficient row is needed.

### D18.4 Stationary messages, sharing and entropy ownership

For fixed anchors let $B(j,z_i;a_i)$ be the lower log likelihood obtained by
subtracting the tangent quadratic from $z_{ij}$. The local Lagrangian
minimizes
$\sum_v\int q_v\log q_v-\mathbb E_q B
-\sum_v\int q_v\log m_{\rm ext,v}
+\sum_v\lambda_v(\int q_v-1)$ over the normalized local marginals.
The external terms are the cavity multipliers for matching adjacent
beliefs. Variation gives $\log m_{a\to v}=\mathbb E_{q_{\setminus v}}B
+\text{constant}$. Multiply this message by the incoming cavity and
normalize on its support. For the two categorical roles,

$$\log m_{a\to j}=\sum_i r_i T_{ij}+\mathrm{const},\qquad
  \log m_{a\to i}=\sum_j s_j T_{ij}+\mathrm{const}.$$

Let $g_i=s-p(a_i)+H a_i$. The part of the bound depending on $z_i$, after
averaging over $j$, is $g_i^\top z_i-\frac12 z_i^\top H z_i$. Completing
the quadratic in $x$ gives the Gaussian information pair

$$\Lambda_x=\sum_i r_i\,\mathbb E[W_i^\top H W_i],\qquad
\eta_x=\sum_i r_i\{\mathbb E[W_i]^\top g_i-
                                  \mathbb E[W_i^\top H b_i]\}.$$

The expectations reduce to ordinary products for point coefficients.
The precision message may be semidefinite, including zero on directions
that the likelihood does not inspect. Form a proper belief with its cavity
before evaluating Gaussian moments. Refreshing $a_i$ at the current expected
logits tightens the bound; a stationary equation gives no guarantee that a
simultaneous loopy sweep converges.

For an unknown coefficient block, flatten $C_i$ in row-major order. The
message's precision and information vector are

$$\Lambda_{C_i}=\tfrac{r_i}{2}\,I_{K-1}\otimes M,\qquad
  \eta_{C_i}=r_i\,\operatorname{vec}_{\rm row}[(U^\top g_i)u^\top].$$

Thus a source of zero mass supplies zero statistics. A Gaussian prior can
combine the sufficient quadratic and linear terms over actual observations.
A point update optimizes the same anchored quadratic, with gradient
$r_i[(U^\top g_i)u^\top-C_iM/2]$ in the reduced chart. For a tied coefficient
$\theta$ with $\operatorname{vec}(C_i)=L_i\theta+d_i$, accumulate
$\sum_i L_i^\top\Lambda_{C_i}L_i$ and
$\sum_i L_i^\top(\eta_{C_i}-\Lambda_{C_i}d_i)$ into its **one** owner.
A free prior or a rank-deficient design can leave directions unidentified.
Exact softmax learning retains its nonconjugate normalizer; these Gaussian
statistics belong to this particular bound and are distinct from D8's
binary-gate statistics.

With optimized anchors the local energy for fixed coefficients is

$$F_a^{\rm quad}=-H(r)-H(s)-H(q_x)-\sum_{ij}r_i s_j T_{ij}.$$

Include $-H(q_\theta)$ once per distinct incident random coefficient
variable when it belongs to the local factorization. A separate coefficient
prior enters the graph once. Apply the ordinary $+H(q_e)$ correction per
interior Forney edge; sharing through equality must preserve the single
logical entropy. These corrections are identical on both sides of the
bound at matched beliefs. The proposed energy is **above** the exact
mean-field transition energy evaluated at those beliefs. This comparison
does not certify the evidence of a general loopy Bethe graph. P-substitution,
GFE, and max-product require separate semantics and are outside this contract.

### D18.5 Accuracy at scale and handoff

Compute each row's curvature from centered weight rows, accumulating
$W_i^\top W_i/2$ for that source in drive coordinates. A fixed-parameter
sweep needs $O(K^2d^2)$ arithmetic and $O(K^2d+K^2+d^2)$ storage including
the weights. There is no source-by-destination-by-destination array.
The coefficient statistic is a structured Kronecker product; materializing
all dense per-source parameter Hessians would lose this storage bound.

At $d=16$, use only $x_1\sim N(0,1)$, with identity covariance on all
coordinates. Two live sources have equal incoming mass. One has alternating
logits $+x_1,-x_1$ repeated to fill $K$ destinations. The other has constant
zero logits. Take a uniform destination belief. Relative to the constant
source, the exact expected-log penalty is $\mathbb E\log\cosh(x_1)$ for
every even $K$. At quadrature orders 96 and 192 it is 0.37456720749 nats.
The quadratic bound charges $K/4$ nats. At $K=32$, the extra 7.62543 nats
changes that source's updated mass from 0.40744 to 0.000335. These are
stationary **source coordinates at the stated beliefs**, not frequencies of
simulated transitions.

The independent oracle exercises $K=2,3,4$ conditionals, the binary-tree
counterexamples, Gaussian quadrature, entropy accounting and finite-difference
checks of each coordinate, including tied coefficient scores. The 32-label
fixture runs in float32 and float64. Tolerances on probability sums and
Gaussian rank admission scale with dimension and dtype epsilon. Exact
categorical zeros carry zero mass and log-cavity exclusions remain negative
infinity. A zero destination belief still leaves that category in the
conditional's softmax normalizer. Empty support, invalid required moments
and nonfinite energies are failures. An improper or vacuous Gaussian cavity alone cannot supply an
expected score. [Executable oracle](../tests/test_destination_softmax_derivation.py)

### D18.6 Equal-label replication and the shifted Jensen bound (cds-1t47)

**Plain English.** Splitting each outcome into equally likely copies leaves
the evidence for its parent outcome unchanged. The construction below
preserves this property. A second test varies how strongly the Gaussian
state moves the logits. At high drive amplitude even the best shared shift
can assign a source over 200 times too little probability.

**Bound and scope.** Keep D18's fixed coefficient rows, factorized source
and destination beliefs, and proper Gaussian drive. Suppress the source
index briefly. Write $a_j=w_j^\top m+b_j$, $x=m+e$ and $e\sim N(0,S)$.
Remove the shared random logit $u^\top e$, whose expectation is zero.
Concavity of log and the exact Gaussian exponential moment give
$$
 f(a)\ \leq\ \mathbb E f(Wx+b)\ \leq\
 U(u)=\log\sum_j\exp\{a_j+\tfrac12(w_j-u)^\top S(w_j-u)\}.
$$
The lower inequality follows from convexity of log-sum-exp. Thus
$U(u)-f(a)$ is a computable upper bound on the error in a source's
normalizer, even for a feasible, partially optimized shift.

Let $LL^\top=S$ with positive-diagonal lower $L$, $h_j=L^\top w_j$ and
$v=L^\top u$. Let $p_j$ be the softmax of the corrected logits in $U$.
The gradient in $v$ is $v-\sum_j p_j h_j$, and its Hessian is
$I+\mathrm{Cov}_p(h)$. There is a unique minimizing shift, satisfying
$u=\sum_j p_jw_j$. The undamped iteration that substitutes this right-hand
side can oscillate. A line search and a stationarity check distinguish a
resolved shift from an exhausted iteration budget. Adding a common affine
logit shifts $u$ by its slope and $U$ by its value at $m$, leaving the
bounded table $T_{ij}=a_{ij}-U_i$ invariant.

**Coordinate messages and energy.** The source and destination log messages
are $Ts$ and $r^\top T$. Add the incoming log cavities on their support
and normalize there. Their zeros stay exact. A destination with zero
belief still contributes to its source's conditional denominator. The
local bounded free energy is
$-H(r)-H(s)-H(q_x)-r^\top T s$. The bound raises the exact node energy
at the *same beliefs*. Ordinary edge entropy accounting still follows
D18.4. Each source may be scored even at zero current source mass.
An absent or improper drive cannot supply these Gaussian expectations.

For an optimized shift the envelope theorem gives $\partial_m U_i=W_i^\top
p_i$ and $2\partial_S U_i=\sum_jp_{ij}(w_{ij}-u_i)(w_{ij}-u_i)^\top$.
Call the latter matrix $J_i$. The Gaussian factor's precision and
linear natural parameter at stationarity are
$$
 J=\sum_i r_i J_i,\qquad
 h=Jm+\sum_i r_i W_i^\top(s-p_i).
$$
The factor can have a singular precision on drive directions that leave
all logits unchanged. For a proper Gaussian cavity with natural parameters
$(J_0,h_0)$, the coordinate equations are
$S^{-1}=J_0+J$ and $S^{-1}m=h_0+h$. These equations require a
nonconjugate solve because $p_i$ depends on the sought moments.

There is a convex formulation of the **joint** Gaussian coordinate.
With $r,s$ fixed, minimize the sum of $\sum_i r_i[U_i-a_i^\top s]$
and
$$
 \tfrac12m^\top J_0m-h_0^\top m+
 \tfrac12\mathrm{tr}(J_0 LL^\top)-\sum_j\log L_{jj}
$$
over $m$, lower $L$ with positive diagonal, and one $v_i$ per live source.
Each corrected logit is affine in $m$ plus the squared norm of the
affine expression $L^\top w_{ij}-v_i$, divided by two. Log-sum-exp
preserves convexity of these arguments. The proper cavity supplies
strict curvature in $m,L$ and the logarithm keeps the optimum inside the
cone. The positive-mass shift subproblems are strictly convex, so the
minimizer is unique. Globalized optimization can check the objective
and both natural-coordinate residuals there. This local result gives no
global convergence guarantee for graph schedules.

**Replication.** With $n$ identical copies per destination, replicating
the original logits adds $\log n$ to each normalizer. Alternatively,
subtracting $\log n$ from each copied intercept preserves the normalizer.
Both conventions subtract $\log n$ from each copied log probability.
Splitting the destination belief evenly increases its entropy by exactly
$\log n$. With the original source belief held fixed, the absolute node
energy, source log odds, grouped destination probabilities (with equally
split incoming mass within each group), optimal shifts and Gaussian
message are invariant. Include the destination entropy to test the absolute
ledger. A source-independent constant alone establishes only an odds check.

**Accuracy decision.** These values use one standard-normal coordinate,
two active sources of equal mass and a uniform destination belief. One
source alternates $+a x,-a x$ and the other is flat. The exact penalty
relative to the flat source is $\mathbb E\log\cosh(a x)$. Symmetry makes
the optimized shift zero, giving the penalty $a^2/2$. The exact Gaussian
message precision follows by differentiating the Gaussian expectation
(Price's identity), yielding $a^2\mathbb E[\mathrm{sech}^2(a x)]/2$
after averaging over the two sources. Every cell lists exact quadrature
followed by the shifted bound. Energies are absolute nats for a
one-dimensional drive.

| Amplitude | Mass of driven source | Node free energy | Gaussian precision |
|---:|---:|---:|---:|
| 0.1 | 0.498756 / 0.498750 | −2.109598 / −2.109586 | 0.004951 / 0.005000 |
| 1 | 0.407438 / 0.377541 | −1.924802 / −1.862086 | 0.302853 / 0.500000 |
| 4 | 0.070501 / 0.000335 | −0.822580 / 1.887914 | 1.556806 / 8.000000 |

These discrepancies can grow without bound in **log odds**:
$\mathbb E\log\cosh(a x)\leq |a|\sqrt{2/\pi}$. Replication invariance
solves D18.5's label-count problem, but fixed inference under this bound
does not qualify as a general destination-softmax factor. We defer
production inference, coefficient learning and integration. The bound
remains an upper certificate for the node objective.

For $I$ sources, $K$ destinations and drive dimension $d$, a dense
covariance factorization costs $O(d^3)$. Computing all $W_iL$ costs
$O(IKd^2)$. A damped Newton shift iteration per source costs
$O(Kd^2+d^3)$ plus $O(Kd)$ per line-search trial. Grouped scalar and
Gaussian message contractions cost $O(IKd^2)$. Streaming source rows
needs $O(Kd+d^2)$ working storage in addition to the inputs and optional
$I\times K$ table. The joint Cholesky formulation uses $O(d^2+Id)$
unknowns. Its iteration count depends on conditioning and the solver.
A dense Hessian in all of those variables would require quadratic
storage in that count; the convexity proof does not require building it.

The [numerical checks](../tests/test_shifted_softmax_derivation.py)
compare quadrature and finite differences, solve the joint Gaussian
coordinate from two starting points, and retain the full entropy with
16 drive coordinates at 2, 4 and 32 labels in both working precisions.

## D19. Conditional categorical factors with several parents

### Ordinal causes

Let $Y=\max(L,Z_1,\ldots,Z_m)$. The leak $L$ and all causes are
conditionally independent given the parent states. The leak has a fixed
ordinal distribution, and each column of $T_j(k,x_j)$ gives the mass of
$Z_j=k$ at one parent state. Binary levels give Noisy-OR. Each parent gets
its own graph edge and its own block of columns.

Two independent ordinal masses $p,g$ combine as
$(p*g)_k=p_k G_k+g_k P_{k-1}$, where capital letters denote cumulative
distributions and $P_{-1}=0$. The first event assigns ties to $p$.
Contract each $T_j$ with its incoming parent message, then accumulate these
maxima, starting with the leak. The resulting distribution is the outgoing
child message. To send a likelihood $h$ backward through a maximum,
integrating the other argument with mass $p$, use
$H_k=h_k P_k+\sum_{i>k}h_i p_i$. A single reverse traversal uses the
stored prefix distributions and this identity to compute every parent
message through $T_j^T$. The implementation performs additions of masses
in log space and treats impossible events as exact zeros. It never divides
by a cumulative probability.

In plain English, keep the distribution of the largest effect seen so far.
In reverse, a candidate cause can either determine the maximum or be
overtaken by a larger effect. No combination of parent states needs its own
row. The work for child cardinality $C$ and parent cardinalities $K_j$ is
$O(C\sum_j K_j)$.

### Additive categorical logits

Write the physical conditional as a softmax over $y$ with logits
$b(y)+\sum_j W_j(y,x_j)$. Set $a_j=1/m$ and define
$h_j(y,x_j)=a_j\log\operatorname{softmax}_y(b + W_j/a_j)$.
Hölder's inequality applied to the normalizer gives
$\sum_y\prod_j u_j(y)^{a_j}\leq\prod_j(\sum_y u_j(y))^{a_j}$, with
$u_j=\exp(b+W_j/a_j)$. Consequently the potential
$\tilde f(y,x)=\exp(\sum_j h_j(y,x_j))$ is pointwise no greater than
the physical conditional. It can be subnormalized. Renormalizing it per
parent tuple would invalidate the evidence bound.

Each parent sends a sum over its own states into each child label. Adding
these log messages gives the outgoing child log likelihood. For the message
to one parent, combine the other parents' summaries and the child's cavity,
then sum over the child. Prefix and suffix sums make this linear in the
total number of table entries. In plain English, this calculation reserves
a share of the softmax normalizer for every parent. The approximation is
exact when the normalized component columns agree. Differing columns can
produce appreciable errors in both the evidence and the marginals.

### Node energy and scope

For either executable potential $f$, the local belief satisfies
$q_a=f\prod_i d_i/Z_a$ for incoming messages $d_i$. Hence its Bethe node
term is $F_a=\sum_i E_{q_i}\log d_i-\log Z_a$. The node uses the
marginals from the forward and reverse contractions and the shared ledger
retains the usual edge-entropy corrections. On a tree, Noisy-MAX recovers
$-\log Z$ exactly. With the additive potential, multiplying the pointwise
bounds and summing all assignments gives $\tilde Z\le Z$ and hence
$-\log\tilde Z\ge -\log Z$. A loopy Bethe stationary point has no
corresponding global inequality. Independent enumeration on trees and
two children sharing parents is in `tests/test_multiparent_discrete.py`.

## D20. Affine Gaussian conditionals with separate parent edges

### Eliminating each incoming cavity

Write the model as $H x=b+e$, with $H=[I,-A_1,\ldots,-A_m]$ and
$e\sim N(0,R)$. The incoming information message on role $i$ has precision
$L_i$ and natural vector $a_i$. To send to role $i$, sum the contributions
of all *other* roles in the output space. With proper incoming messages
these are $h_j=H_j L_j^{-1}a_j$ and $C_j=H_j L_j^{-1}H_j^T$. Let
$d_i=b-\sum_{j\ne i}h_j$ and $S_i=R+\sum_{j\ne i}C_j$. Integration
gives the outgoing precision $H_i^T S_i^{-1} H_i$ and natural vector
$H_i^T S_i^{-1}d_i$. An observed child contributes its value and zero
covariance. A missing child contributes no likelihood to any parent. The
child's cavity prediction still uses every parent. Exclusive prefix and
suffix sums avoid subtracting a strong recipient from its own aggregate.

A vacuous Gaussian remains flat along its unobserved directions. Diagonalize
each incoming precision in scale-balanced coordinates. Its positive axes
still give $h_j,C_j$. Stack the images of the remaining null axes into
$B$, normalizing their columns and retaining their scales in the determinant.
With $S=LL^T$, whiten by $L^{-1}$. Define $P$ as the orthogonal projector
onto the range of $L^{-1}B$. The residual precision becomes
$W=L^{-T}(I-P)L^{-1}$. An incoming flat axis with a linear natural
parameter $g$ requires a common tilt $t$ satisfying $B^Tt=g$. Incompatible
tilts have no finite convolution. Completing the noise square gives the
outgoing residual natural vector $W(d_i+S_i t)-t$. Pull it back with
$H_i^T$. When a parent has no information, only directions its transform
can move freely lose precision. For instance a flat parent controlling the
first sensor coordinate leaves an independent second coordinate informative.

### Node energy

For the ledger, include all roles in $h,S,B,W,t$ and set
$v=W(b-\sum h_j+St)-t$. Let $p$ be the dimension of the child and $N$ the
number of integrated continuous coordinates, omitting a clamped child.
Write $J$ for the joint precision of the tilted local belief. Differentiating
the Gaussian normalizer in $b$ gives the innovation mean $-Rv$ and
covariance $R-RWR$. Combining $-H(q)$ with the expected negative log
conditional therefore gives

$$
F_a=\tfrac12[(p-N)(1+\log 2\pi)+\log|R|+\log|J|
             -\operatorname{tr}(RW)+v^T Rv].
$$

The determinant lemma eliminates the proper incoming axes, and a Schur
complement eliminates the free ones. In their eigen-coordinates
$|R|\,|J|$ equals the product of the positive incoming eigenvalues times
$|S|\,|B^T S^{-1} B|$, with the squared coordinate-change determinant
restored when returning to the physical units. For proper inputs the
last determinant is one. On a singular face its factors are the nonzero
eigenvalues of $L^{-1}BB^T L^{-T}$. If their number is smaller than the
number of free incoming coordinates, the combined belief is improper and
the node energy is infinite. Numerically, QR compresses the null-direction
equations and their tilts together as each parent enters the sum. An SVD of
the whitened design determines rank using a dtype-relative tolerance on
singular values before they are squared. This preserves resolvable,
nearly parallel directions in float32. A roundoff bound on each
matrix-vector product identifies null axes annihilated by their transform.
All solves and compressed designs use output-size matrices.
For $m$ equal-width, $d$-dimensional parents, the local computation uses
$O(m d^3)$ arithmetic and $O(m d^2)$ storage. The standard edge entropy
corrections give $-\log Z$ on linear Gaussian trees.

### Independent selector effects

A factored hybrid declares a private Gaussian effect $u_j$ for each selector
$s_j$, with $p(u_j\mid s_j=k)=N(m_{jk},V_{jk})$. The child conditional is
$N(y;b+\sum_i A_i x_i+\sum_j D_j u_j,R)$. The shared continuous transforms
are fixed. Applying D3 locally to each effect uses the incoming selector
weights $w_{jk}$ to send the Gaussian with moments

$$
\bar m_j=\sum_k w_{jk}m_{jk},\qquad
\bar V_j=\sum_k w_{jk}[V_{jk}+(m_{jk}-\bar m_j)(m_{jk}-\bar m_j)^T].
$$

After this projection the affine update above supplies all forward and
backward continuous messages, including a cavity likelihood $l_j(u)$ for
each effect. The outgoing selector message at label $k$ is
$\int N(u;m_{jk},V_{jk})\,l_j(u)\,du$. It uses D3's Gaussian evidence and
keeps every exact-zero incoming selector weight excluded from its belief.
For a proper Gaussian cavity with moments $(a,C)$ the score is proportional
to $N(a;m_{jk},C+V_{jk})$. D3 also handles neutral cavities.

The energy of the represented source factor is the central affine node
term plus one D3 mixture node term and the internal Gaussian edge entropy
for each effect. In each mixture node the tilted selector responsibilities
are proportional to $w_{jk}$ times the outgoing selector score. The local
energy is $\sum_k q_k[\log q_k+
\mathrm{KL}(q(u\mid k)\Vert N(m_{jk},V_{jk}))]$. Original graph edges
keep the usual entropy corrections. In plain English, each selector can shift
and broaden the child distribution. Conditioning one selector integrates
the other effects through their Gaussian summaries. The messages and ledger
implement that specified projection. Exact enumeration of the physical
mixture can give a different energy and different marginals. At fixed $d$,
the component work and stored component parameters grow as $\sum_j K_j$.
The respective matrix costs are $O(d^3)$ and $O(d^2)$ per component.

The executable authorities in `tests/test_multiparent_gaussian.py` cover a
two-layer block posterior, rotated message algebra through a free direction,
an improper unanchored cycle, exact selector zeros, the projected and physical
mixture scores, 16 vector parents and 16 selectors. The rank regressions cover
nearly parallel free directions in float32 and a transform that annihilates
a null axis in float64.
