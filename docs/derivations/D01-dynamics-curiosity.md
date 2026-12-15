[← Back to Derivations Index](README.md)

# D1 — Dynamics curiosity: P-substitution on the transition node (cff-fk2u)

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
