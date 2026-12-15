[← Back to Derivations Index](README.md)

# D01 — Dynamics Curiosity: P-Substitution on Transition Nodes

| Field | Summary |
| :--- | :--- |
| **Target Factor / Solver** | `transition_mixture` ($p(z' \mid z, u, B)$) with P-substitution on $\mathcal{P} = \{z'\}$ and Dirichlet beliefs over $B$; plus changepoint transition learning (`change_hazard`). |
| **Approximation / Exactness** | Exact node-local Generalised Free Energy (GFE) on $\tilde{q}(z', z, u, B) = q(z, u)q(B)p(z' \mid z, u, B)$; exact mean and variance-trace moment projection for changepoint mixtures. |
| **Bound Direction** | Optimistic upper bound on single-step realizable B-information gain ($I(y; B \mid z, u) \le I(z'; B \mid z, u)$ by data processing); projected changepoint novelty has no fixed bound direction relative to the uncollapsed mixture. |
| **Code & Test Anchors** | `tests/test_b_epistemics.py`, `tests/test_transition_change_derivation.py` |

## Plain-English Intuition

In standard discrete Active Inference implementations (such as `pymdp`), transition-model curiosity ("B-novelty") is added to policy scoring by hand: an out-of-graph penalty or `spm_wnorm` bonus rewards visiting low-count state-action pairs. Bolting an external bonus onto policy scores breaks a core CFFG invariant: every convergence check, model comparison, and policy score must arise as a stationary point of one variational free-energy ledger. Worse, omitting transition curiosity is not merely neutral—standard Variational Message Passing (VMP) drives transitions with digamma expectations $\mathbb{E}[\log B]$, which actively penalize low-count Dirichlet columns and make plain inference ambiguity-*averse*.

LAIF derives observation curiosity from a single variational constraint: **P-substitution**. Because a future variable has not been observed yet, pinning the node's conditional belief to the generative prediction ($q(x \mid z) := p(x \mid z)$) converts surprise into *expected* surprise, from which mutual information emerges automatically. Applying the identical P-substitution constraint to the transition factor $p(z' \mid z, u, B)$ under a Dirichlet belief $q(B)$ turns the node's local free energy into negative joint entropy minus mutual information:

$$G_{\mathrm{tm}}[q(z, u)] = -H[q(z, u)] - I_{\tilde{q}}\big(z'; (z, u), B\big)$$

By the chain rule, $I(z'; (z, u), B)$ splits into **state-transition information** $I(z'; (z, u))$ and **parameter novelty** $\mathbb{E}_{q(z,u)}[I(z'; B \mid z, u)]$. By Dirichlet–categorical conjugacy, that novelty term equals—in exact nats—the expected KL divergence between tomorrow's updated $B$-posterior and today's prior. Stationarity over $q(z, u)$ yields the exact same fixed-point shape as the LAIF Part II Corollary 1 observation solver, except over the joint $(z, u)$ simplex and facing an *interior* downstream message $\mu_{\mathrm{down}}(z')$, which requires sending the cavity $\log q_w(z') - \mu_{\mathrm{down}}(z')$ on the output edge. Because $z'$ is latent and observed only through $y$, scoring $I(z'; B \mid z, u)$ prices information as if $z'$ were revealed directly—an optimistic data-processing upper bound that becomes tight when sensors identify the state.

When transition laws themselves can jump over time (`D01a`), uniform count discounting erodes well-confirmed transitions even when data agrees with them. Instead, modelling a per-column Bernoulli reset hazard $h$ at committed observation boundaries compares the marginal data likelihood of keeping accumulated counts against resetting to the base prior, then projects the two-component posterior back onto a single Dirichlet matching both mean and total variance.

## Formal Derivation & Update Rules

### D01.1 P-Substituted Transition GFE and Message Rules

**Setting.** Consider a discrete CFFG factor $a$ with $f(z', z, u, B) = p(z' \mid z, u, B)$ for $z', z \in \{0, \dots, K-1\}$ and $u \in \{0, \dots, U-1\}$, paired with a mean-field Dirichlet belief $q(B) = \prod_{u,z} \mathrm{Dir}(B_u[:, z] \mid \alpha_u[:, z])$ held fixed within an inference sweep. Denote incoming log-messages on the three structural edges by $\mu_{\mathrm{in}}(z)$, $\mu_e(u)$, and $\mu_{\mathrm{down}}(z')$. Let $\bar{B} = \mathbb{E}_{q(B)}[B]$, and for any Dirichlet column $\alpha$ with concentration sum $\alpha_0 = \sum_{z'} \alpha_{z'}$, define the expected conditional entropy:

$$\hat{h}(z, u) := -\sum_{z'} \mathbb{E}_{q(B)}\big[B_{z',z,u} \log B_{z',z,u}\big] = -\sum_{z'} \frac{\alpha_{z'}}{\alpha_0}\big(\psi(\alpha_{z'} + 1) - \psi(\alpha_0 + 1)\big)$$

**Substituted Joint and Objective.** P-substitution on $\mathcal{P} = \{z'\}$ constrains the node belief to

$$\tilde{q}(z', z, u, B) := q(z, u)\, q(B)\, p(z' \mid z, u, B)$$

and replaces the substituted variable's log-belief in the entropy term by its predicted marginal $q_w(z') := \sum_{z,u} q(z, u)\, \bar{B}_u[z', z]$:

$$G_{\mathrm{tm}}[q(z, u)] = \mathbb{E}_{\tilde{q}}\big[\log q_w(z') + \log q(z, u) - \log p(z' \mid z, u, B)\big]$$

**Proposition 1 (Closed-Form Node GFE).**

$$G_{\mathrm{tm}}[q(z, u)] = -H[q_w] + \mathbb{E}_{q(z,u)}[\hat{h}] - H[q(z, u)]$$

*Proof.* Under $\tilde{q}$, the $z'$-marginal is $\sum_{z,u} q(z,u)\mathbb{E}_{q(B)}[p(z' \mid z, u, B)] = q_w(z')$, so $\mathbb{E}_{\tilde{q}}[\log q_w(z')] = -H[q_w]$. Next, $-\mathbb{E}_{\tilde{q}}[\log p(z' \mid z, u, B)] = \mathbb{E}_{q(z,u)}[\hat{h}]$, and $\mathbb{E}_{\tilde{q}}[\log q(z, u)] = -H[q(z, u)]$. $\square$

**Proposition 2 (Epistemic Decomposition).**

$$G_{\mathrm{tm}}[q(z, u)] = -I_{\tilde{q}}\big(z'; (z, u), B\big) - H[q(z, u)], \qquad I\big(z'; (z, u), B\big) = I\big(z'; (z, u)\big) + \mathbb{E}_{q(z,u)}\big[I(z'; B \mid z, u)\big]$$

*Proof.* Under $\tilde{q}$, $H[z'] = H[q_w]$ and $H[z' \mid (z, u), B] = \mathbb{E}_{q(z,u)}[\hat{h}]$, so $I(z'; (z, u), B) = H[q_w] - \mathbb{E}_{q(z,u)}[\hat{h}]$. Substituting into Proposition 1 and applying the mutual-information chain rule yields the decomposition. $\square$

**Proposition 3 (Novelty as Expected Bayesian KL Update).** For column $\alpha = \alpha_u[:, z]$:

$$I(z'; B \mid z, u) = H\big[\bar{B}_u[:, z]\big] - \hat{h}(z, u) = \mathbb{E}_{z' \sim \bar{B}_u[:, z]}\!\Big[\mathrm{KL}\big(\mathrm{Dir}(\alpha + e_{z'}) \parallel \mathrm{Dir}(\alpha)\big)\Big] \ge 0$$

*Proof.* Under $\tilde{q}$, $H[z' \mid z, u] = H[\bar{B}_u[:, z]]$ and $H[z' \mid z, u, B] = \hat{h}(z, u)$. Mutual information equals expected posterior-to-prior KL divergence, and Dirichlet–categorical conjugacy gives $q(B_u[:, z] \mid z') = \mathrm{Dir}(\alpha + e_{z'})$. Nonnegativity follows from Jensen's inequality. $\square$

**Proposition 4 (Stationarity, Fixed Point, and Cavity Messages).** Coupling incoming messages to the node marginals (where P-substitution pins the $z'$-marginal to $q_w$) yields the Lagrangian:

$$\mathcal{L}[q] = G_{\mathrm{tm}}[q] - \sum_{z,u} q(z, u)\big(\mu_{\mathrm{in}}(z) + \mu_e(u)\big) - \sum_{z'} q_w(z')\,\mu_{\mathrm{down}}(z') + \lambda\!\left(\sum_{z,u} q(z, u) - 1\right)$$

Setting $\partial \mathcal{L} / \partial q(z, u) = 0$ via $\partial(-H[q_w])/\partial q(z, u) = \sum_{z'} \bar{B}_u[z', z](\log q_w(z') + 1)$ gives the joint fixed point:

$$\bar{q}(z, u) = \mathrm{softmax}_{z,u}\big(\rho(z, u) + \mu_{\mathrm{in}}(z) + \mu_e(u)\big), \qquad \rho(z, u) = \sum_{z'} \bar{B}_u[z', z]\big(\mu_{\mathrm{down}}(z') - \log q_w(z')\big) - \hat{h}(z, u)$$

Solving this $(K \cdot U)$-logit system via gauge-reduced Newton costs $O((K \cdot U)^3)$ per factor per sweep. Outgoing log-messages and node energy follow directly:

| Target | Formula | Notes |
| :--- | :--- | :--- |
| **To `selector` ($u$)** | $\mu_{\mathrm{to\_sel}}(u) = \mathrm{logsumexp}_z\big(\bar{\rho}(z, u) + \mu_{\mathrm{in}}(z)\big)$ | Drops own incoming $\mu_e(u)$ |
| **To `in` ($z$)** | $\mu_{\mathrm{to\_in}}(z) = \mathrm{logsumexp}_u\big(\bar{\rho}(z, u) + \mu_e(u)\big)$ | Drops own incoming $\mu_{\mathrm{in}}(z)$ |
| **To `out` ($z'$)** | $\mu_{\mathrm{to\_out}}(z') = \log q_w(z') - \mu_{\mathrm{down}}(z') + \mathrm{const}$ | Interior cavity so $\mathrm{softmax}(\mu_{\mathrm{to\_out}} + \mu_{\mathrm{down}}) = q_w$ |
| **Node GFE Ledger** | $G_{\mathrm{tm}}(\bar{q}) = \sum_{z'} q_w \log q_w + \sum_{z,u} \bar{q}\hat{h} + \sum_{z,u} \bar{q}\log \bar{q}$ | Direct Proposition 1 evaluation |

*Numerical & ledger invariants:*
- **Zero-support masking on `out`:** Where $q_w(z') = 0$, the outgoing cavity remains $-\infty$ (exact zero); $q_w(z') > 0$ facing $\mu_{\mathrm{down}}(z') = -\infty$ is structurally infeasible.
- **No downstream double-counting:** The node ledger must evaluate Proposition 1 directly rather than $-\bar{q}^\top \bar{\rho} - H[\bar{q}]$, which equals $G_{\mathrm{tm}}(\bar{q}) - \mathbb{E}_{q_w}[\mu_{\mathrm{down}}]$ and would double-count the downstream coupling already charged by the downstream node and interior edge entropy.

**Proposition 5 (Consistency and Satiation).**
1. *Existence:* $T(q) = \mathrm{softmax}(\rho(q) + \mu_{\mathrm{in}} \oplus \mu_e)$ is continuous on the $(K \cdot U)$-simplex, guaranteeing at least one fixed point by Brouwer's theorem.
2. *Observation reduction:* Dropping $u$, replacing $\bar{B} \to \bar{A}$, and setting $\mu_{\mathrm{down}} = \log c$ (an exterior absorbed goal) recovers LAIF Part II Corollary 1 identically.
3. *Satiation:* As $\alpha_0 \to \infty$, $\psi(\alpha_{z'} + 1) - \psi(\alpha_0 + 1) \to \log(\alpha_{z'}/\alpha_0)$, so $\hat{h}(z, u) \to H[\bar{B}_u[:, z]]$ and $I(z'; B \mid z, u) \to 0$: fully learned dynamics generate zero parameter curiosity.

**Proposition 6 (Data-Processing Bound).** Conditional on $(z, u)$, observations obey the Markov chain $B \to z' \to y$, so $I(y; B \mid z, u) \le I(z'; B \mid z, u)$ with equality iff $y$ uniquely determines $z'$.

---

### D01a — Learning a Transition That Can Change (`change_hazard`)

**Clock and Reset Model.** Let $\theta$ be one column of a transition block configured with hazard $h \in [0, 1]$. At each physically committed observation boundary for that block, an independent Bernoulli indicator resets $\theta \sim \mathrm{Dir}(a_0)$ with probability $h$ and retains the carried $\mathrm{Dir}(a)$ with probability $1 - h$:
- All columns in the declared block share the boundary clock (unobserved columns advance in prediction; repeated planning queries read the forecast without advancing the clock; tied factors at one boundary share one draw and pool counts).
- Both $a$ and $a_0$ must be finite and strictly positive on the same declared support face (excluded entries remain exact zeros; positive counts outside the face, empty faces, or invalid hazards fail loudly).

**Two-Branch Power-Likelihood Update.** Given event outcome counts $C$ on the active simplex face, set branch priors $(a_0^{\mathrm{br}}, a_1^{\mathrm{br}}) = (a, a_0)$ with prior weights $(\pi_0, \pi_1) = (1 - h, h)$. Integrating $\prod_j \theta_j^{C_j}$ yields the two-component Dirichlet mixture:

$$Z_b = \frac{B(a_b^{\mathrm{br}} + C)}{B(a_b^{\mathrm{br}})}, \qquad w_b = \frac{\pi_b Z_b}{\sum_{c \in \{0,1\}} \pi_c Z_c}, \qquad q_{\mathrm{mix}}(\theta) = \sum_{b \in \{0,1\}} w_b\, \mathrm{Dir}\big(\theta \mid a_b^{\mathrm{br}} + C\big)$$

where $B(\alpha) = \frac{\prod_j \Gamma(\alpha_j)}{\Gamma(\sum_j \alpha_j)}$ is the multivariate Beta function over supported entries. With fractional expected counts $C$, this defines a power-likelihood update.

**Mean and Variance-Trace Projection.** To maintain $O(K)$ state per column instead of growing a component per historical step, collapse $q_{\mathrm{mix}}$ to a single $\mathrm{Dir}(a_{\mathrm{new}})$ matching its mean $m$ and total variance trace $V = \sum_j \mathrm{Var}(\theta_j)$. With $d_b = a_b^{\mathrm{br}} + C$ and $A_b = \sum_j d_{bj}$:

$$m_b = \frac{d_b}{A_b}, \qquad m = \sum_b w_b m_b, \qquad T_b = \sum_j m_{bj}(1 - m_{bj})$$

$$V = \sum_b w_b \!\left(\frac{T_b}{A_b + 1} + \|m_b - m\|_2^2\right), \qquad \kappa = \frac{1}{V} \sum_b w_b \frac{A_b T_b}{A_b + 1}, \qquad a_{\mathrm{new}} = \kappa m$$

*Boundary and novelty semantics:*
- Endpoints return $a + C$ directly at $h = 0$ (stationary learning) and $a_0 + C$ at $h = 1$ (full reset). A singleton face is deterministic (zero novelty) and uses $\sum_j a_{0j}$ as its canonical concentration. Setting $C = 0$ forecasts the *next* step from committed carry so the hazard applies once per physical boundary.
- Matching the trace preserves the one-step predictive mean $m$, whereas the uncollapsed mixture novelty $H(m) - \sum_b w_b \mathbb{E}_{\mathrm{Dir}(d_b)}[H(\theta)]$ depends on higher moments. Consequently, projected novelty can sit either above or below the full-history mixture novelty (e.g., for $a_0 = (1, 1)$, $a = (8, 2)$, $h = 1/4$, observing outcome 2 raises reset weight to $5/11$ with exact vs. projected novelty $0.16490$ vs. $0.16721$ nats; after sequence $2, 1, 2, 2$, exact vs. projected novelty becomes $0.12688$ vs. $0.10978$ nats).

## Scope & Executable Anchors

- **GFE Ledger Scope:** Models containing P-substituted transition composites optimize Generalised Free Energy; unlike pure BFE graphs, the stationary value is a planning score rather than $-\log Z$.
- **Transition Curiosity (`tests/test_b_epistemics.py`):**
  - `test_novelty_identity` verifies Proposition 3 against expected Dirichlet KL to $10^{-8}$.
  - `test_fixed_point_satisfies_its_equation`, `test_out_edge_cavity_reconstructs_substituted_marginal`, `test_energy_is_direct_node_local_gfe`, and `test_two_composite_chain_matches_constrained_objective` pin Proposition 4 messages, interior cavities, and coupled ledgers.
  - `test_novelty_channel_prefers_unexplored_action` and `test_agent_curiosity_decays_with_experience` verify ambiguity-aversion repair and $1/\text{count}$ curiosity decay.
- **Changepoint Transitions (`tests/test_transition_change_derivation.py`):** Verifies rational reset-history enumeration, beta-quadrature mixture entropy and fractional power-likelihoods, hazard endpoints $h \in \{0, 1\}$, singleton/zero-support faces, missing observations, and 64-outcome scaling.
