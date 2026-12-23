[← Back to Derivations Index](README.md)

# D16 — Filtering Two Categorical Timescales

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `Hierarchy` two-clock categorical runtime |
| **Objective / Bound Contract** | Exact two-rate Bayesian filtering and exact 7-term region-tree Bethe free energy ($F = -\log Z_t$) |
| **Code & Test Anchors** | `tests/test_hierarchy.py` (`test_joint_every_term_entropies_and_correlation_across_periods`) |

## Plain-English Intuition

When a single slow categorical regime $r$ governs an entire period of fast state transitions $x_0, x_1, \dots, x_t$ and sensor readings $y_1, \dots, y_t$, message passing between the two clocks must obey two exactness rules:
1. **No prior double-counting upward.** The fast child region must report only the conditional data likelihood $L_{r,t} = p(y_{1:t} \mid r)$ for each candidate regime — excluding the slow prior $p(r)$, which the parent clock already holds.
2. **Joint rollover across period boundaries.** At the end of a slow period, advancing the slow regime through $T(r', r)$ must transform the *joint* boundary belief $q(r, x_t)$ rather than resetting $x_t$ to an unconditional marginal; otherwise, regime-specific fast-state localization learned during the period is erased.

Tracking normalized per-regime fast filters alongside cumulative log-likelihoods computes both the exact joint boundary posterior and the exact seven-term region-tree Bethe free energy $F = -\log Z_t$ in $O(R \cdot S^2)$ per tick without storing historical path lists.

## Formal Derivation & Update Rules

### 1. Regime-Conditioned Fast Filter and Joint Rollover

Let a slow period begin with factorized or rolled-over joint prior $p(r)\,d_r(x_0)$ ($\sum_r p(r) = 1$, $\sum_i d_r(i) = 1$), regime-specific fast transition matrix $B_r(j, i) = p(x_t = j \mid x_{t-1} = i, r)$, and emission likelihood $A(y, j) = p(y \mid x = j)$ (replacing $A(\text{missing}, j) \equiv 1$ when $y_t$ is unobserved).

Initialize $f_{r,0} = d_r$ and $L_{r,0} = 1$ ($\log L_{r,0} = 0$). Upon receiving reading $y_t$ at fast tick $t \ge 1$, update each regime slice $r$:

$$
v_r(j) = A(y_t, j)\sum_i B_r(j, i)\,f_{r,t-1}(i), \qquad
s_r = \sum_j v_r(j), \qquad
f_{r,t} = \frac{v_r}{s_r}, \qquad
L_{r,t} = L_{r,t-1}\,s_r.
$$

The runtime accumulates $\log L_{r,t} = \log L_{r,t-1} + \log s_r$ in log space and assigns exact zero posterior mass to any regime with $s_r = 0$. With marginal data evidence $Z_t = \sum_r p(r)\,L_{r,t}$, the exact joint posterior over the slow regime and current fast state is

$$
q_t(r, j) = \frac{p(r)\,L_{r,t}\,f_{r,t}(j)}{Z_t}.
$$

At a slow-clock boundary with transition matrix $T(r', r) = p(r_{\text{next}} = r' \mid r)$, the rolled-over start-of-period joint prior before the next fast step is

$$
q_{\text{rollover}}(r', j) = \sum_r T(r', r)\,q_t(r, j) = p_{\text{next}}(r')\,d'_{r'}(j).
$$

### 2. Seven-Term Region-Tree Bethe Free Energy

Let $W$ collect the fast state trajectory $x_{0:t}$ together with any unobserved emission variables. Over the two-region tree (the slow-regime prior region and the fast-period trajectory region, joined across separator $r$), the variational free energy $F = \mathbb{E}_q[\log q(r, W) - \log p(r, W, y_{1:t})]$ decomposes into seven auditable ledger contributions:

$$
\begin{aligned}
F &= \underbrace{D_{\mathrm{KL}}\!\left(q(r)\,\|\,p(r)\right)}_{\text{(1) slow prior KL}}
   + \underbrace{\mathbb{E}_q[-\log d_r(x_0)]}_{\text{(2) initial fast state}}
   + \underbrace{\sum_{\tau=1}^t \mathbb{E}_q[-\log B_r(x_\tau, x_{\tau-1})]}_{\text{(3) fast transitions}}
   + \underbrace{\sum_{\tau=1}^t \mathbb{E}_q[-\log A(y_\tau, x_\tau)]}_{\text{(4) observed/latent emissions}} \\
  &\quad - \underbrace{H_q(W \mid r, x_t)}_{\text{(5) past path conditional entropy}}
   - \underbrace{H_q(r, x_t)}_{\text{(6) current joint endpoint entropy}}
   + \underbrace{H_q(r)}_{\text{(7) shared regime separator}}
   = -\log Z_t.
\end{aligned}
$$

For any missing reading $y_\tau$, its expected negative log emission in (4) cancels its conditional emission entropy inside (5) identically. Conditioning the accumulated path expectations from $t - 1$ on the new endpoint $x_t$ updates terms (2)–(5) recursively in closed form without enumerating $O(S^t)$ paths. Before committing updated clocks and sufficient statistics, the runtime verifies that the seven-term ledger sum matches the independent log-partition reduction $-\log Z_t$.

### 3. Controlled transitions and learning

Conditioning on executed action $u_t$ selects the corresponding slice
$B_{u_t,r}$. For the fast clock add
$q_t(r,x_t)p(x_{t-1}|r,x_t,y_{1:t-1},u_t)$ to that slice alone.
At the boundary add $T(r',r)q_t(r)$ to the slow counts once. Both have unit
total mass. Each declared Dirichlet posterior supplies its normalized
one-draw predictive distribution at its next clock. This is online
fractional-count learning, with exact filtering conditional on the sequence
of tables used. It does not smooth past parameter updates.

A one-step native child plan sets its joint state prior to
$q_t(r,x)\propto p(r)L_{r,t}q_t(x|r)$ after any scheduled rollover.
The context-preserving action matrix has blocks $B_{u,r}$ on its diagonal.
This transfers the fast likelihood exactly once, even for a point prior.
A missing tick has $L_{r,t}=L_{r,t-1}$ on every reachable regime.

`tests/test_hierarchy_coupled.py` checks this against a three-event unrolled
graph. Its separate hybrid window broadcasts one slow variable to two fast
controlled mixture sensors with latent Gaussian preferences. Changing the
first preference changes the slow posterior and the second action through
the same bidirectional template.

## Scope & Executable Anchors

- **Hostile-input invariants:** Regimes with zero prior or zero emission likelihood retain exact zero posterior mass without `0 * (-inf)` NaNs; long periods with tiny emission likelihoods remain underflow-safe via log-space $\log L_{r,t}$ accumulation.
- **Executable verification:**
  - `tests/test_hierarchy.py` — `test_joint_every_term_entropies_and_correlation_across_periods` verifies all seven individual ledger terms, joint rollover correlations, and missing emissions against exhaustive path enumeration across multiple slow periods in float32 and float64; sibling tests verify zero-support regimes, iteration budgets, and deep log-likelihood periods in float32.
