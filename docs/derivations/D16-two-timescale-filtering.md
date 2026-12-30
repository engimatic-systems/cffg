[← Back to Derivations Index](README.md)

# D16 — Filtering Two Categorical Timescales

| Field | Summary |
|---|---|
| **Status** | Exact filter shipped. Delayed credit derived and checked independently. |
| **Target Factor / Surface** | `RollingAgent` and the two-clock `Hierarchy` reference |
| **Objective / Bound Contract** | Exact two-rate filtering and seven-term Bethe energy ($F = -\log Z_t$). A separate conditional one-step GFE uses D05.1a stationarity. |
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

### 3. Applied controls, later evidence and ownership

Let the joint endpoint be $z=(r,x)$. Split a boundary into ordered transitions
with normalized column kernels $K_s(v\mid u)$ and following likelihood $\ell_s(v)$.
The indices $a_s,b_s$ are **applied** controls. A request or a hypothetical
plan has no likelihood here. A singleton axis suffices for an uncontrolled row.

| Transition | Kernel, zero off the indicated edges | Likelihood | Transition statistic |
|---|---|---|---|
| Fast $(r,i)\to(r,j)$ | $B_{r,a_s}(j,i)$ | $A(y_s,j)$ or 1 for a missing sensor | one at $(r,a_s,j,i)$ |
| Slow $(r,j)\to(r',j)$ | $T_{b_s}(r',r)$ | 1 on prediction, or an owned destination reading | one at $(b_s,r',r)$ |

Write $f_{s-1}(u)$ for the filtered joint before the transition. Integrate the
preceding endpoint **before** assimilating the new likelihood.

$$
d_s(v)=\sum_u K_s(v\mid u) f_{s-1}(u),\quad
R_s(u\mid v)=\frac{K_s(v\mid u) f_{s-1}(u)}{d_s(v)},\quad
f_s(v)=\frac{d_s(v)\ell_s(v)}{\sum_w d_s(w)\ell_s(w)}.
$$

Set $R_s(\cdot\mid v)=0$ when $d_s(v)=0$. A zero normalizer means infeasible
evidence, hence no posterior or publication. Nonfinite arithmetic is a
numerical failure. Log-space contractions keep structural zeros exact. Slow
reversal needs $j$ even when the requested readout later sums it out.
The diagnostic `Hierarchy.parent_statistics` sums $T(r',r)q(r,j)$ over $j$
at rollover. This is a prediction, with unit evidence and no earned slow count.

For fixed transition and observation tables through cutoff $c$, later readings
are conditionally independent of the past given the endpoint. Consequently

$$
q_{s\mid c}(u,a,v)=\mathbf 1[a=a_s]\,R_s(u\mid v)
                    \,p(z_s=v\mid y_{1:c},a_{1:c}),\qquad c\ge s.
$$

Sum out any carried coordinates absent from the parameter. The fast owner keeps
$(r,a,j,i)$ and the slow owner keeps $(b,r',r)$. A sensor contributes the actual
one-hot observation times the smoothed destination marginal. Missing emissions
contribute zero learning statistics even though their integrated costs appear
in the entropy ledger. A copied or retried observation has no second owner.

### 4. Bounded conditional statistics

For any additive statistic $H_s=\sum_{k\le s} h_k(z_{k-1},z_k)$ let
$C_s(v)=E[H_s\mid z_s=v,y_{1:s}]$. Initialize $C_0=0$. Conditioning on the
preceding endpoint gives a forward recursion and its cutoff contraction

$$
 C_s(v)=\sum_u R_s(u\mid v)\{ C_{s-1}(u)+h_s(u,v)\},\qquad
 E[H_c\mid y_{1:c}]=\sum_v f_c(v) C_c(v).
$$

For one pending event inject $h$ once, then transport it with zero increments.
A cohort can share an accumulator only when owner, frozen versions, eligibility,
cutoff and disposition agree. Summing before testing eligibility can hide
opposite changes. The same recursion transports the costs in `2. The reverse
conditional entropy contributes $E[\log R_s]$, with the conditional entropy of a
missing emission subtracted once. A normalized slow prediction adds no evidence.
Add completed period scores and the current prefix, or sum successive increments
within each period. Summing cumulative prefix scores repeats evidence.

| Quantity | Meaning |
|---|---|
| Filtered | $c=s$. A factual estimate of a transition can still be entirely predictive. |
| Smoothed | $c>s$. A later, causally delivered cue can change that estimate. Out-of-order first delivery is a separate problem. |
| Committed | An owner has accepted the statistic once at its declared cutoff. On failure retain the previous state. Later evidence cannot revise a finalized contribution. |

For one event, let $m_{ji}$ be its smoothed joint count for a fixed action
and context. If the extrinsic likelihood for a destination is constant across
the admissible alternatives given source $i$, then
$m_{ji}=K(j\mid i)\sum_k m_{ki}$. This follows by cancelling that likelihood
in Bayes' rule. The row score in softmax coordinates is precisely the difference
of those two sides. Changing source odds alone supplies no destination evidence.
Keep unresolved predictions pending and censor at expiry. Known deterministic
transitions can have path counts even when there is no free column to learn.
A sensor can be informative for a fast state yet vacuous for a slow transition.

With $N=RS$ endpoints and $D$ statistic coordinates, one cohort costs $O(ND)$
storage. Retaining $L$ future ticks for individual events at a bounded arrival
rate costs $O((L+1)ND)$, independent of lifetime. A one-tick lookahead covers the
next example. Delay its cue by one extra copy and the same cutoff omits a
$0.4$ responsibility change. There is no general decay guarantee under exact
copying. A bounded summary of frozen-kernel responsibilities does not represent
the full Bayesian distribution of unknown tables.

### 5. A delayed binary observation and the projection error

Start at 0. Request HOLD but apply PROBE with a fair destination, miss its
reading, then apply COPY and see 1 with likelihood $(0.1,0.9)$. Evidence is
$0.5$ and $F=\log 2$. PROBE's filtered probability of destination 1 is $0.5$,
rising to $0.9$ at the second cutoff. COPY receives diagonal mass $(0.1,0.9)$.
HOLD and the missing sensor receive zero. The prior-controlled transition is
never multiplied by a proposal probability.

For unknown success probability $\theta\sim\mathrm{Beta}(1,1)$ a missing
destination integrates to $\theta+(1-\theta)=1$. Variance remains $1/12$.
Adding the predicted half counts would instead give $1/16$. With the cue the
likelihood is $0.1(1-\theta)+0.9\theta$, yielding this exact posterior

$$
0.9\,\mathrm{Beta}(2,1)+0.1\,\mathrm{Beta}(1,2).
$$

A single fractional-count projection gives $\mathrm{Beta}(1.9,1.1)$.
Both predict one further success with probability $19/30$. For two successive
successes use $E[\theta^2]$. The mixture gives $7/15$ and the projection
$551/1200$, an error of $-3/400$. The variance shortfall is also $3/400$.
This error is separate from any truncation at the evidence cutoff.

### 6. Realized learning

On each accepted tick contract the current joint backwards through at most
$L$ (`credit_lag`) earlier fast steps and intervening slow rollovers. In row order
$(r,j,i)$ a fast reverse multiplies $q(r,j)$ and sums $j$ to yield the previous
joint. A slow reverse in order $(i,s,r)$ multiplies $q(s,i)$ and sums $s$.
These are the adjoints of section 4's transports, so the cutoff estimates coincide
by associativity. Storage is $O((1+L)RX(X+R))$ for $R$ regimes and $X$ fast
states, plus tables and constant-size counters. Keep finalized bridges only
until no older pending event needs them.

For a pending event, at a reading compute the section 4 score on each column.
Accept columns whose largest absolute score exceeds $64\epsilon$ times
their posterior source mass to reject cancellation at the execution dtype.
At the first qualifying cutoff, project only these columns as fractional
counts and finalize this event. The other columns contribute zero. A deterministic
column can have a path statistic without a parameter update. With no such
cutoff censor at $s+L$. This conservative numerical test can omit signals at
the scale of rounding. A sensor is scored on its own observation tick only.

For fixed periods, version $\lfloor(s-1)/P\rfloor$ freezes the period's normalized Dirichlet
means, including the outgoing slow kernel, for thickness $P$. Newly committed
counts affect the next period's kernels. The carried joint and stored reverses
keep their actual generating versions. The mean is the posterior predictive
law for one draw under the projected counts. Exponentiating expected logs
would generally give subnormalized transitions and spuriously change odds
on missing data. This is a plug-in filter with exact conditional path statistics
under those kernels, subject to the separate projection error in section 5.

For `infer="ending"` the actual count of parent transitions replaces
division by $P$. See [D26](D26-action-intervals.md#irregular-parent-transitions)
for the known-age reduction and the version at a delayed cutoff.

### 7. One-step conditional planning

Take the committed joint after any due rollover. Write its normalized regime
law as $p_r$ and its conditional fast frontier as $f_r(i)$. Within a period
$p_r\propto p_{0r} L_{r,t}$. Center the log likelihood over supported priors
before adding the log prior. Never divide the posterior by the prior.

Regime $r$ determines **both** the motion under candidate $u$ and the law
of the live preference parent $w$. Eliminate the realized source to obtain
$d_{ru}=B_{ru} f_r$ and let $e_r=E[:,r]$. For fixed $r,u$ use the
[D05.1a](D05-hybrid-gfe-epistemics.md) factorization $z(j)w(k)$ for the
next state and preference parent. With $\rho=Az$ and $h_j=H(A[:,j])$,

$$
J_{ru}=D(z\Vert d_{ru}) + D(w\Vert e_r)
       -\rho^\top\log(C) w + z^\top h + \rho^\top\log\rho .
$$

Here $A,B$ are the active predictive tables. The live update
$w\propto e_r\exp(\log(C)^\top\rho)$ responds to the candidate.
`Forecast.terms` records the two KL terms, extrinsic and epistemic terms,
the composite's $-H(z),-H(w)$ and the two edge corrections $H(z),H(w)$.
Eliminating the prefix preserves the objective because its conditional
posterior given the endpoint realizes equality in the KL chain rule.
The conditional solver certifies stationarity on its selected support.
It does not guarantee a global optimum.

The upward predictive message is $-J_{ru}$ in log space. Varying a regime
law $s$ separately for each candidate gives

$$
S_u=\min_s \left[D(s\Vert p)+\sum_r s_r J_{ru}\right]
   =-\log\sum_r p_r e^{-J_{ru}},\qquad
s_{r|u}=p_r e^{-J_{ru}+S_u}.
$$

Substitution leaves a nonnegative KL to this minimizing law. Applying the
same identity with the uniform prior on $U$ commands gives
$q_u\propto e^{-S_u}$ and $F_{\rm plan}=\log U-\log\sum_u e^{-S_u}$.
`regime_kl` and `action_kl` expose these two costs. Only supported branches
contribute. An excluded candidate has infinite cost. If all candidates
fail, distinguish empty joint support from empty variational support.

The forecast never writes $s$, $z$, $w$ or $q$ into the realized boundary.
Only the reported primitive and delivered observations enter sections 1–6.
The test graph contains an untouched physical history and a separate full
prefix per candidate and regime. Its clamped branch costs equal
$-\log p(\mathrm{history},r)+J_{ru}$ at the same stationary solution.
This identifies each message without training from a predictive reply.

## Scope & Executable Anchors

- `tests/test_context_planning.py` checks the two ledgers, applied overrides, frozen kernels, delayed credit, context reversal and the next decision against one explicitly unrolled template.
- `tests/test_two_rate_credit.py` compares applied moves, pending slow transitions, signed period scores and both schedules of a joint unrolling at the same cutoffs. It also tests mid-period restore and sibling failure.

- **Hostile-input invariants:** Regimes with zero prior or zero emission likelihood retain exact zero posterior mass without `0 * (-inf)` NaNs; long periods with tiny emission likelihoods remain underflow-safe via log-space $\log L_{r,t}$ accumulation.
- **Executable verification:**
  - `tests/test_delayed_credit.py` checks the applied-action path law, sensor masks, rollover reversal, bounded statistics, prior variance and predictive projection error against enumeration and native unrolling.
  - `tests/test_hierarchy.py` — `test_joint_every_term_entropies_and_correlation_across_periods` verifies all seven individual ledger terms, joint rollover correlations, and missing emissions against exhaustive path enumeration across multiple slow periods in float32 and float64; sibling tests verify zero-support regimes, iteration budgets, and deep log-likelihood periods in float32.
