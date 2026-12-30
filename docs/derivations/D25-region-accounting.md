[← Back to Derivations Index](README.md)

# D25 · Free energy when regions sleep, move or return

| Field | Summary |
|---|---|
| Status | Research derivation for `cwp-v9kp`. The runtime capabilities remain open. |
| Question | Can we change how often a region runs or where it lives without changing what the graph believes or owes? |
| Exact domain | Finite ordinary trees at calibrated beliefs, normalized conditional branches, fixed observations and declared action history. Natural logs. |
| Limits | Constrained families, loops, shared parameters and P-substitution require separate proofs. A counterexample below rules out a universal cached scalar. |
| Anchors | [Node rules](../../src/cffg/kernels/rules.py), [interior edge corrections](../../src/cffg/vm/ledger.py), [D02](D02-exponential-family-contract.md), [D01](D01-dynamics-curiosity.md) |

## 1. What changed?

| Operation | Ledger consequence |
|---|---|
| Reuse work, change storage or defer a numerical update | The same logical objective still owns every term. Revalidate inputs, boundary beliefs, scales, constraints and residuals. A skipped update supplies no convergence evidence. |
| Choose future sensing or command times | Condition on the actual control history. Carry elapsed dynamics and any evidence of survival or stopping. Compare to a reference with the same timing law. |
| Infer a cut or relevance variable inside the model | Its prior, conditional transitions, evidence and entropy remain in the objective, including on paths that end. |
| Edit the model or window | Identify both targets and map surviving owners. Report each score in its own scope. A difference across targets cannot establish solver convergence. |

Let $v_o$ be a **signed** term attached to one logical owner. Ordinary
node $a$ owns $F_a=E_{q_a}[\log q_a-\log f_a]$. Each internal Forney
edge owns $+H(q_e)$ once. A substituted node uses its specified expectation.
For two finite evaluations, partition the owner sets into added $A$, removed
$D$ and kept $K$. Subtraction gives

$$
F'-F=\sum_{o\in A}v'_o-\sum_{o\in D}v_o+
      \sum_{o\in K}(v'_o-v_o).
$$

Keep a map from a replacement to the terms it discharges. Invalidate kept
terms touched by a new boundary or parameter even when the stored message
is unchanged. A physical move at the same solution must give zero net change.
A later reading can change the score. Evaluate each solve or planning window
on its own ledger. Adding successive overlapping free energies counts the
same evidence repeatedly.

## 2. A tree attached by one edge

Let $x$ be the cut edge and $y$ all other variables of a connected tree
$R$, including free ends. Only edges with both endpoints in $R$ receive
internal entropy corrections. Write $f_R(x,y)=\prod_{a\in R} f_a$, $L(x)=\sum_y f_R(x,y)$.
**Exclude the incoming outside message**, including its prior. On $L(x)>0$
the conditional is $p_R(y\mid x)=f_R(x,y)/L(x)$.

For consistent tree marginals the reconstructed joint is the product of
node beliefs divided by each internal edge belief once, on positive support.
Taking its expected log gives the negative joint entropy. Split it at the cut,
holding the shared cut marginal $q(x)$ fixed.

$$
\begin{aligned}
\sum_{a\in R} F_a+\sum_{e\ {\rm internal\ to}\ R}H(q_e)
 &= E_{q(x,y)}[\log q(x,y)-\log f_R(x,y)]\\
 &= -H(q)-E_q\log L(x)
 + E_q D_{\rm KL}\!\left(q(y\mid x)\Vert p_R(y\mid x)\right).
\end{aligned}
$$

At the exact conditional solution the KL vanishes. A unary factor $L$ has
precisely the first two terms. Its cut edge still owns $+H(q)$, cancelling
the first term once. The outward message is proportional to $L$, and the
remaining boundary functional is $-E_q\log L$. Thus the factor preserves
the value **and** the dependence on the outside belief. Interior readouts
can be recovered from $q(x)p_R(y\mid x)$. A transient or restricted
conditional need not have zero KL.

If the stored factor is $\widehat L=L/C$, $C>0$, then

$$F_{\rm original}=F_{\rm normalized}-\log C.$$

Either retain $L$ or book the missing scale once. On restoration discharge
the replacement and its scale as the original owners resume. A full archived
score **plus** the replacement duplicates work. If $C$ depends on a parameter,
its derivative and value matter. For a positive smooth interior,
$\partial_\theta\log L=E_{p_R(y\mid x)}\partial_\theta\log f_R$ by differentiating
the sum. Retain the corresponding conditional statistics or reconstruct them
before learning. Recompute for a changed parameter. For example, replacing
the constant $1/2$ sensor below with $\theta\in(0,1)$ leaves the normalized
factor and posterior unchanged. The evidence cost still has derivative
$-1/\theta$, lost if scale is discarded.

| Check | Expected result |
|---|---|
| Prior $(1/2,1/4,1/4)$ and two conditionally independent likelihoods $(0,1/2,1)$ and $(1/2,1/2,1/2)$ | $L=(0,1/4,1/2)$, $C=\sum L=3/4$, $Z=3/16$, posterior $(0,1/3,2/3)$. Normalizing alone gives $\log 4$. Restoring scale gives $\log(16/3)$. |
| Constant likelihood $\epsilon>0$ | Beliefs do not change. The contribution $-\log\epsilon$ survives every eviction. Losing it would reward hiding surprise. |
| Identity factor with a free far end | Outgoing likelihood is constant. Move $q$ from uniform binary to a point. Keeping the old node term $-\log 2$ while updating its cut entropy to zero invents a decrease of $\log 2$. |
| Structural zero | Preserve exact zero. Positive mass there is infeasible. If the intersection with outside support is empty, report contradiction before normalization or any finite delta calculation. |

## 3. Gates, elapsed time and segment boundaries

Use one joint cut $s$ with one $+H(q(s))$ correction. It includes retained
state and relevant history. A declared selector
$b$ has normalized prior $\pi_b(s)$ and nonnegative branch likelihood
$L_b(s)$ after exact conditional elimination. Give each inactive branch a
normalized law of total mass one, for example a single inactive value.
An unconstrained constant factor on $m$ unused states instead contributes
mass $m$ and biases selection. Retained historical observations still count.

For fixed $q(s)$ and $w_b=q(b\mid s)$ the increment after the cut correction is

$$
\begin{aligned}
E_{q(s)}\sum_b w_b\log\frac{w_b}{\pi_b L_b}
 &= E_{q(s)}\left[D_{\rm KL}(w\Vert w^*)-\log Z_s\right],\\
 Z_s&=\sum_b \pi_b L_b,\qquad w_b^*=\pi_b L_b/Z_s .
\end{aligned}
$$

Insert $w^*$ inside the log for $Z_s>0$. If $Z_s=0$, the conditional is
undefined and any positive $q(s)$ there gives infinite cost. The
selector entropy is conditional and occurs once. With equal priors and
constant likelihoods $1/4$ and $1$, the posterior is $(1/5,4/5)$ and the
cost is $\log(8/5)$. Separately normalizing away the branch scales makes
both choices equally likely. Splitting a dormant state into two normalized
copies must leave this result unchanged.

For a segment cut, choose continuation or reset from the declared hazard.
Writing $s'$ for the successor and $o$ for the report, use

$$
K(s',b\mid s,u)=\pi_b(s,u)\,T_b(s'\mid s,u),\qquad
L_b(s,u)=\sum_{s'}T_b(s'\mid s,u)\,p(o\mid s,s',b,u).
$$

Each $T_b$ sums to one. A reset draws the new transient state and preserves
the specified joint law of continuing variables. It does not observe the old
transient. With no evidence and normalized transitions each $L_b=1$.
Known survival can be evidence. A forced intervention fixes the gate without
charging it as an observation. For multiple processes use a joint index for
the admissible cuts. Their posteriors can be correlated even with independent
hazards. A posterior over earlier cuts may change while earlier actions stay fixed.

For a gap, sum over all intervening paths with their applied controls, transition
laws and any evidence. At zero elapsed dynamics the propagation is the identity.
A fresh report may still update the posterior. A missing measurement has unit
likelihood only under ignorable missingness. Model informative silence.
Skipping computation cannot erase an interval of survival evidence.

**An endogenous clock.** Let $h$ be the observations already counted and
$a=g(h)$ the next scheduled time. Given $h$, observing our own chosen $a$
has conditional probability one, so its extra cost is zero. In contrast, if
an external arrival at time $a$ is more likely under one state, include
$p(a\mid s,h)$ once. For a fair binary state and arrival probabilities
$0.9$ and $0.1$, the arrival makes the first state $0.9$ likely and adds
$\log 2$ in evidence cost. A second flag derived from that same arrival
changes neither figure. A forced wake leaves the prior alone.

## 4. More than one cut

A valid sufficient interface retains every coupling to the outside, including
shared parameters and identities. An ordinary joint likelihood over $S=(x_1,\dots,x_k)$
may be needed even if all individual marginals agree. Moreover, when one
*actually regroups* several edge corrections into a joint correction, their
difference (separate minus joint, with $q_i$ the marginals of $q_S$) is

$$
\sum_i H(q_i)-H(q_S)=D_{\rm KL}\!\left(q_S\Vert\prod_i q_i\right).
$$

Expanding the log ratio gives this identity. Replacing separate corrections
with the joint one therefore contributes **minus** this KL to the delta
before node changes. It does not authorize adding a universal correction to a loopy Bethe
graph. Reconstruct the node constraints and edge counts of both representations.

**Recall example.** Independent fair bits $X,Y$ receive a noisy equality report
correct with probability $0.9$. Either report leaves both unaries uniform.
A subsequent outside observation $X=1$ makes $P(Y=1)$ either $0.9$ or $0.1$.
With a uniform binary command prior, set
$p({\rm ok}\mid{\rm restore},Y)=1/2+(4Y-c)/8$ for $c=1$ or $3$, and use
the complement for waiting. Conditioning on ok preserves the state marginal
because averaging over actions gives $1/2$ for each $Y$. The restore posterior
is $1/2+(4P(Y=1)-c)/8$. At cost 3 the two reports give opposite requests.
At $P(Y=1)=1/2$ changing only the cost flips the request. The request is
modeled. The actual memory transfer contributes no extra likelihood.
A fresh independent report of opposite sign cancels the old report's odds.
Replaying an old packet on restore must leave them unchanged.

## 5. A predictive channel that defeats a fixed likelihood

Take a fixed sensor $A(y\mid x)$, $x\sim q$, predictive $r=Aq$ and positive
preference $c(y)$. Under P-substitution the expectation uses $q(x)A(y\mid x)$
while the numerator keeps the marginal log terms. The sensor contributes

$$
E_{qA}[\log q(x)+\log r(y)-\log A(y\mid x)]=-H(q)-I_q(X;Y).
$$

The preference node contributes $-H(r)-E_r\log c$. The $x,y$ edge corrections
cancel both marginal entropies, leaving $-I_q(X;Y)-E_r\log c$. This is the
fixed-channel case of `gfe_energy_stats` after the input correction.
The composite already includes the output correction. Do not add it again.
For an identity binary sensor and uniform preference the result is
$\log 2-H(q)$. It is zero at uniform $q$ and $\log 2$ at **both** endpoints.
A fixed unary likelihood after its edge correction is affine in $q$. It
cannot match these three values. Reevaluate the correct boundary functional
or restore the region before using its score.

## 6. What a runtime must demonstrate

For a constrained region let $\Phi_R(b)$ denote the sum of its owned signed
terms evaluated at its specified internal solution for boundary data $b$,
including the same constraints and substitution rules. Name the branch if
there are multiple fixed points. The following obligations govern exact reuse.

| Check | Required evidence |
|---|---|
| Boundary response | Same feasible support, outward cavity messages, objective and required variations on that support. Compare each replaced owner or its reconstructible group, counts and readouts. A matched posterior at one input is insufficient. |
| Freshness | Track incoming messages, beliefs, parameters, goals, evidence identities, clocks and pending statistics. Invalidate on relevant change. Check full residuals and convergence on the declared target, including dormant contributions. |
| Admission | If no proof applies, expand, recompute, or explicitly fail before commit when capacity prevents either. Disclose projection error separately. Never label it exact. Structural absence, unseen state and evicted state have different meanings. |
| Composition | Freeze the schedule for one solve. Let the next decision depend on its accepted result. Compare the bounded run with independent all-resident computation under the same control law. Cache hits, device transfers and elapsed host time incur no implicit FE terms. A declared resource preference belongs in its own model factor. |

### Admission in the current architecture

A finite reference can encode the separator as a single joint state with a
declared ordering and support mask. Store $\widehat L$, its $\log C$,
the logical owner mapping, evidence identities, parameter versions, any
conditional statistics and a way to reconstruct the interior. Declare how
large this encoding gets with separator width. A normalized outgoing message
alone loses the constant. `cwp-v9kp` must verify an actual carrier
before a runtime depends on this representation.

| Failure | Required response |
|---|---|
| Empty support | Check the support mask **before** subtracting log normalizers. A vector of equal finite [`NEG` sentinels](../../src/cffg/compiler/compiled.py) can look uniform to a softmax. $L=(0,0,0)$ has no reduced factor. |
| Cycle inside the region | Exact summation of the interior need not preserve a loopy Bethe stationary point. Keep the original equations unless a separate equivalence is proved. Even for an acyclic interior, an exterior cycle requires checking the full boundary response and residual. |
| Fused owners | Keep `gfe_x_edges` inside their composite. Keep tied `GoalParameterPlan` and `Mu3Plan` groups whole. Do not divide out a zero incoming message to recover a cavity. Recompute on support or reject the cut. |
| Changed learning state | Bind each summary to the version of every shared parameter. A change elsewhere invalidates it. Preserve per-region ownership of pending and finalized credit. A collapsed [`Learnables`](../../src/cffg/vm/learn.py) posterior can lose update order under `change_hazard`. Use retained state and ordered replay where needed. No subtraction of a stale posterior or second accumulation on reload. |
| Padding | Bound actual memory. Unused slots must not enter writes, support, status, scalar totals or detailed reports. Missingness masks describe observations. Copy them on restore and invalidate inferred exclusions that depended on stale evidence. |

These checks support `cwp-xbdp`, `cwp-1kt5` and `cwp-la1v`. They do not
prove a general reduction for arbitrary variational constraints or cycles.
