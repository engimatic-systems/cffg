[← Back to Derivations Index](README.md)

# D26 — Applied actions on a shared clock

| Field | Summary |
|---|---|
| **Status** | Deterministic expiry, observed termination and external interruption |
| **Target Factor / Surface** | `TerminationGate`, `TickCursor.stage`, `Engine.run_tick` and scheduled `RollingAgent` |
| **Objective / Bound Contract** | A known duration contributes zero log evidence. The underlying model owns the signed objective. |
| **Code & Test Anchors** | [Gate](../../src/cffg/core/phases.py), [explicit unrolling](../../tests/test_action_intervals.py) |

## Plain-English Intuition

One decision can authorize many state transitions. A requested option may be
overridden at execution. The duration belongs to the option accepted at that
boundary. A lower-level controller can still issue a different primitive on
each transition. Observations and fast inference continue during the hold.

## Formal Derivation & Update Rules

Write $s$ for the integer start time, $a$ for the applied option and $d(a)>0$
for its declared integer length. The deadline $b=s+d(a)$ must fit in a signed
64-bit count. A transition at $t$ occupies $[t,t+1)$, so the number of covered
transitions is

$$
\sum_{t\in\mathbb Z} 1\{s\le t<b\}=b-s=d(a).
$$

At the right boundary $u=t+1$, after all deliveries, the remaining length
is $b-u$ while the interval stays open. With only an external cutoff $C_u$ the
observed binary renewal rule is

$$
G_u = 1\{u=b\} \lor C_u.
$$

The first true gate closes that interval. A simultaneous cutoff takes priority
over expiry for the disposition. Neither event is evidence of success.
A same-time cutoff after a committed transition closes the open interval
without another transition. Once closed, another delivery cannot close the
same interval again. A unit duration makes renewal due after one transition.

For latent state $x$, primitive $v_t$, and readings $y_{t+1}$, the controlled
path law over $H$ transitions with deterministic gates contains

$$
p(x_s)\prod_{t=s}^{s+H-1}
 T(x_{t+1}\mid x_t,v_t)
 L(y_{t+1}\mid x_{t+1})
 1\{G_{t+1}=\text{declared gate value}\}.
$$

The final indicator contributes log one on every admissible trace. A contrary
physical trace is rejected before publication. Missing readings give a unit
likelihood. An informative stop binds its own declared observation once.
Repeating a receipt gives no extra factor. This argument preserves each
existing factor term and edge-entropy correction. It grants no new exactness
claim on a loop.

For forecasting, start with the unexpired suffix of a live interval. Expand
each proposed option to its $d(a)$ physical positions and truncate at $H$.
A final partial option is right-censored at that horizon. Its unexecuted tail
earns no observation, terminal reward or training credit. For a per-tick cost
$c_t$ compare $\sum_{t=s}^{s+H-1} E[c_t]$ at the same $H$ for every sequence.
A sum over one term per decision would favor long options whenever remaining
per-tick costs are positive.

### Observed checks

Declare one binary DATA owner with `TerminationGate.observed`. Write $I_u=1$
when its reading $D_u$ is present and 0 otherwise. A supplied check belongs
to a transition. The clock permits one check per applied primitive. With
$C_u$ the actual interrupt, complete the gate exactly once on

$$
G_u=1\{I_uD_u=1\}\ \lor\ C_u\ \lor\ 1\{u=b\}.
$$

Use $I_uD_u=0$ when no reading was supplied. The following rows have
decreasing priority. `phases.interrupted` preserves a simultaneous override.

| Condition | Outcome | Credit for completion |
|---|---|---|
| Observed 1 | `completed` | Observed |
| External cutoff | `interrupted` | Censored |
| Reached deadline | `expired` | Censored |
| Otherwise | Continue | Unresolved |

A reported 0 is evidence of survival at that check, including on the last
tick. If a cutoff preempted a check, omit it. The single sensor factor for
a hazard $h_u$ supplies

$$
\ell_u =
\begin{cases}
1 & I_u=0,\\
h_u & D_u=1,\\
1-h_u & D_u=0.
\end{cases}
$$

Do not multiply by this likelihood again in the scheduler. Missing checks
have no observed ending. A model that must marginalize a hidden ending and
the ensuing change of state needs a separate recursion. Deterministic
expiry supplies no hazard observation. At $h=.25$ two survivals give
$.75^2=.5625$, survival followed by completion gives $.75\times.25=.1875$
and a cutoff before the next check leaves $.75$.

A state-independent likelihood $\ell$ multiplies each reachable regime's
mass by exactly $\ell$ because normalized motion preserves mass. Factor
it out before normalizing the fast prediction. This prevents accumulating
a spurious log odds ratio from the roundoff of two different sums over states.

### Interrupt information

Write $Y$ for the owned measurements. If a stop $S=f(Y)$ is known from
the measurements then $p(Y,S\mid x)=p(Y\mid x)1\{S=f(Y)\}$.
`copy_of` identifies the original event, including a later echo. A stop
whose occurrence reveals a previously unseen alarm needs a DATA owner
for that alarm, even if no other measurement is delivered. A portless
external stop declares an intervention independent of the latent state
given recorded history. Informative selection of which checks to make
likewise needs an observation model.

With equal prior mass and a symmetric 90% reliable binary alarm, a positive
alarm has probability $.5$ and gives posterior $.9$ and $F=\log 2$.
A copy contributes zero extra energy. Two independent alarms instead give
$.9^2/(.9^2+.1^2)=81/82$. A forced stop with no alarm leaves the prior
unchanged. The physical transition still occurs if elapsed time is one.

### Irregular parent transitions

A source-free component with `infer="ending"` runs on $G_u=1$. In the
scheduled two-rate model this can replace the parent's fixed period. For
joint mass $q_t(r,i,k)$ with elapsed age $k$, form

$$
m(r,j,k+1)\propto\ell_{t+1}(j)\sum_i B_{r,v_t}(j,i)q_t(r,i,k).
$$

Normalize once over all coordinates. On continuation keep $m$. On closure
carry $q_{t+1}(s,j,0)=\sum_{r,k} T(s,r)m(r,j,k+1)$, with all other ages
zero. The reported joint and [seven signed D16 terms](D16-two-timescale-filtering.md#2-seven-term-region-tree-bethe-free-energy)
describe $m$ before that prediction. Known age and disposition are point
masses conditional on the trace, so their conditional entropy is zero.
A censored attempt can advance a parent and still earn no success count.

The outgoing $T$ belongs to the just-finished parameter version. Its count
remains pending until informative destination evidence arrives within the
physical lag. Each retained reverse path crosses every intervening parent
transition. Starting with the actual number of completed periods, subtract
one per crossed $T$ before scoring that transition or any earlier move.
By induction this recovers the generating version, including consecutive
one-tick periods. There are at most two bridges per tick of lag.
A failed update publishes no check, closing record, rollover or credit.

## Scope & Executable Anchors

`gate.forecast` yields categorical option indices. The caller supplies the
model's physical primitive inputs. The method expands a proposed schedule and
does not choose a policy. No hidden termination is marginalized.

| Check | Executable comparison |
|---|---|
| Durations and overrides | Unrolled categorical transitions, filtered node beliefs and signed ledger terms in float32 and float64 under automatic and flooding schedules |
| Restart and failures | A failed final tick preserves remaining time. A retry reports one disposition. The PRNG, beliefs and statistics agree with primitive replay. |
| Bounded state | The cursor retains just the current or most recently closed interval. A hundred 17-tick holds require no growing action log. |
| Observed checks | `tests/test_observed_endings.py` checks one- and two-sensor graphs, informative stops, omitted checks, simultaneous causes, independent lanes and impossible ends. |
| Parent credit | `tests/test_ending_credit.py` checks durations 1–17 and 50 against the explicit elapsed product and backward likelihoods, failed rollover retry and a 5,000-tick hold in both precisions. |
| Independent members | Separate host cursors bind distinct phases into one vmapped population solve. |
