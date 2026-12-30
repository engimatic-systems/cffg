[← Back to Derivations Index](README.md)

# D26 — Applied actions on a shared clock

| Field | Summary |
|---|---|
| **Status** | Deterministic termination and external interruption |
| **Target Factor / Surface** | `TerminationGate`, `TickCursor.stage` and `Engine.run_tick` |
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
is $b-u$ while the interval stays open. With an external cutoff $C_u$ the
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

## Scope & Executable Anchors

`gate.forecast` yields categorical option indices. The caller supplies the
model's physical primitive inputs. The method expands a proposed schedule and
does not choose a policy. No hidden termination is marginalized.

| Check | Executable comparison |
|---|---|
| Durations and overrides | Unrolled categorical transitions, filtered node beliefs and signed ledger terms in float32 and float64 under automatic and flooding schedules |
| Restart and failures | A failed final tick preserves remaining time. A retry reports one disposition. The PRNG, beliefs and statistics agree with primitive replay. |
| Bounded state | The cursor retains just the current or most recently closed interval. A hundred 17-tick holds require no growing action log. |
| Independent members | Separate host cursors bind distinct phases into one vmapped population solve. |
