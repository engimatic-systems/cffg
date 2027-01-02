[← Back to Derivations Index](README.md)

# D21 — Conditional Tree MAP Traceback and Exact Forest Certification

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** (`semiring="max"` forest decoding & `RunResult.map_certificate`) |
| **Target Factor / Surface** | `Engine.decode`, `Engine.objective`, `RunResult.map_certificate`, `ContingentPlanner` reduced policy trees |
| **Objective / Bound Contract** | Exact global minimum of stored log-factor costs on conditioned discrete/CSP forests, verified via zero-error dyadic-rational summation |
| **Code & Test Anchors** | `src/cffg/vm/tree_map.py`, `src/cffg/vm/ledger.py`, `tests/test_csp.py`, `tests/test_schedule.py`, `tests/test_iteration_checks.py`, `tests/test_contingent_policy.py` |

## Plain-English Intuition

An edge-wise max-marginal maximum only guarantees that *some* globally optimal assignment assigns that label to that wire. When ties occur across coupled variables (such as symmetric exclusions, `alldifferent`, or `exactly_k`), picking independent per-wire maxima can assemble a suboptimal or zero-probability tuple even on a tree. `D21` replaces independent marginal argmax on acyclic discrete components with a rooted inward min-sum reduction and top-down **conditional traceback**, paired with an independent dyadic-rational optimality certificate.

## Formal Derivation & Update Rules

### 1. Conditioned Forest Extraction and Inward Min-Sum Recursion

Apply live decimation clamps and `DATA` support masks first, propagating deterministic labels across `equality` nodes and cutting singleton edges while retaining their allowed label at both endpoints (a multi-label wire attached to two roles of the same factor forms a self-loop cycle and is excluded from tree certification). Root each remaining acyclic component at its first compiled factor, write $C_f = -\log f$ ($+\infty$ on disallowed entries), and compute for parent wire $p$:

$$
D_{f \to p}(i) = \min_{x_f : x_p = i}
\left[C_f(x_f) + \sum_{c \text{ child wire}} D_{g(c) \to c}(x_c)\right],
$$

with free boundary leaves contributing zero. Conditioned on $x_p = i$, child subtrees are disjoint, so the sum of their minima is jointly attainable; induction to each unconditioned root proves that summing root minima attains the exact forest optimum. Descending top-down from each root recovers a coherent witness (breaking exact ties by lexicographically smallest local tuple in declared role order while leaving max-marginals unchanged):

| Local Factor Class | Traceback Reduction |
|---|---|
| Registered discrete potential | Enumerate supported local entries only |
| `equality` or sparse `table` | Visit diagonal or listed allowed tuples |
| `exactly_k` / `at_most_k` | Dynamic program retaining cheapest prefix by active count and parent label |
| `alldifferent` | Minimum-cost bipartite matching conditional on each parent label |

No message-normalization offsets are dropped: after native `NEG`-sentinel detection, the host sums finite IEEE-754 binary floats as exact dyadic rationals (`fractions.Fraction`), eliminating reduction-depth rounding drift when comparing candidate tuples against the stored `float32` or `float64` model (input odds already rounded away during array packing cannot be recovered; displayed scores round once to host float).

### 2. Solver-Independent Optimality Certification (`RunResult.map_certificate`)

The ledger gathers the decoded tuple independently across every active factor, verifies `DATA` and clamp masks, and subtracts the inward forest optimum from the exact dyadic sum of selected factor costs before rounding the optimality gap (exact zero tolerance on represented dyadic values, independent of solver `tol`). Suboptimal or forbidden tuples fail `require_converged()`, while `INFEASIBLE` requires an independent empty-root-support proof. When `DATA` is rebound on a feasible tree whose messages carry stale zeros, scalar and batched runs reset inferred messages only when at least one sweep is budgeted (`n_iters == 0` preserves `State` untouched and reports `BUDGET_EXHAUSTED` even if host traceback finds an optimal witness).

### 3. Assignment messages across a row cut

Let $a_{iv}$ be incoming log weights on $n$ rows and $K\ge n$
columns. Read the native `NEG` sentinel before arithmetic. A supported
entry can be numerically smaller than the sentinel. A row shift cancels
from each normalized message. For an injection $x$, put
$L(x)=\sum_i a_{i,x_i}$ and $Z=\sum_x e^{L(x)}$.

At cut $t$, keep a bit for every label occurring both in the first $t$
rows and in the remaining rows. Its value says whether the prefix already
used the label. A forgotten label can never reappear. A newly active one
has no earlier occurrence. Call the maximum number of bits $w$.

Fix a forbidden column $j$. Keep the original cuts, including slots for
$j$, but forbid choosing it. When processing row $i$, let $h_i(s)$ map
the occupied common bits of incoming mask $s$ onto the next cut. For a
vacant supported $v\ne j$, let $T_i(s,v)$ add the bit for $v$ if it
survives. Row-private choices all have the same resulting mask, so reduce
their values once per row with exclusive prefix and suffix reductions
that omit $j$.

Write $\oplus$ for log-sum-exp or max over eligible choices. The prefix
starts at the empty mask with zero log weight. The suffix at the last cut
has zero cost because unused labels are allowed. The two recurrences are

$$
F_i(u) = \bigoplus_{s,v:T_i(s,v)=u} (F_{i-1}(s)+a_{iv}),
\qquad
B_{i-1}(s) = \bigoplus_v (a_{iv}+B_i(T_i(s,v))).
$$

Omit row $i$ by leaving the shared bits unchanged. The raw outgoing
message is

$$
M_{ij} = \bigoplus_s (F_{i-1}(s)+B_i(h_i(s))).
$$

The masks are a complete record of collisions between the two halves.
Each feasible injection of the remaining rows therefore contributes once.
This is the log permanent of the deleted-row, deleted-column submatrix in
sum mode and its best log assignment in max mode. No division by an
incoming probability occurs, even for $a_{ij}=-\infty$.

In sum mode $\log Z=\operatorname{LSE}_v(a_{iv}+M_{iv})$ for any row.
Then $q_i=\operatorname{softmax}(a_i+M_i)$ and the node's signed owner is
$\sum_{iv:q_{iv}>0}q_{iv}a_{iv}-\log Z$. The row shifts cancel here too.
Its derivative on a fixed support face is the covariance of the arc
indicator with $L$. This exact local term yields exact global evidence
only with the rest of the forest ledger at calibrated beliefs.

| Work | Time | Workspace |
|---|---|---|
| One partition scan after reducing private labels | $O(n(W+1)2^W)$ | $O((W+1)2^W)$ |
| All minors, including preprocessing and output | $O(nK(W+1)2^W)$ | $O(nK+(n+W)2^W)$ |
| Boolean Hall check | $O(n^3K)$ worst case | $O(nK)$ |

Here $W$ is the compiled bit capacity. Up to ten labels it is $K$.
Larger domains use four bits for $w\le4$ and $\min(K,12)$ otherwise.
The adjacent cuts contain at most $2W$ candidates in addition to the
private group. Each reverse step reuses stored prefixes. Streaming deleted
columns bounds memory. The same layout can serve different masks because
every message and energy call recomputes the cuts from the current inputs.
A feasible gather with $w>12$ reports `UNSUPPORTED`. The failure code
`assignment_width` distinguishes capacity from a missing injection.

An alternating search proves feasibility independently of the weight
calculation. If it cannot augment the current prefix, the reachable rows
have fewer neighboring columns than rows. Otherwise the path increases
the matching by one. For traceback, fix each parent label in turn and use
sparse Hungarian augmentation. Scale the exact rational costs to integers,
use radix $b$ one greater than the largest live label, multiply by $b^n$,
and add the base-$b$ label tuple as a secondary cost.
Every tuple costs less than one unit of primary difference, so exact ties
and strict represented improvements are both preserved.

## Scope & Executable Anchors

- **Complexity & boundaries:** Linear in forest size for fixed local factor dimensions (with the assignment work above). Cyclic components and `ConstraintKind.DELTA` hardening retain heuristic marginal decoding; `semiring="sum"` retains marginal posterior decoding.
- **Frontier verification:** `tests/test_assignment_frontier.py` compares every banded minor, small rectangular injections, Hall failure, mixed batches, restart and fixed-face derivatives.
- **Executable verification:** `tests/test_csp.py` (uniform `alldifferent`/`exactly_k` trees, 1-ULP `float32` near-tie conditional, 1,000-step Viterbi oracle), `tests/test_schedule.py` (`two_pass`, `mixed`, and `flood` agreement), `tests/test_iteration_checks.py` (injected runner-up rejection, rebound stale-zero recovery, zero-sweep budget contract), and `tests/test_contingent_policy.py` (tied commitments on reduced `ContingentPlanner` policy trees).
