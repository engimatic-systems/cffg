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
| `alldifferent` | Dynamic program retaining cheapest prefix by used-label bitmask and parent label |

No message-normalization offsets are dropped: after native `NEG`-sentinel detection, the host sums finite IEEE-754 binary floats as exact dyadic rationals (`fractions.Fraction`), eliminating reduction-depth rounding drift when comparing candidate tuples against the stored `float32` or `float64` model (input odds already rounded away during array packing cannot be recovered; displayed scores round once to host float).

### 2. Solver-Independent Optimality Certification (`RunResult.map_certificate`)

The ledger gathers the decoded tuple independently across every active factor, verifies `DATA` and clamp masks, and subtracts the inward forest optimum from the exact dyadic sum of selected factor costs before rounding the optimality gap (exact zero tolerance on represented dyadic values, independent of solver `tol`). Suboptimal or forbidden tuples fail `require_converged()`, while `INFEASIBLE` requires an independent empty-root-support proof. When `DATA` is rebound on a feasible tree whose messages carry stale zeros, scalar and batched runs reset inferred messages only when at least one sweep is budgeted (`n_iters == 0` preserves `State` untouched and reports `BUDGET_EXHAUSTED` even if host traceback finds an optimal witness).

## Scope & Executable Anchors

- **Complexity & boundaries:** Linear in forest size for fixed local factor dimensions (with `alldifferent` subset DP exponential in local cardinality $K \le 10$). Cyclic components and `ConstraintKind.DELTA` hardening retain heuristic marginal decoding; `semiring="sum"` retains marginal posterior decoding.
- **Executable verification:** `tests/test_csp.py` (uniform `alldifferent`/`exactly_k` trees, 1-ULP `float32` near-tie conditional, 1,000-step Viterbi oracle), `tests/test_schedule.py` (`two_pass`, `mixed`, and `flood` agreement), `tests/test_iteration_checks.py` (injected runner-up rejection, rebound stale-zero recovery, zero-sweep budget contract), and `tests/test_contingent_policy.py` (tied commitments on reduced `ContingentPlanner` policy trees).
