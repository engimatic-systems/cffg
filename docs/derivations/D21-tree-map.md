[← Back to Derivations Index](README.md)

# D21 — Conditional MAP Traceback

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `Engine.decode` on discrete max-product forests, including hard constraints |
| **Objective / Bound Contract** | Minimize the sum of stored negative log factors over feasible joint assignments. Active cycles and `DELTA` use per-edge modes without a global optimality guarantee. |
| **Code & Test Anchors** | `src/cffg/tree_map.py`, `src/cffg/engine.py`, `tests/test_csp.py`, `tests/test_schedule.py` |

## Plain-English Intuition

A maximum on one wire only says some optimum contains that label. Two
independent choices can contradict an identity or exclusion constraint.
Use a parent choice to select the rest of each incident factor's tuple.

## Formal Derivation & Update Rules

Apply live clamps and DATA support, propagating known labels across equality.
Cut singleton edges while retaining their allowed label at both endpoints.
A wire with multiple allowed labels joining two roles of the same factor
forms a cycle. The two roles cannot choose their labels independently.
Root each remaining tree at its first compiled factor. Write $C_f=-\log f$
and take disallowed entries to have infinite cost. For parent wire $p$ compute

$$
D_{f\to p}(i)=\min_{x_f:x_p=i}
\left[C_f(x_f)+\sum_{c\text{ child wire}}D_{g(c)\to c}(x_c)\right].
$$

A free boundary contributes zero. Given the parent label the child subtrees
are disjoint, so the sum of their minima is attainable. Induction up to the
unconditioned root proves that summing root minima gives the forest optimum.
Descending from each root recovers one witness. Equal costs prefer the
lexicographically smallest local tuple in declared role order. The procedure
leaves every max-marginal unchanged.

| Local factor | Reduction |
|---|---|
| Registered discrete potential | Enumerate only supported local entries |
| Equality or sparse table | Visit diagonal or listed tuples |
| Exactly or at most k | Retain the cheapest prefix by count and parent label |
| All different | Retain the cheapest prefix by used-label subset and parent label |

No normalization offsets are dropped. The host sums the original finite binary
log values as exact rational numbers after native sentinel detection. Comparison
therefore adds no reduction error at any depth. This certifies the stored
float32 or float64 model, including its input rounding. No method recovers odds
already rounded away when packing. Displayed scores round once to host floats.

## Scope & Executable Anchors

For fixed local sizes each factor and edge is processed a constant number of
times. Storage is linear in tree size plus local working memory. The subset
program remains exponential in the local label count. A cycle or DELTA
hardening retains heuristic decoding. Sum-product retains marginal decoding.

See `tree_map.py`, `tests/test_csp.py` for uniform exclusions, a one-ulp
conditional and the 1,000-step Viterbi oracle, and `tests/test_schedule.py`
for exact and flooding agreement.

### Independent certification

The ledger gathers the selected tuple independently from every current factor,
checks DATA and clamp masks, then subtracts the inward optimum from the exact
sum of selected costs before rounding the gap. The comparison tolerance is
zero for the represented dyadic values, independent of solver tolerance.
An inferior or forbidden tuple fails certification. Only empty root support
proves infeasibility. After rebinding DATA, a feasible tree can retain stale
zeros in its messages. Scalar and batched runs reset inferred messages
only when the live tree proves feasibility and a sweep is available.
With zero sweeps, the state is unchanged and the budget is exhausted even
if traceback proves the assignment optimal. See `tests/test_iteration_checks.py` and the
reduced policy tree in `tests/test_contingent_policy.py`.
