# 05 · Hard Constraints & Discrete MAP

[← Learning & Bundles](04-learning-and-bundles.md) · [Next: Colony, Custom Factors & Sizing →](06-colony-and-extensions.md)

Combinatorial indicator factors compose directly with discrete probability factors without materializing dense $K^n$ tables.

![Three-variable alldifferent CSP graph](../assets/hard-constraint.svg)

---

## 1. Combinatorial Constraint Vocabulary

| Factor Type | Glyph | Roles & Blobs | Semantics & Envelope |
|---|---:|---|---|
| `alldifferent` | `!=` | `x0..x{n-1}` | Pairwise-distinct assignment indicator; exact bitmask-permanent DP capped at $n, K \le 10$ |
| `exactly_k` | `Σk` | `x0..x{n-1}`; `k` | Exact cardinality DP requiring $k$ active inputs |
| `at_most_k` | `≤k` | `x0..x{n-1}`; `k` | Exact upper-bound count DP allowing $\le k$ active inputs |
| `table` | `tab` | `x0..x{n-1}`; `tuples` | Indicator over explicitly allowed discrete tuples (also masks `gaussian_mixture*` selectors in sum-product mode) |

---

## 2. Sum-Product Marginals vs. Max-Product MAP

The same `Template` compiles in either semiring:

```python
from cffg import Engine, compile_template

# 1. Sum-product: exact tree marginals and partition BFE = -log Z
sum_engine = Engine(compile_template(template, arrays=arrays))
sum_state = sum_engine.run(sum_engine.init_state(), 20, tol=1e-6).require_converged()
marginals = sum_engine.marginals(sum_state)
free_energy = sum_engine.bfe(sum_state)

# 2. Max-product (min-sum): score the decoded tuple
max_engine = Engine(compile_template(template, arrays=arrays, semiring="max"))
max_state = max_engine.run(max_engine.init_state(), 20, tol=1e-6, harden_last=0).require_converged()
assignment = max_engine.decode(max_state)
cost = max_engine.objective(max_state)  # Note: max_engine.bfe(...) deliberately raises
```

| Execution Mode | Supported Graph Scope | Readout & Ledger |
|---|---|---|
| **Sum-product (`semiring="sum"`)** | Discrete, CSP, and hybrid selector-masked graphs | `engine.marginals(state)` and `engine.bfe(state)` (exact $-\log Z$ on trees) |
| **Max-product (`semiring="max"`)** | Discrete-only graphs (VMP, GFE, Gaussian, EF, and hybrid groups reject `max`) | `engine.decode(state)` and `engine.objective(state)` use conditional traceback on forests ([D21](../derivations/D21-tree-map.md), verified in `result.map_certificate`, while loops/DELTA use marginal modes); `engine.score_assignment(state, labels)` returns $+\infty$ with `rejected_factors` and `conflicting_data` on invalid tuples. |
| **Loopy CSP decimation** | Loopy discrete CSPs where max-product ties or oscillates | `cffg.vm.csp.decimate(..., backtrack=True, max_nodes=..., max_rounds=...)` searches and verifies assignments (`max_nodes` includes the root; `max_rounds` bounds depth). |

On a graph with `MEAN_FIELD` factors, inference can lose all local support even when a valid assignment exists.
Use `decimate(..., backtrack=True)` for a feasibility search. The search checks hard evidence separately and uses the variational beliefs to order choices.

Runnable script: [examples/hard_constraint.py](../../examples/hard_constraint.py).
