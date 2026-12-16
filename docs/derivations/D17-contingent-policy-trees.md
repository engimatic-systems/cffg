[← Back to Derivations Index](README.md)

# D17 — Contingent Categorical Policy Trees and Causal Search

| Field | Summary |
|---|---|
| **Status** | **Shipped Runtime** |
| **Target Factor / Surface** | `ContingentPlanner` (native prefix-equality CFFG template), `ContingentSearch` (causal branch-and-bound / reach planner) |
| **Objective / Bound Contract** | Exact causal policy-tree expected physical preference loss $L(\pi)$ and exact tree Bethe Gibbs score $F$ |
| **Code & Test Anchors** | `tests/test_contingent_policy.py`, `tests/test_contingent_search.py`, `tools/hierarchy/compare_contingent_search.py`, `tools/hierarchy/benchmark_contingent.py` |

## Plain-English Intuition

Open-loop action sequences cannot represent the value of information: paying a cost to inspect a diagnostic cue only pays off if the two possible readings trigger different subsequent decisions. A **contingent policy** $\pi$ commits to one categorical action at every observable reading history $h = (o_0, \dots, o_{t-1})$, subject to causal non-anticipation (before $o_0$ arrives, every branch shares the same initial action $a_0$). Tying all choices at a given depth recovers open-loop sequence evaluation on the exact same physical model.

To prevent optimistic "wishful thinking," branch reachability $r_h$ is governed strictly by the **physical** sensor rollout under chosen interventions — outcome preferences never tilt which readings are predicted to occur. `D17` realizes this objective on two complementary surfaces:
1. **Native CFFG prefix-equality factor trees (`ContingentPlanner`)** for shallow 1–2 reading horizons, giving exact sum-product Gibbs policy partitions $F = -\log\big(N^{-1}\sum_\pi e^{-L(\pi)}\big)$, conditional action marginals, and top-down MAP commitments without materializing an axis of size $N$.
2. **Causal Bellman search (`ContingentSearch`)** with admissible interval branch-and-bound and log-reach threshold pruning for deeper branching horizons where naive policy enumeration ($4^{57}$ policies at depth 2 of the 4-action, 7-reading cue task) is intractable.

## Formal Derivation & Update Rules

### 1. Physical Reachability and Expected Preference Loss

For observation history $h = (o_0, \dots, o_{t-1})$, let $x_h = (a_0, \dots, a_t)$ denote the action prefix prescribed along $h$ by a deterministic contingent policy $\pi$, and let $K_h(o \mid x_h)$ be the physical sensor law given past readings and interventions (propagated in hidden-state models by advancing the state belief through $B_{a_t}$, predicting $o$, and conditioning on each realized reading). Starting from $r_\varnothing = 1$, cumulative physical reachability is

$$
r_{ho} = r_h\,K_h(o \mid x_h).
$$

Equip each history with a preference likelihood $c_h(x_h) \in [0, 1]$ (defined from sensor-outcome preferences $c(y)$ via $\log c_h(x_h) = \sum_y K_h(y \mid x_h)\log c(y)$), encoded as a clamped binary preference factor with weight $w_h = c_h(x_h)^{r_h}$. Setting $w_h = 1$ on physically unreachable prefixes ($r_h = 0$, including $0^0 = 1$) while keeping $w_h = 0$ on reachable forbidden outcomes ($r_h > 0, c_h = 0$) yields the exact expected physical preference loss:

$$
L(\pi) = -\sum_h \log w_h = \sum_{h:\,r_h > 0} r_h\,\big[-\log c_h(x_h)\big].
$$

### 2. Native Prefix-Equality Tree, Gibbs Partition, and MAP Decoding

At each node $h$, a categorical variable stores the action prefix $x_h$; children copy $x_h$ through equality nodes and append a fresh uniform action choice. Across all distinct decision slots $g$, this induces the uniform policy prior $1 / N$ with $N = \prod_g A_g$ (one slot $g$ per stage when evaluating a tied open-loop sequence). Because physically unreachable subtrees ($r_h = 0$) carry unit preference weights $w_h = 1$ and normalized action conditionals, summing out all choices in an unreachable subtree contributes $1$ identically.

Exact sum-product Bethe free energy on this acyclic factor graph evaluates the complete-policy Gibbs log-partition, while clamping all policy choices evaluates $F_\pi$:

$$
F = -\log\!\left(\frac{1}{N}\sum_\pi e^{-L(\pi)}\right), \qquad
F_\pi = L(\pi) + \log N.
$$

To avoid catastrophic floating-point cancellation when comparing policies with small losses against $\log N$, the runtime also accumulates $-\log w_h$ directly in host float64 and cross-checks $F_\pi$ against the native ledger.

**Passive response leaves and decoding.** Each node attaches a passive report leaf that emits the local action $a_t$ with probability $r_h$ and an extra `absent` symbol with probability $1 - r_h$. Summing out this leaf gives $1$ for every prefix and **must** precede native max-product so the solver does not optimize over chance reachability. Top-down MAP decoding restricts each child prefix to its already chosen ancestor actions (breaking ties by first model index). Clamping those ancestor choices on the sum-product tree leaves posterior mass $r_h$ on the non-absent slice of the report leaf; normalizing that slice yields the exact conditional Gibbs action distribution, and sibling subtrees remain conditionally independent for zero-inference execution as readings arrive.

### 3. Causal Bellman Recursion and Admissible Pruning

For a controlled hidden-state belief $b$ and candidate action $a$, form the joint observation–state array $J_a(o, s) = A(o, s)(B_a b)_s$ with reading probabilities $p_o = \sum_s J_a(o, s)$ and updated beliefs $b_o = J_a(o, :) / p_o$ on positive rows $p_o > 0$. Because choices after observing $o$ decouple across branches (and uniform policy priors $1/N$ cancel across all complete policies regardless of reachable subtree size), the exact optimal contingent loss with $n$ actions remaining satisfies

$$
V_n(b) = \min_a \sum_{o:\,p_o > 0} p_o\,\big[-\log c_o + V_{n-1}(b_o)\big], \qquad V_0 = 0,
$$

scanning actions $a$ in model order to preserve tie-breaking.

Let $m = \min_o(-\log c_o)$ and $M = \max_o(-\log c_o)$ (with $M = +\infty$ permitted). Any unexpanded positive-reach subtree with $k$ remaining actions has conditional loss bounded in $[k m, k M]$:
- **Branch-and-bound:** Summing completed branch losses plus $k m$ over unfinished positive readings gives an admissible lower bound on action $a$, discarding $a$ whenever that lower bound (with floating-point rounding slack) exceeds the incumbent upper bound.
- **Log-reach threshold pruning:** When cumulative $\log r_h$ falls below threshold, search caches $b_h$ and returns $[k m, k M]$ without expanding descendants, choosing the root policy with minimal reach-weighted lower bound (bounding optimal loss below and completion loss above). If a pruned history is subsequently observed in execution, search re-solves dynamically from $b_h$ at reach $1$ (reporting infeasibility if all continuations hit $c = 0$).

### 4. Paid-Cue Comparisons and Measured Runtime Footprint

In the 4-action, 7-reading costly-cue benchmark (400 decision histories, irreversible arm commitment, reward magnitude $4$, cue accuracy $0.9$), buying the cue at price $2.8$ earns net analytical advantage $0.9(4) + 0.1(-4) - 2.8 = +0.4$ over immediate guessing: `ContingentSearch` achieves expected physical loss `15.691373 nats`, whereas both fixed-sequence H5 planning and every-tick open-loop replanning (`RollingAgent`) guess immediately for `16.091373 nats`. At cue price $1.0$, both `ContingentSearch` and `RollingAgent` buy the cue (`13.978375 nats`) vs. fixed H5 (`19.178375 nats`).

Measured native `ContingentPlanner` compilation and execution footprint on that 4-action, 7-reading model (Apple M2 Max CPU, float32, JAX 0.10.2, fresh process per depth, warm medians over 3 synchronized runs):

| Metric | Depth 1 (1 Reading) | Depth 2 (2 Readings) |
|---|---:|---:|
| Observable histories before action selection | $8$ | $57$ |
| Generated factors / total CPT entries | $47 \;/\; 1{,}264$ | $341 \;/\; 73{,}392$ |
| Unique source array bytes / saved `.cffgz` bytes | $3{,}520 \;/\; 6{,}953$ | $95{,}424 \;/\; 37{,}907$ |
| Template build / native preparation | $0.008\text{ s} \;/\; 0.157\text{ s}$ | $0.347\text{ s} \;/\; 0.290\text{ s}$ |
| Cold solve (incl. XLA compile) / warm solve | $3.645\text{ s} \;/\; 3.00\text{ ms}$ | $24.416\text{ s} \;/\; 14.57\text{ ms}$ |
| Peak live `State` buffer bytes at `Engine` boundaries | $40{,}368$ | $1{,}395{,}120$ |
| Peak process RSS (incl. XLA compiler temporaries) | $629{,}358{,}592\text{ B}$ | $1{,}637{,}433{,}344\text{ B}$ |

At depth 2, the largest prefix variable has $64$ categories while representing all $4^{57}$ complete contingent policies implicitly; a pre-allocation guard counts total dense CPT entries across shared transitions before materializing templates.

## Scope & Executable Anchors

- **Executable verification:**
  - `tests/test_contingent_policy.py` — matches native sum-product Gibbs marginals, $F$, and $F_\pi$ against exhaustive policy enumeration in float32 and float64; verifies the 1-reading paid-cue gain ($0.9(4) + 0.1(-4) - 1 = 2.2$ vs. open-loop $0$) and 2-reading parity gain ($0.75$).
  - `tests/test_contingent_search.py` — verifies Bellman branch-and-bound and reach pruning against independent enumeration of up to $32{,}768$ binary policies in float32/float64, including first-action ties, unreachable histories, budget exhaustion, and infeasible realized continuations.
  - `tools/hierarchy/compare_contingent_search.py` & `tools/hierarchy/benchmark_contingent.py` — reproduce the exact rollout losses and memory/latency benchmarks above.
