---
id: cdr-filg
status: open
deps: []
links: []
created: 2026-12-17T19:57:30Z
type: feature
priority: 3
assignee: coopwilliams
tags: [derivation, csp, bounds, loopy, parked]
---
# Bracket loopy pairwise-exclusion probabilities without BP via independence-polynomial bounds

## User Story

As a resource-scheduling or safety-interlock author deciding whether to admit a global task that conflicts with local options across a loopy multi-site graph, I want a fast, deterministic `[lower, upper]` marginal-probability certificate that does not rely on loopy belief propagation, so my policy accepts or rejects the task whenever its true feasible probability provably clears or misses my decision threshold.

## Why / Capability

Under `H1`, loopy BP on hard pairwise-exclusion conflict graphs (`at_most_k(k=1)` on binary pairs / binary exclusion tables with unary odds $\lambda_i \ge 0$) can oscillate or misstate marginals without error bounds. Lee & Seo's Aletheia/Lean-backed multivariate independence-polynomial lower bound $\log L(H) = \sum_i \frac{\log(1 + (d_i + 1)\lambda_i)}{d_i + 1}$ (`arXiv:2602.02450v2`, Theorem 1.1/1.4) paired with a disjoint clique-partition upper bound $\log U(H) = \sum_C \log(1 + \sum_{i \in C}\lambda_i)$ on $H_0 = H \setminus \{v\}$ and $H_1 = H \setminus N[v]$ deterministically brackets $P(v = 1)$—certifying $P(v = 1) \in [30.8\%, 46.6\%] < 1/2$ (exact `38.497%`) on a 121-variable loopy 12-site conflict ring.

## Acceptance Criteria

1. Derive the physical hard-core subgraph extraction and odds bracket $\lambda_v L(H_1)/U(H_0) \le \frac{P(v=1)}{P(v=0)} \le \lambda_v U(H_1)/L(H_0)$ in `docs/derivations/`, recomputing degrees and disjoint clique partitions afresh on both $H_0$ and $H_1$ and supporting both caller-supplied and deterministic greedy disjoint clique covers over binary unary + `at_most_k(k=1)` / pairwise-exclusion subgraphs.
2. Expose a declarative marginal-bracket and threshold-decision API returning `(p_low, p_high, verdict)` with `verdict in {"ABOVE", "BELOW", "INCONCLUSIVE"}` against threshold $\tau \in (0, 1)$, rejecting non-binary or non-exclusion factors cleanly and reporting `INFEASIBLE` when clamped evidence assigns zero physical probability to the conditioning event.
3. Reproduce the 121-variable 12-site 10-clique ring benchmark (`prior odds 2:1`, cyclic activities `0.9, 1.0, 1.1` -> `[30.8%, 46.6%]` enclosing exact `38.497%`, `verdict="BELOW"` at $\tau = 0.5$) and verify $p_{\mathrm{low}} \le p_{\mathrm{exact}} \le p_{\mathrm{high}}$ across random loopy conflict graphs against exact enumeration.
4. Hostile inputs: test forced-zero (`NEG`) and forced-one clamped vertices, isolated/disconnected subgraphs, sparse clique covers or uneven activities where `verdict="INCONCLUSIVE"` must be returned honestly, `float32`/`float64` outward-safe log-space endpoint evaluation, and $1{,}000+$ variable loopy conflict graphs.

## Design & Guardrails

- Change-path row: **Runtime numerical or status invariant** (`src/cffg/vm/csp.py` or conflict-certificate helper, `docs/derivations/`, `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`). Keep scope explicit: certifies single-variable physical hard-core marginals without claiming general loopy BP convergence.
- Duplicated execution surfaces: verify `host/JIT` and `single-instance/vmap` (`Colony` member unary-odds sweeps) parity; `flooding/scheduled` and `current/legacy checkpoint` are `N/A` for BP-free partition bounds.

## Notes

**2026-12-26T08:00:00Z**

Parked (P3 / Deferred Cordon) during roadmap hygiene pruning (zero active dependents). Reopen only when a real loopy binary-exclusion task demonstrates an H1 BP failure that blocks decisions.
