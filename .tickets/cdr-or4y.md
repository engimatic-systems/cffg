---
id: cdr-or4y
status: open
deps: []
links: []
created: 2026-12-17T19:57:30Z
type: feature
priority: 3
assignee: coopwilliams
tags: [derivation, csp, matching, free-energy, parked]
---
# Bound non-bipartite perfect-matching Bethe entropy error and check global pairing counts

## User Story

As a multi-robot or task-pairing author matching $2m$ agents on a general compatibility graph (including triangles and odd cycles where bipartite permanent methods do not apply), I want CFFG to detect locally plausible beliefs that have zero valid global pairings, bound how far loopy Bethe free energy can drift from realizable matching entropy, and cross-check unweighted pairing counts at a chosen confidence level.

## Why / Capability

Pairing $2m$ items with binary edge indicators and `exactly_k(k=1)` vertex degree-1 constraints admits odd-cycle frustration: half-mass edges on two disjoint triangles satisfy every local `exactly_k(k=1)` constraint yet have zero global perfect matchings, while on a 4-cycle $H_{\mathrm{Bethe}} = 0$ misses true entropy $\log 2$. OpenAI Family 113 (`lean/docs/113.md`, independently verified `MatchingEntropy` and `MatchingFPRAS`) proves $-(1 - 2/m)B \le H - H_{\mathrm{Bethe}} \le B$ (where $B = -\sum_e (1 - x_e)\log(1 - x_e)$) for any globally feasible perfect-matching marginal vector $x$ and supplies a general-graph unweighted perfect-matching FPRAS.

## Acceptance Criteria

1. Document the general-graph `exactly_k(k=1)` pairing submodel and Family 113 entropy and count bounds in `docs/derivations/`, including the `2F - (F + B) = F - B` Bethe entropy identity and why global matching-polytope feasibility is mandatory before applying the entropy bracket.
2. Implement a deterministic general-graph perfect-matching existence check (Edmonds blossom / maximum matching on supported edges) plus a matching-marginal diagnostic reporting $H_{\mathrm{Bethe}} = F - B$ and the realizable entropy error bracket $[-(1 - 2/m)B,\; B]$ (by $0\log 0 = 0$ continuity), flagging globally unpairable graphs such as two disjoint triangles as `INFEASIBLE` and reproducing $H_{\mathrm{Bethe}} = 0$ vs. $H = \log 2$ on the half-mass 4-cycle.
3. Implement and qualify an explicit-PRNG-keyed Family 113 unweighted perfect-matching count (and vertex-deleted $(u, v)$ edge-marginal numerator) diagnostic oracle on general non-bipartite graphs up to $2m \ge 24$, gating every run on the deterministic existence pre-check (never treating a single randomized zero as infeasibility) and allocating failure budget $\delta$ across marginal calls, recording empirical scaling in `notes/benchmarks/`.
4. Hostile inputs: exercise odd vertex counts, disconnected graphs with odd-cycle components, exact-zero (`NEG`) forbidden edges, deterministic pairings ($B = 0 \implies H = H_{\mathrm{Bethe}}$), `float32`/`float64` boundary marginals ($x_e \to 0^+, 1^-$), and $10\times$ edge-count sparse non-bipartite graphs.

## Design & Guardrails

- Change-path row: **Runtime numerical or status invariant** (`src/cffg/vm/csp.py` / matching diagnostic module, `docs/derivations/`, `notes/benchmarks/`, `docs/LIMITATIONS.md`). Keep scope honest: diagnostic/certificate on unweighted general matching subgraphs and feasible marginals, not a general loopy BP or MAP certificate.
- Duplicated execution surfaces: host certificate and PRNG-keyed diagnostic oracle; `flooding/scheduled`, `single-instance/vmap`, and `current/legacy checkpoint` are `N/A`.

## Notes

**2026-12-26T08:00:00Z**

Parked (P3 / Deferred Cordon) during roadmap hygiene pruning (zero active dependents). Reopen only when a real non-bipartite matching task requires Bethe entropy error brackets.
