---
id: cdr-x1ei
status: open
deps: []
links: [cff-gftu]
created: 2026-12-17T19:57:30Z
type: feature
priority: 1
assignee: coopwilliams
tags: [derivation, csp, alldifferent, scale]
---
# Execute exact narrow-frontier alldifferent minor DP past n, K <= 10 on sparse supports

## User Story

As a multi-target perception engineer associating 24+ sensor detections to 24+ spatial tracks where gating restricts each detection to nearby tracks, I want CFFG to compile and run exact `alldifferent` sum-product marginals, zero-incoming cavity messages, and exact `-log Z` Bethe energy without hitting the `n, K <= 10` compiler cap or degrading sparse gated associations to an approximate permanent.

## Why / Capability

`src/cffg/compiler/specialized/constraints.py:74` rejects every `alldifferent` factor with `n > 10` or `K > 10` because `_alldiff_raw` tracks all $2^K$ value subsets, and `src/cffg/vm/runtime_checks.py:119` runs exponential backtracking for feasibility. When row/column-ordered active support has bounded column-frontier width $w \le w_{\max}$ (e.g. $w \le 12$), frontier-occupancy DP computes the exact permanent $Z$ and every $(i, j)$ cofactor minor in $O(n K 2^w)$ states—solving the $24 \times 24$ tridiagonal assignment ($Z = F_{25} = 75{,}025$) and all 576 Fibonacci minors exactly, including outgoing weight `1` at the zero-incoming $(1, 24)$ entry.

## Acceptance Criteria

1. Replace `src/cffg/vm/runtime_checks.py:119`'s exponential `alldifferent` backtracking check with polynomial bipartite maximum matching (Hopcroft–Karp / Hall's marriage check) for all `n <= K`, so exact empty-support (`INFEASIBLE`) detection scales past `K = 10`.
2. Derive (in `docs/derivations/`) and implement exact log-space frontier-occupancy DP in `src/cffg/vm/csp.py` for square and rectangular (`n <= K`) `alldifferent` across both sum-product (`logsumexp`) and `semiring='max'`, computing exact Bethe node energy $\sum_i \mathbb{E}_{q_i}[\log A_i] - \log Z$ and every $(i, j)$ cofactor minor by deleting row $i$ and column $j$—explicitly including positions with incoming weight $A_{ij} = \text{NEG}$ (never dividing posterior marginals by zero).
3. Admit `n, K > 10` in `specialized/constraints.py` whenever structurally guaranteed `NEG` support yields frontier width $w \le w_{\max}$ (or dynamically re-verify support width if accelerated from cavity zeros, failing closed with a clear diagnostic pointing to `cff-cupz` `approx='bethe_permanent'` when dense support exceeds $w_{\max}$).
4. Qualify on the $24 \times 24$ tridiagonal assignment ($Z = 75{,}025$, all 576 minors $F_{\min(i,j)}F_{25-\max(i,j)}$ including $(1, 24) \mapsto 1$ at incoming `0`), 30 sparse square and rectangular ($K > n$) matrices against exact permutation enumeration, Hall-infeasible gated tracks (`INFEASIBLE` with factor attribution), vacuous cavities, `float32`/`float64` guards, and $n = 48$ banded tracking.
5. Recheck the support-width certificate after mask removal, slot reuse and
   restore. Bound workspace and total work for all minors separately from
   one partition pass. Local node energy implies exact global evidence
   only in the exact regime.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Change-path rows: **New factor or rule family** and **Runtime numerical or status invariant** (`src/cffg/vm/csp.py`, `src/cffg/compiler/specialized/constraints.py`, `src/cffg/vm/runtime_checks.py`, `src/cffg/vm/ledger.py`, `docs/derivations/`, `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`, `single-instance/vmap` (`Colony`), and `current/legacy checkpoint` `.cffgz` bundle reload.
