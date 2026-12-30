---
id: cpi-wew1
status: open
deps: [cff-y7bc]
links: []
created: 2026-12-09T23:32:53Z
type: task
priority: 2
assignee: coopwilliams
tags: [reduce-limitations]
---
# Search contingent policies directly on factored templates

## Why / Capability

`ContingentSearch` (`cff-y7bc`) currently requires flat single-variable transition and observation tables, forcing multi-variable models to pre-multiply cartesian joint state and observation spaces before planning. Running reachability-pruned contingent tree search directly over factored `Template`s / `Engine`s unlocks multi-step observation-contingent planning ("ask/probe now, condition later actions on the answer") on wide or deep multi-parent models without exponential joint-table blowup.

## Acceptance Criteria

1. Accepts a factored `Template` (or compiled `Engine`) with multiple latent state variables, multiple observation/goal ports, multiple control variables (or factored action sets), and multi-parent factors (`noisy_max`, `additive_logit`, `transition_mixture`, hybrid regime selectors) directly, without materializing global cartesian transition or observation tensors.
2. Expands only positive-probability (`> 0` / non-`NEG`) physically reachable observation branches using CFFG belief propagation and conditional predictive distributions, preserving every physically reachable hard-exclusion (`csp` / `NEG`) branch without conditioning on zero-probability observation events, enforcing an explicit branch/history expansion cap that reports a falsifiable `BUDGET_EXHAUSTED` status if reachable joint histories exceed budget, and matching exact contingent policy commitments and expected/generalised free-energy scores against the flat dense `ContingentSearch` oracle on small factored models across horizon depths `H >= 3`.
3. Demonstrates bounded node expansion and memory on a wide factored model (e.g. `>= 10` state factors / multi-channel observations where most joint observation tuples have zero or pruned probability) that would be intractable or wasteful to flatten, surviving exact-zero (`NEG`) sparse transitions, hard exclusions, missing/unobserved channels, and `float32` precision.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Operate on arbitrary valid factored `Template` topologies rather than hardcoding a specific 2-variable or HMM layout, and reuse warmed `Engine` / `Colony` executables across tree branches without triggering per-node XLA recompilations. Discrete counting/elimination checks may certify positive physical observation-branch reachability, but cannot replace `D17`'s causal intervention order, expected negative-log preference scoring, action search, or distinct reachable histories with a single weighted partition sum.
- Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/agents/contingent_search.py`, `src/cffg/agents/contingent.py`, `src/cffg/models/contingent.py`, `tests/test_contingent_search.py`, `docs/architecture/runtime-and-agents.md`, `docs/derivations/D17-contingent-policy-trees.md`).
- Duplicated execution surfaces: `host/JIT` and `single-instance/vmap` (`Colony` batched branch evaluations, if used) must agree with sequential `Engine` solves; `flooding/scheduled` applies to each underlying branch solve; `current/legacy checkpoint` is `N/A`.
