---
id: cff-va5z
status: closed
deps: [cff-5xmr]
links: []
created: 2026-12-21T19:03:37Z
type: feature
priority: 1
assignee: coopwilliams
tags: [compiler, vmp, dirichlet, derivations]
---
# Support in-graph Dirichlet equality-tree parameter tying across N VMP likelihoods (D06a)

## Why / Capability

`docs/derivations/D06a-vmp-dirichlet-edges.md` (§D06a.1–D06a.2 and Theorem)
derives and claims in-graph Dirichlet VMP parameter sharing across $N$ likelihood
factors via `equality` trees ($\alpha = \alpha^0 + \sum_{a=1}^N n_a$,
*"Equality trees sharing one Dirichlet parameter across $N$ factors telescope
mechanically"*). However, `src/cffg/specialized/discovery.py:121-126,172-188`
currently hard-rejects any `param_edges` variable wired to an `equality` factor
or more than one likelihood (`"not available in D6a"`), blocking Part II Fig. 7's
canonical multi-slice in-graph Dirichlet motif (`Dir(A)` branched through `=`
nodes across $t = 1 \dots T$). Compiling tied Dirichlet parameter trees brings
runtime admission into parity with `D06a`.

## Acceptance Criteria

1. Extend `src/cffg/specialized/discovery.py`, `composites.py`, `synchronous.py`,
   `schedule_program.py`, and `ledger_terms.py` (following `GoalParameterPlan`'s
   single-owner pooling pattern in `D06c`) to admit one `dirichlet` prior wired
   through an acyclic `equality` tree to $N \ge 1$ `MEAN_FIELD` likelihoods
   (`categorical`, `matrix_cat`, `transition_mixture`) of matching table layout,
   while still rejecting cyclic parameter wires, mismatched table shapes/axes,
   multiple Dirichlet priors on one component, or missing `MEAN_FIELD` beads.
2. Pool fractional counts $\alpha = \alpha^0 + \sum_{a=1}^N n_a$ synchronously
   across all $N$ tied likelihoods (including across distinct structural shape
   groups), broadcast $\mathbb{E}_{q(\theta)}[\log \theta]$ to all readers,
   assign one reduced `OuterChart` coordinate per tied Dirichlet owner, and
   charge $\log B(\alpha^0) - \log B(\alpha) + (\alpha - \alpha^0 - \sum_a n_a)\cdot\mathbb{E}[\log\theta]$
   exactly once in `Engine.bfe` and `Engine.fe_breakdown` (with
   `Engine.dirichlet_marginals` reporting the pooled posterior).
3. Verify `D06a`'s equivalence theorem end-to-end on multi-slice HMM and rollout
   templates ($N \ge 4$): converged posterior concentrations match out-of-graph
   `Learnables` (`Dirichlet.fold`) entrywise at the same structural fixed point,
   and off-coordinate damped / trust-region states match the literal `N + 1`
   node-plus-equality-edge VFE sum.
4. Hostile inputs (`AGENTS.md` contract): improper/non-positive $\alpha^0$
   rejection, exact `NEG` (`0` counts), sparse positive `f32` priors without
   cancellation, $N = 32$ tied slices at $10\times$ cardinality, and `Colony`
   batching; update `CAPABILITIES.md`, `LIMITATIONS.md`, and `arenas-and-hybrid.md`.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what gets unified or deleted (`none`
  with evidence). Tying must follow `Template` `equality` trees and survive
  `.cffgz` round-trips and compact plate expansion (no per-slice prior copies).
- Change-path row: **New factor or rule family** (specialized parameter-edge
  composite). Standing `AGENTS.md` surfaces (`host/JIT`, `flooding/scheduled`,
  `single/vmap`); `current/legacy checkpoint` N/A (IR schema unchanged).

## Notes

**2026-12-27T06:04:44Z**

Pre-code design check — New factor or rule family. Reuse Template equality topology, pooled group-row addressing and the two packed concentration/count slots. Trace each tree from one prior factor (blob reuse does not tie owners). Mark all carriers and absorb parameter equalities, pool raw counts before any structural update or damping, and charge the combined parameter term once using the evaluated state. Alias count slots in one outer chart coordinate with the prior held fixed. Remove direct-only admission and duplicate prior storage. No new IR, runtime, archive version or wrapper. Check host/JIT, flooding/mixed, single/vmap, compact/expanded plates and current .cffgz, legacy checkpoint N/A. Compiler/runtime probes at 61f452d3 found both schedules share the restricted sweep, D6c pools by blob and D6a layouts fix the structural cards. Confidence high from specialized/discovery.py, schedule_program.py, execution/synchronous.py and goal_parameters.py.

**2026-12-27T06:25:54Z**

Landed in d9852005. One D6a parameter coordinate and ledger term per prior, independent of blob reuse. Reused D6c group-row pooling, removed direct-only admission. The scheduled path delegates the same restricted sweep. Four-slice HMM and rollout agree with Learnables and literal off-coordinate VFE, plus 32-reader dual-dtype sparse Colony and plate/bundle coverage. Initial dashboard exposed missing compiler export and narrow chart metadata tests. Fixed and verified 84 focused tests and uv run python tools/dashboard.py --run-suite (3941 passed, 328s), docs, cycles and whitespace. GFE goals keep D6c semantics. Next in stack is cff-r864.
