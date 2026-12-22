---
id: cff-va5z
status: open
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
4. Hostile inputs: exercise improper/non-positive $\alpha^0$ rejection, exact
   `NEG` structural zeros (`0` counts), sparse positive `float32` priors without
   cancellation, $N = 32$ tied slices at $10\times$ cardinality, and `Colony`
   batching; update `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`, and
   `docs/architecture/arenas-and-hybrid.md`, and pass
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Never duplicate independent priors per slice; parameter tying must follow the
  declared `equality` tree in `Template` and survive `.cffgz` round-trips and
  compact plate expansion.
- Change-path row: **New factor or rule family** / specialized parameter-edge
  composite (`docs/architecture/README.md`, `specialized/`, `execution/`,
  `ledger_terms.py`, `outer_chart.py`, `readouts/parameters.py`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`
  (`mixed` and `OuterTrustRegionStrategy`), and `single-instance/vmap` (`Colony`);
  `current/legacy checkpoint` is `N/A` (`Template` IR schema unchanged).
