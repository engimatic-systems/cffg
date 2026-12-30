---
id: cff-16sy
status: open
deps: [cff-94mg, cff-tn98]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, nethack, navigation, sparse, plates]
---
# Execute sparse action-conditioned transitions and learn over distinct destinations

## Why / Capability

A state may have thousands of possible locations and only a few outgoing arcs.
Support an action-conditioned transition without allocating a square table,
including during learning and reverse messages.

## Acceptance Criteria

- Register fixed-capacity neighbors[U,K,D] with valid indices and padded
  slots. Normalize over destinations for each action and source. Validate row
  sums, illegal padding, missing rows and learned support before compile and
  parameter replacement. Use O(U K D) storage and work for one sweep.
- Compare both message directions, action selection, marginals, signed BFE and
  MAP traceback to dense transition_mixture at K=32. Coalesce duplicate
  destinations before max, entropy or learning. Two stay arcs of .3 must beat
  a .4 move. Aggregate Dirichlet concentrations without pretending the arc was
  observed.
- Verify sparse update counts and novelty against the same declared
  approximation in D01, including one-way and disconnected states. Test
  explicit zeros, all-impossible and vacuous messages, f32/f64, overrides,
  persistence and failed rebinds.
- At K=2048, U=16, D=10 target a warm sweep under 5 ms on a named host and
  under 5 MiB for the basic index and probability tables. Report learners,
  messages, padding, reverse indices and peak workspace separately. Audit
  compiled intermediates for dense expansion.
- Rebind changing legal arcs and measurement masks without retracing
  at fixed shape, including a forbidden-to-live update. A missing
  observation must not remove a physical arc.
  Reject stale parameters and incoherent learner support changes.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family and Learnable or checkpoint feature. Audit
  kernels, compiler, ledger, learner, estimator and solver. Test host/JIT,
  flooding/scheduled and two-pass, single/vmap, current/legacy reload.
- No Studio, learned component birth or spatial rules required. Resolve item 3
  in docs/todo-notes/engine-refinements.md on delivery.

## Notes

**2026-12-23T20:57:12Z**

What exactly fits? At the stated shape int32 indices and float64 probabilities use 3.75 MiB. Adding float64 concentrations brings that to 6.25 MiB. Exact arithmetic, high confidence. See Dirichlet aggregation (https://arxiv.org/abs/1810.09790) for grouping indistinguishable arcs.
