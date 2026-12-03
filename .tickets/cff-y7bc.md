---
id: cff-y7bc
status: open
deps: []
links: []
created: 2026-12-03T05:12:29Z
type: feature
priority: 3
assignee: coopwilliams
tags: [reduce-limitations, planning, contingent, hybrid]
---
# Add reachability-pruned contingent policy search beyond depth 2 and wider hybrid action cliques

## Background in Plain English — WHY

This ticket tracks Proposal #19 from the limitations roadmap (`docs/LIMITATIONS.md` `H5`, `S4`, and `D3.6` hybrid planning).

Standard LAIF planning (`H5`) chooses one separate action distribution per time step, so it cannot commit to a branching plan such as "ask question Q now; if the user answers yes, take move A, otherwise take move B." The existing contingent planner (`S4`, `chr-d760`) solves small depth-1 and depth-2 branching plans by encoding every observation history into dense `A^3 x A^2` conditional probability tables inside a `Template`, capping plans at depth 2, 256 histories, and 1,000,000 table entries. That cap blocks both multi-test sequential diagnosis at depth 3 to 6 and wide single-step question-then-act models such as Wren (`8 x 46` actions per turn). Meanwhile, in hybrid continuous-discrete planning (`Engine.plan_hybrid`, `cpag-je1u`), `D3.6` pairs only adjacent actions (`w = 2`), missing delayed action coordination separated by two or more steps (`0.5` versus `0.83704` exact opposition probability on the three-step swap benchmark).

Moving contingent planning out of flat `Template` CPT materialization into a reachability-pruned branch-and-bound / AO* policy-tree search unlocks deeper and wider conditional plans, while parameterizing `plan_hybrid` to support small junction-tree action cliques (`w in {2, 3, 4}`) recovers multi-step delayed hybrid maneuvers.

## Outcomes / Acceptance Criteria — WHAT

1.1 A dedicated contingent policy-tree planner evaluates conditional discrete policies at horizons 3 through 6 without materializing dense `A^(d+1) x A^d` prefix tables in `Template` JSON or `.cffgz` bundles.
1.2 Observation branches with zero or below-threshold physical reachability mass and action subtrees provably dominated by derived upper and lower objective bounds are pruned during search, with formal bound derivations in `docs/DERIVATIONS.md` D17.
1.3 At zero pruning tolerance (`prune_tol = 0`), the search recovers the exact optimal contingent policy and objective value on independent depth-1 through depth-3 enumeration oracles within dtype-scaled tolerance.
1.4 On a sequential question-then-act or multi-test diagnostic benchmark whose action/observation branching exceeds `S4`'s 256-history or 1,000,000-entry flat-CPT limit, the pruned contingent planner selects the information-gathering conditional plan and achieves strictly better realized utility than factorized open-loop marginal planning (`H5`).
2.1 `plan_hybrid` (`src/cffg/hybrid_goal_paired.py`, `docs/DERIVATIONS.md` D3.6) accepts a configurable action-clique width `w in {2, 3, 4}` with `O(T K^w)` work per sweep and recovers the three-step swap endpoint-opposition probability (`0.83704` exact, where `w = 2` yields `0.5`) within `0.01`.
3.1 Zero-probability observation histories contribute zero cost and require no executable action, while zero preference across all reachable commitments reports infeasibility cleanly.
3.2 Vacuous priors and uninformative observation channels preserve finite, neutral branch scores without `0 * inf` or `NaN`.
3.3 Float32 and float64 executions use dtype-scaled numeric guards, and an explicit node-expansion budget terminates unpruned worst-case trees with a falsifiable budget-exhausted status rather than unbounded memory growth.
3.4 Scale checks pass at depth >= 4 on sparse-reachability diagnostic trees and at horizon `T >= 30` for width `w = 3` in `plan_hybrid`.
4.1 `docs/LIMITATIONS.md` (`H5`, `S4`, and hybrid partial-goal notes), `docs/DERIVATIONS.md` (`D3.6` and `D17`), and `README.md` are updated in place to document the expanded contingent and hybrid clique contracts.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design that meets every outcome above.

Because this frontier spans discrete contingent policy search and hybrid junction-clique planning, **split it into at least two single-session child tickets before writing code** (one for reachability-pruned AO* / branch-and-bound contingent search in `contingent.py`, and one for width-`w` junction-clique updates in `hybrid_goal_paired.py`, plus optional beam pruning on switching-`(A, Q)` hybrid chains above 4,096 paths). For discrete AO* search, cache belief-state forward steps by action-observation prefix and bound remaining horizon cost using admissible optimistic preference bounds so dominated actions prune early without expanding all `(A * O)^d` histories. Keep existing `build_contingent` depth-1/2 serialized templates working as an exact small-model reference.

Architecture change-path rows: **Runtime numerical or status invariant** (`src/cffg/contingent.py`, `src/cffg/hybrid_goal_paired.py`, `src/cffg/hybrid_goal_planning.py`, `src/cffg/engine.py`, `src/cffg/run_results.py`). **New IR field** and **New factor or rule family** are deliberately excluded (`N/A`) unless a serialized contingent-search spec is added to `AgentSpec`.

Duplicated execution surfaces checked:
- `host/JIT`: host AO* tree expansion and any JIT-compiled belief-step or clique-sweep kernels must agree on branch probabilities, free-energy bounds, and termination statuses.
- `flooding/scheduled`: deliberately excluded (`N/A`) for the dedicated tree-search and Markov-clique planners, which orchestrate exact step transitions and forward-backward clique sweeps rather than loopy graph coloring; underlying single-step `Engine` beliefs continue to use standard schedules.
- `single-instance/vmap`: evaluate batched sibling branch rollouts with `vmap` where shapes match, and verify parity against sequential branch evaluation.
- `current/legacy checkpoint`: deliberately excluded (`N/A`) unless contingent search settings are persisted in `.cffgz`; existing `build_contingent` bundles retain full compatibility.

## Future work

Amortized value heuristics or learned branch-pruning policies beyond exact admissible AO* bounds remain future research if horizons beyond depth 6 are needed.

## Definitions

- **Action-clique width (`w`):** The number of consecutive discrete actions coupled together in one local marginal factor of a chain variational distribution (`w = 1` is mean-field, `w = 2` is first-order Markov pairs, `w = 3` couples triples `(u_{t-1}, u_t, u_{t+1})`).
- **AO* / branch-and-bound search:** An AND-OR tree search algorithm (where agent actions are OR choices and environment observations are chance AND branches) that expands promising branches first and prunes subtrees whose optimistic cost bound cannot beat the best complete policy found so far.
- **Conditional probability table (CPT):** A dense array storing outcome probabilities for every combination of parent states.
- **Contingent policy:** A branching plan that assigns a conditional action to each reachable sequence of future observations rather than choosing one fixed action marginal per step.
- **Lagrangian Active Inference (LAIF):** Formulating active-inference perception and planning as stationary-point message passing on a constrained Forney-style factor graph.
- **Open-loop marginal planning:** Inferring per-timestep action distributions `q(u_t)` that do not condition future actions on unrealized intermediate observations (`H5`).
- **Reachability mass:** The physical probability of observing a particular observation sequence under the model's prior, transitions, and chosen prefix actions.
- **Vacuous prior / channel:** A uniform prior or observation likelihood carrying zero information.
- **`vmap`:** JAX's vectorizing transformation for evaluating one compiled function across a batch of branches or instances.


