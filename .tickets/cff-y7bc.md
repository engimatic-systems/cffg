---
id: cff-y7bc
status: closed
deps: [cps-apr7, cps-dgm2]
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

Standard LAIF planning (`H5`) chooses one separate action distribution per time step, so at planning time it scores an initial information-gathering action as if later steps will take one averaged move across all possible answers rather than tailoring each later move to the answer received. The existing contingent planner (`S4`, `chr-d760`) solves small depth-1 and depth-2 branching plans by encoding every observation history into dense `A^3 x A^2` conditional probability tables inside a `Template`, capping plans at depth 2, 256 histories, and 1,000,000 table entries. That cap blocks both multi-test sequential diagnosis at depth 3 to 6 and wide question-then-act models such as Wren (`8 x 46` actions per turn). Meanwhile, in hybrid continuous-discrete planning (`Engine.plan_hybrid`, `cpag-je1u`), `D3.6` pairs only adjacent actions (`w = 2`), missing delayed action coordination separated by two or more steps (`0.5` versus `0.83704` exact opposition probability on the three-step swap benchmark).

Moving contingent planning out of flat `Template` CPT materialization into a reachability-pruned branch-and-bound / AO* policy-tree search unlocks deeper and wider conditional commitments, while parameterizing `plan_hybrid` to accept optional wider action cliques (`w in {2, 3, 4}`) recovers multi-step delayed hybrid maneuvers.

## Outcomes / Acceptance Criteria — WHAT

1.1 A dedicated contingent policy-tree planner evaluates conditional discrete policies at horizons 3 through 6 without materializing dense `A^(d+1) x A^d` prefix tables in `Template` JSON or `.cffgz` bundles.
1.2 The search optimizes `docs/DERIVATIONS.md` D17's selected contingent policy commitment `pi*` and its physical expected preference loss `L(pi*)`, pruning zero-mass or below-threshold (`prune_prob_tol`) observation branches and action subtrees provably dominated under derived upper and lower loss bounds (`docs/DERIVATIONS.md` D17). Computing exact soft Gibbs partition sums (`F`) or action marginals summed over pruned dominated policies is not required (optional deterministic `[lower, upper]` bounds on `F` may be reported when requested).
1.3 At `prune_prob_tol = 0.0` (an optional modeler flag defaulting to `0.0`, where only zero-mass histories and provably dominated action subtrees are pruned), the search recovers D17's exact optimal contingent policy commitment and physical expected loss `L(pi*)` on independent depth-1 through depth-3 enumeration oracles within dtype-scaled tolerance under D17's deterministic tie-breaking order.
1.4 When a caller sets `prune_prob_tol > 0.0` and a low-probability, positive-mass observation history is pruned, `ContingentPolicy` marks that branch explicitly as `UNEXPANDED` (distinct from zero-mass `UNREACHABLE` histories) and never substitutes an unchecked default action that could violate a hard zero-preference exclusion inside the unexpanded subtree:
  1.4.1 Direct precommitted action lookup on an `UNEXPANDED` history reports/raises an explicit `UNEXPANDED` branch status rather than returning a guessed action.
  1.4.2 A continuation helper (`step_or_replan` / `replan_from`) solves from the newly realized belief state when an `UNEXPANDED` observation actually occurs at execution time (where its conditional probability is now `1.0`), respecting all hard zero-preference exclusions on that branch.
1.5 On a sequential paid-question or multi-test diagnostic POMDP whose branching exceeds `S4`'s 256-history or 1,000,000-entry flat-CPT limit, the contingent planner selects the information-gathering conditional plan and achieves strictly lower exact physical expected loss — evaluated analytically by exact expectation over the true generative observation tree (zero Monte Carlo variance and under ~2 seconds in the default short suite, with larger Wren-scale benchmarks marked `@pytest.mark.slow` or placed under `tools/`) — than both fixed open-loop `H5` marginal planning and every-tick receding-horizon `RollingAgent` replanning under the factorized `H5` objective.
2.1 `plan_hybrid` (`src/cffg/hybrid_goal_paired.py`, `docs/DERIVATIONS.md` D3.6) exposes an optional modeler flag `clique_width` (`w in {2, 3, 4}`, defaulting to `w = 2`) with `O(T K^w)` work per sweep and, at `clique_width = 3`, recovers the three-step swap endpoint-opposition probability (`0.83704` exact, where `w = 2` yields `0.5`) within `0.01`.
3.1 Zero-probability (`UNREACHABLE`) observation histories contribute zero cost and require no executable action, while zero preference across every valid commitment reports infeasibility cleanly.
3.2 Vacuous priors and uninformative observation channels preserve finite, neutral branch scores without `0 * inf` or `NaN`.
3.3 Float32 and float64 executions use dtype-scaled numeric guards, and an optional modeler node-expansion budget flag (`max_nodes`) terminates unpruned worst-case trees with a falsifiable budget-exhausted status rather than unbounded memory growth.
3.4 Scale checks pass at depth >= 4 on sparse-reachability diagnostic trees and at horizon `T >= 30` for `clique_width = 3` in `plan_hybrid`.
4.1 `docs/LIMITATIONS.md` (`H5`, `S4`, and hybrid partial-goal notes), `docs/DERIVATIONS.md` (`D3.6` and `D17`), and `README.md` are updated in place to document the expanded contingent and hybrid clique contracts and optional modeler flags.

## Methodological Suggestions — HOW

These methods are optional suggestions; the implementer may choose another sound design that meets every outcome above.

Because this frontier spans discrete contingent policy search and hybrid junction-clique planning, **split it into at least two single-session child tickets before writing code** (one for reachability-pruned AO* / branch-and-bound contingent search in `contingent.py`, and one for configurable `clique_width` junction-clique updates in `hybrid_goal_paired.py`, plus optional beam pruning on switching-`(A, Q)` hybrid chains above 4,096 paths). For discrete AO* search, cache belief-state forward steps (along with the conditioned belief needed by `step_or_replan` at any `UNEXPANDED` frontier leaf) by action-observation prefix and bound remaining horizon loss using admissible optimistic preference bounds so dominated actions prune early without expanding all `(A * O)^d` histories. Keep existing `build_contingent` depth-1/2 serialized templates working as an exact small-model reference (including soft Gibbs `F` where dense templates are used).

Architecture change-path rows: **Runtime numerical or status invariant** (`src/cffg/contingent.py`, `src/cffg/hybrid_goal_paired.py`, `src/cffg/hybrid_goal_planning.py`, `src/cffg/engine.py`, `src/cffg/run_results.py`). **New IR field** and **New factor or rule family** are deliberately excluded (`N/A`) unless a serialized contingent-search spec is added to `AgentSpec`.

Duplicated execution surfaces checked:
- `host/JIT`: host AO* tree expansion and any JIT-compiled belief-step or clique-sweep kernels must agree on branch probabilities, loss bounds, and termination statuses.
- `flooding/scheduled`: deliberately excluded (`N/A`) for the dedicated tree-search and Markov-clique planners, which orchestrate exact step transitions and forward-backward clique sweeps rather than loopy graph coloring; underlying single-step `Engine` beliefs continue to use standard schedules.
- `single-instance/vmap`: evaluate batched sibling branch rollouts with `vmap` where shapes match, and verify parity against sequential branch evaluation.
- `current/legacy checkpoint`: deliberately excluded (`N/A`) unless contingent search settings are persisted in `.cffgz`; existing `build_contingent` bundles retain full compatibility.

## Future work

Amortized value heuristics or learned branch-pruning policies beyond exact admissible AO* bounds remain future research if horizons beyond depth 6 are needed.

## Definitions

- **Action-clique width (`clique_width` / `w`):** The number of consecutive discrete actions coupled together in one local marginal factor of a chain variational distribution (`w = 1` is mean-field, `w = 2` is first-order Markov pairs, `w = 3` couples triples `(u_{t-1}, u_t, u_{t+1})`).
- **AO* / branch-and-bound search:** An AND-OR tree search algorithm (where agent actions are OR choices and environment observations are chance AND branches) that expands promising branches first and prunes action subtrees whose optimistic loss bound cannot beat the best complete policy commitment found so far.
- **Conditional probability table (CPT):** A dense array storing outcome probabilities for every combination of parent states.
- **Contingent policy:** A branching plan that assigns a conditional action to each expanded sequence of future observations rather than choosing one fixed action marginal per step.
- **Lagrangian Active Inference (LAIF):** Formulating active-inference perception and planning as stationary-point message passing on a constrained Forney-style factor graph.
- **Open-loop vs receding-horizon `H5` planning:** Open-loop `H5` fixes per-step action marginals `q(u_t)` at `t = 0`; receding-horizon `H5` (`RollingAgent`) re-solves a factorized `H5` window after each realized observation `o_t`, but at `t = 0` still scores initial probing actions under a factorized (unbranched) future action posterior.
- **Reachability mass:** The physical probability of observing a particular observation sequence under the model's prior, transitions, and chosen prefix actions (`docs/DERIVATIONS.md` D17).
- **`UNEXPANDED` vs `UNREACHABLE` history:** An `UNREACHABLE` history has exact physical probability zero (`r_h = 0`) and needs no action; an `UNEXPANDED` history has positive physical probability (`0 < r_h < prune_prob_tol`) that was skipped under probability pruning and requires on-demand replanning (`step_or_replan`) if entered at execution time.
- **Vacuous prior / channel:** A uniform prior or observation likelihood carrying zero information.
- **`vmap`:** JAX's vectorizing transformation for evaluating one compiled function across a batch of branches or instances.

## Notes

**2026-12-09T16:12:01Z**

Implementation split, prerequisite --> dependent. Both roots are ready in parallel. cps-apr7 (causal search) --> cff-y7bc <-- cps-dgm2 (hybrid cliques). The parent closes only after both sets of measurements.

**2026-12-09T16:32:53Z**

Both implementation children are complete on feature/contingent-policy-search in PR #287. Full uv run python tools/dashboard.py --run-suite completed in 652.809 s with 3,598 passed, 2 skipped and no failures. Previous run 646.911 s. The complete suite exceeds 600 s. The price-2.8 cue experiment improved 0.4 over fixed and rolling H5. At price 1 rolling and contingent tie. These limits and the two scalable clique comparisons are visible in the PR. Awaiting normal review.
