---
id: cpag-je1u
status: closed
deps: []
links: []
created: 2026-11-28T22:05:29Z
type: task
priority: 1
assignee: coopwilliams
parent: cehg-juww
---
# Test whether adjacent action pairs preserve coordinated plans

## Background in Plain English

Two successive pushes sometimes need opposite signs. The planner in #273 reports the right odds for each push on its own and still assigns half its mass to the wrong combinations. Cooper asked to try retaining the dependence between neighbors.

## Outcomes / Acceptance Criteria

1. Declare a distribution that shares the middle action between every two neighboring pairs. Reproduce the two-step opposite-push probability within 0.001 and the original first-action switch for both destinations within 0.05 of enumerated probabilities.
2. Account for the complete variational free energy, including the entropy of the joint action distribution. Compare arbitrary distributions and coordinate updates to independent small enumerations, with odd and even horizons and sparse support. Cover float32 and float64 sources, zero budget, singleton choices and partial goals. The supported Gaussian inputs are proper with fixed observation geometry. An entirely uninformative observation matrix is valid.
3. Show linear work per sweep for fixed dimensions without enumerating full paths. Measure the 15- and 150-step cases, report time and sweep count separately, and distinguish short-reference accuracy from long-horizon stationarity.
4. Identify where this distribution still loses dependence. Quantify that limitation on a short example.

## Methodological Suggestions

One suitable family retains the exact continuous state conditioned on actions and goals and uses a first-order Markov distribution over actions. Try forward conditional means and a backward conditional quadratic to update each transition row. The relevant architecture row is Runtime numerical or status invariant. This is a standalone research comparison. Engine, schedules, Colony, rolling, JIT, serializer and dashboard surfaces are N/A at this stage.

## Future work

Parent cehg-juww owns public approximate planning and model admission. This trial measures whether the paired messages warrant that integration.

## Definitions

A pair probability is the chance of two particular consecutive actions under the plan. A first-order Markov distribution lets the next action depend on the preceding action. A sweep updates the plan from one end of the horizon to the other.


## Notes

**2026-11-28T22:09:19Z**

At 7fd5dcb, all adjacent action pairs share their middle action under one Markov action distribution. The research calculation fits the absolute variational free energy while retaining the Gaussian state distribution conditional on actions and goals. Independent dense path sums checked arbitrary input distributions, the optimizer's row updates and the returned joint law. See docs/DERIVATIONS.md D3.6 for the derivation.

The opposite-push probability was 0.999999632, equal to enumeration and up from 0.5 with independent actions. Changing the final destination in the retained two-step case switched the preferred first action from 0 (0.98874044) to 2 (0.97020396). Maximum first-action error was 1.32e-14 on the float64 benchmark. Float32 source arrays also passed, with host calculations in float64.

| Horizon and final goal | Energy gap from exact NLL, independent / paired (nats) | Sweeps, independent / paired | Warm paired sweep including score | Full solve, independent / paired |
| --- | --- | --- | --- | --- |
| 15, 0 | 0.25283 / 0.13800 | 14 / 11 | 0.766 ms | 5.82 / 9.59 ms |
| 15, 2 | 0.02079 / 0.00413 | 8 / 7 | 0.745 ms | 3.61 / 6.58 ms |
| 150, 0 | unmeasured | 29 / 22 | 7.35 ms | 113 / 186 ms |
| 150, 2 | unmeasured | 38 / 28 | 7.39 ms | 145 / 228 ms |

The work per sweep is O(T K²) at fixed continuous dimensions. Increasing horizon tenfold multiplied median paired sweep time by 9.59 and 9.92. Full solve times include model setup and convergence checks. All twelve retained solves converged. The H15 first-action errors slightly increased, from 1.27e-7 / 1.90e-7 to 1.37e-7 / 1.92e-7 for the two destinations. H150 has a cost and stationarity reference only.

## Bad news

The symmetric three-step swap fixture has exact endpoint-opposition probability 0.83704 while every adjacent pair is uniform. Even the global minimum in this family gives endpoint opposition 0.5, with an unavoidable energy gap of 0.30292 nat. The calculation can also explicitly refuse positive action probabilities too small to represent. On the retained 15- and 150-step cases each paired sweep cost about twice as much as an independent sweep.

Reproduce with uv run --frozen python tools/paired_goal_benchmark.py --output /tmp/paired-goals.json. Seven warm sweep-plus-score samples and three fresh-model solves per method and destination, single host and single-thread numerical libraries. Archived H15 reference from #218 and fresh enumeration of both 14,348,907-path results agreed bitwise. The full clock and source digest record is ~/agent-share/cffg-paired-action-goals/benchmark.json, SHA-256 b25d272c267ec91b053925071720e5368e551b30c5dcf8dde9d65fe86c95c6cf.

Validation used uv run --frozen --no-sync pytest -q tools/paired_goal_score_check.py tools/compact_goal_score_check.py (30 passed), py_compile, tk dep cycle and git diff --check. Isolated tooling and derivation only. There are no changes to the public inference package, dependencies, dashboard or default selection. Parent cehg-juww retains the public integration decision.
