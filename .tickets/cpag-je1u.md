---
id: cpag-je1u
status: in_progress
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

