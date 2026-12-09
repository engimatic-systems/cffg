---
id: cps-apr7
status: closed
deps: []
links: []
created: 2026-12-09T16:11:34Z
type: task
priority: 3
assignee: coopwilliams
parent: cff-y7bc
tags: [reduce-limitations, planning]
---
# Search causal observation trees for the minimum-loss contingent commitment

## Background in Plain English — WHY

A decision to pay for an observation can depend on which later action each answer makes worthwhile. The current template enumerates every action prefix and stops after two readings.

## Outcomes / Acceptance Criteria — WHAT

1. Meet cff-y7bc §§1.1–1.5, 3.1–3.3 and the discrete parts of §§3.4 and 4.1. Compare selected policies and physical losses to independent enumeration at depths one, two and three. Compare against both H5 execution policies on a diagnostic task.
2. At zero pruning tolerance, skip impossible readings and provably dominated policies. With a positive threshold, expose incomplete branches and replan from the actual conditioned belief. Report an explicit failure when a budget or hard exclusion prevents completion.
3. Demonstrate sparse, vacuous, float32 and float64 inputs and depth four or greater. Keep the existing serialized planner readable and executable.

## Methodological Suggestions — HOW

Architecture row “Runtime numerical or status invariant.” The causal update can be a host contraction with a vectorized sibling axis checked against scalar enumeration. The dedicated search has no flooding schedule, JIT callback, checkpoint, or new serialized IR. Treat zero-mass histories separately from positive but numerically unresolved events.

## Future work

The sibling ticket implements the hybrid action cliques in cff-y7bc. Learned pruning heuristics are outside this implementation.

## Definitions

A commitment specifies an action for each observation history. Physical loss averages negative log preference over actual observation probabilities. A hard exclusion assigns a possible outcome preference zero. H5 is the existing per-time-step action planning objective.


## Notes

**2026-12-09T16:11:34Z**

Does D17 optimize policy count, posterior mass, or physical loss? Its uniform full-policy prior makes joint MAP minimize physical loss. Unreachable continuations have zero cost, and exact ties select the first available action. An unexamined positive branch can have infinite loss. Source: docs/DERIVATIONS.md D17 and models/contingent_validation.py; confidence high.

**2026-12-09T16:16:58Z**

Implementation and focused validation: 11 new cases passed in 0.36 s. Enumeration checks every depth-1, 2 and 3 binary commitment in both precisions. At depth 3 with 400 potential histories, cue price 2.8 gives search loss 15.691373 vs 16.091373 for each measured H5 baseline. At price 1, rolling H5 ties search. Final short-suite validation will cover this commit together with the sibling hybrid change.

**2026-12-09T16:32:53Z**

Validated the final code with the complete dashboard run: 3,598 passed, 2 skipped, no failures. The measured 652.809 s exceeds the 600 s target. The 11 discrete cases took 0.36 s in the focused suite. The higher-price advantage and lower-price tie are reported in PR #287.
