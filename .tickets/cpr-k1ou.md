---
id: cpr-k1ou
status: closed
deps: [cff-94mg]
links: []
created: 2026-12-17T19:10:01Z
type: bug
priority: 1
assignee: coopwilliams
tags: [vmp, support, numerics]
---
# Distinguish empty mean-field support from impossible model evidence in Engine.run

Two anti-diagonal MEAN_FIELD matrix_cat factors with binary priors [0.9, 0.1] admit finite assignments. VMP can still lose every category through fractional averages of log zeros. The ordinary controller then reports INFEASIBLE for that variational trajectory. Decimation now proves contradictions separately. Standalone inference needs the same distinction in its status and diagnostics.

## Design

Follow Runtime numerical or status invariant and New factor or rule family. Compare host and JIT, flooding and scheduled sweeps, single and batched runs, support checks, energy and failure attribution. Checkpoint changes are N/A. Keep the decimation proof independent of variational support.

## Acceptance Criteria

Use the satisfiable graph in tests/test_csp.py and a true contradiction under bound evidence. Distinguish a failed variational family or trajectory from exact empty support. Preserve literal and sentinel log zeros, vacuous messages, sparse positive mass and nonfinite failure precedence. Exercise both precisions, larger domains and isolated members in a permuted Colony. Include registered discrete potentials.

## Notes

**2026-12-23T06:55:42Z**

A failed member now checks committed domains and live model support independently before reporting infeasibility. Otherwise the variational_failure status preserves attribution and allows decimation to continue. The runtime, CSP, registered kernel, iteration, Colony and ownership selection passed (157 tests). Host parity and fresh versus resumed collapse passed in both schedules. Full dashboard validation follows at the stack head.

**2026-12-23T07:45:57Z**

PR #357 review found that locally feasible constraints and compact bindings could hide multi-hop contradictions, and interval intersections lost their proof. Reproduced all six cases, then extended domain propagation through the shared predicates and preserved empty intervals in both result paths. Filtered runs on this branch passed 174 tests including a float32 registered binding in Colony that forbids dense materialization. A surviving fixed point remains inconclusive on loops. Integrated dashboard validation is recorded on the stack tip.
