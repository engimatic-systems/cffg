---
id: cpr-k1ou
status: open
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
