---
id: cn-8msd
status: closed
deps: [cn-1qob, cn-p78z]
links: []
created: 2026-12-23T06:24:05Z
type: task
priority: 2
assignee: coopwilliams
parent: cn-9y6j
tags: [noumenal]
---
# Search over routes and bounded controls with public CFFG scores

Test joint choice of a route and a real command on Boat, Rover and Adaptive Robot.

## Design

Reference rows Runtime numerical or status invariant and Learnable or checkpoint feature. Inspect factor accounting and check independent numerical predictions.
No runtime changes. Architecture index consulted. Engine, Colony, learning, host/JIT, ledger, checkpoint and Studio implementation changes N/A. Use existing public surfaces.

## Acceptance Criteria

Reproduce original tasks as controls. Separately measure mixed extensions with equal observations, baselines, known limits and replayable trials. Check infeasible and numeric failures.

## Notes

**2026-12-23T06:33:02Z**

Can Colony expose exact candidate costs? Center a conditional linear Gaussian Template, bind distinct terminal observations, sum owner totals in fe_breakdown after require_converged. Sources src/cffg/colony.py:168 and src/cffg/readouts/energy.py:21. High confidence. Reusing a quadratic requires a candidate-independent covariance.

**2026-12-23T06:35:27Z**

Four focused search checks passed. Native export reproduced with isolated uv packages. All three reference comparisons ran, followed by paired mission variants. Limits include the Rover straight approach and predictive Robot trials. See D24. Run integrated trial and dashboard next.
