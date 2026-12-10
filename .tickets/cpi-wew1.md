---
id: cpi-wew1
status: open
deps: [cff-y7bc]
links: []
created: 2026-12-09T23:32:53Z
type: task
priority: 2
assignee: coopwilliams
tags: [reduce-limitations]
---
# Search contingent policies directly on factored templates

## Background in Plain English — WHY
ContingentSearch takes one state index and one observation index. Building dense matrices over every joint assignment makes a model with several state or observation variables expensive to use.

## Outcomes / Acceptance Criteria — WHAT
1. Accept a factored Template or Engine with multiple variables and multi-parent factors.
2. Expand only reachable observation histories and evaluate policies without constructing global joint transition or observation matrices.
3. Match exact action choices and policy scores on small models with a dense reference.
4. Demonstrate bounded work on a factored model with unreachable observation histories.

## Methodological Suggestions — HOW
These suggestions are optional; the implementer may choose another sound method. Reuse template inference for conditional beliefs and compare with the flat oracle on an analytically tractable model. Architecture change-path row: **Runtime numerical or status invariant** (`src/cffg/contingent_search.py`, `src/cffg/engine.py`). Duplicated execution surfaces: `host/JIT` and `single-instance/vmap` branch rollouts must agree; `flooding/scheduled` applies to each underlying single-step `Engine` solve; `current/legacy checkpoint` is deliberately excluded (`N/A`) unless search settings are persisted in `.cffgz`.

## Future work
This extends cff-y7bc. No further work identified.

## Definitions
A contingent policy chooses later actions using earlier observations. A reachable history is a sequence of actions and observations with positive probability.
