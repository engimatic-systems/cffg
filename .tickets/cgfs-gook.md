---
id: cgfs-gook
status: closed
deps: []
links: [cgfs-qdj0]
created: 2026-12-02T23:42:07Z
type: task
priority: 2
assignee: coopwilliams
---
# Distinguish preference weights, action beliefs and outcome forecasts in the user guide


## Background in Plain English — WHY

A normalized outcome preference of 0.99 can be read as a prediction of success. The graph uses the number to score outcomes. A forecast also needs the action that will run and the dynamics of the world.

## Outcomes / Acceptance Criteria — WHAT

1. Label the probabilities emitted by a categorical goal as normalized preference weights.
2. Give an executable penalty example and explain how to obtain a success forecast from the execution policy.

## Methodological Suggestions — HOW

Use the README authoring section and the qualified binary action example. This documentation edit changes no runtime, schema or inference surface.

## Future work

Numeric and rolling goals use the same terminology in cgfs-ot9h and cgfs-oqid.

## Definitions

The execution policy is the rule used to pick the applied action from the result of planning.

## Notes

**2026-12-02T23:42:19Z**

README penalty example returned the specified [0.01, 0.99] preference vector; five README checks passed. The guide distinguishes a variational action belief, deterministic or randomized execution, and a forecast from the world model.
