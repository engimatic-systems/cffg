---
id: cmw34-mxyy
status: open
deps: []
links: [cmw34-tpsa]
created: 2026-11-29T05:18:56Z
type: feature
priority: 3
assignee: coopwilliams
tags: [studio, interval]
---
# Support interval observations and resource profiling in Studio


## Background in Plain English — WHY

An interval forest describes a distribution with a finite set of cells per coordinate. The native engine can bind these cells and report interval marginals and signed energy terms. Studio’s run worker and resource inspector were written for the ordinary engine state. In the wave integration, a one-dimensional native model ran successfully while Studio treated its tuple of messages like a single array.

## Outcomes / Acceptance Criteria — WHAT

1. Document the interval observation format accepted by Studio, including an explicitly missing observation and an empty supported region.
2. Use a real saved interval forest to verify that public run and trace results match native interval beliefs, free energy and statuses. Preserve the selected numeric precision.
3. Report persistent state and executable costs with their actual scope. Identify unavailable backend fields explicitly.
4. Verify that unsupported inputs return an actionable error and preserve the last saved revision.

## Methodological Suggestions — HOW

Use the Studio model editing and experiments change path alongside the Runtime numerical or status invariant path. The one-dimensional fixture from tests/test_interval_forest.py supplies a native reference. Exercise the HTTP boundary and isolated worker. Include float32 inputs, bounded capacity and empty support.

## Future work

This ticket owns the remaining interactive worker and profiling support for interval forests. The interval solver and its native bundle behavior are qualified separately.

## Definitions

A cell is one interval of a coordinate with a declared local potential. A forest consists of acyclic connected components. Persistent storage counts the arrays belonging to the state between solver steps.

## Notes

**2026-11-29T05:21:55Z**

The merge integration now qualifies import, preview, edit, native export and interval state byte counts. Studio worker requests return HTTP 422 with a native Engine alternative. This ticket tracks the outstanding interactive execution, interval observation and executable profiling features.
