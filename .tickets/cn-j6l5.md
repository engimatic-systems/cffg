---
id: cn-j6l5
status: open
deps: [cn-8msd]
links: []
created: 2026-12-23T06:24:05Z
type: task
priority: 2
assignee: coopwilliams
parent: cn-9y6j
tags: [noumenal]
---
# Publish integrated mission replay and downstream decisions

Explain observations, hidden states, controls, uncertainty and recommendations using inspectable mission replays.

## Design

Reference tooling and studio. No engine changes. Standalone local report.
No runtime changes. Architecture index consulted. Engine, Colony, learning, host/JIT, ledger, checkpoint and Studio implementation changes N/A. Use existing public surfaces.

## Acceptance Criteria

Pair held-out episodes, preserve controls and inspect trajectories. Check HTML, JSON, downloads and mobile layout. Report boundaries and submit chain for zipper review.
