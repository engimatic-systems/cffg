---
id: cn-j6l5
status: closed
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

## Notes

**2026-12-23T06:40:32Z**

2,000 joint trials and 2,000 new follow-up trials complete. Four vs two histories saved 12 cm on average. Catch-rate difference inconclusive. Draft 40-line promotion spec includes equal-budget gate. One focused rescue check passed. Other focused sets passed separately. Next run zipper and final dashboard.

**2026-12-23T06:50:26Z**

Dashboard uv run python tools/dashboard.py --run-suite at 73c7901b passed 3935 cases with 3 skipped, no failures, wall 474.203 seconds (below 600). Report validated at four widths including 320 and 390, downloaded artifact checks and byte-identical HTML rebuild. Saved ~/agent-share/noumenal-trials/index.html.

**2026-12-23T07:03:05Z**

Reviewer gave LGTM on #355. Addressed report-only follow-ups by pinning reviewed source links, aligning the true tide stripes with the outgoing moves and including near-symmetry checks in the 40-line proposal. Report HTML/JS and draft text only. No numerical, test-selection or runtime changes after the dashboard gate. node --check, Playwright on four widths, git cat-file for four source links and byte-identical HTML/JSON rebuild from the hosted archive passed.
