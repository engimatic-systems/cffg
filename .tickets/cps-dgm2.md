---
id: cps-dgm2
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
# Carry up to three previous actions in hybrid goal planning

## Background in Plain English — WHY

Adjacent action pairs can miss the benefit of choosing coordinated actions three steps apart. The swap example has uniform adjacent pairs even though its endpoints are correlated.

## Outcomes / Acceptance Criteria — WHAT

1. Meet cff-y7bc §§2.1, 3.4 and 4.1 for hybrid plans. Preserve width two as the default and expose widths three and four.
2. Bound work per sweep by the horizon times action cardinality to the chosen width. Recover the swap endpoint probability within 0.01 and run width three at horizon 30.
3. Test hard-zero action support, neutral costs, float32 and float64 input and preserve the existing monotone free-energy and convergence checks.

## Methodological Suggestions — HOW

Architecture row “Runtime numerical or status invariant.” Index forward and backward moments by the last w−1 active labels and visit each single-label extension. The paired planner runs on the host, independently of engine flooding, batch, or checkpoint paths. Compare active kernel rows and clique marginals with exact enumeration. Document the D3.6 equations.

## Future work

The sibling discrete search ticket covers contingent execution after observations. Wider cliques and beam search are outside the current width contract.

## Definitions

An action clique stores the joint law of consecutive actions. The separator is the overlapping sequence shared by neighboring cliques. Horizon means the number of planned actions.


## Notes

**2026-12-09T16:16:58Z**

Which representation meets D3.6 time bounds? Each separator has up to w−1 labels. Enumerate only its K single-label extensions and project each extension to its suffix. A dense matrix over separator pairs would exceed O(T K^w). Test the endpoint joint on the swap because both adjacent pairs are uniform. Sources: DERIVATIONS D3.6, hybrid_goal_paired.py; confidence high.

**2026-12-09T16:20:21Z**

Focused validation passed 46 tests covering both hybrid planners and causal search. Width 3 recovered endpoint opposition 0.8370395293, versus 0.5 at width 2. At horizon 30, widths 3 and 4 converged in five and seven sweeps with consistent overlap marginals. Final dashboard gate is pending.

**2026-12-09T16:32:53Z**

Both sparse clique widths and the compatible width-two default passed the final dashboard run (3,598 passed, 2 skipped). PR #287 includes the width-three exact probability and the T=30 convergence counts.
