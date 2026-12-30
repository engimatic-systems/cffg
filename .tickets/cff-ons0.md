---
id: cff-ons0
status: open
deps: [cff-y8xx, cff-uerz, cff-831g, cwp-0t4k, cff-7i74, cwp-cplw]
links: []
created: 2026-12-15T06:04:11Z
type: epic
priority: 2
assignee: coopwilliams
tags: [gamer-roadmap, yomi-hustle, tom, game-theory, hybrid]
---
# Wave 4 · Qualify simultaneous-control beliefs and opponent adaptation on a hybrid model

## Why / Capability

A simultaneous decision can require discontinuous hybrid predictions and
online opponent-policy inference under masked outcomes and lockouts. Prove
the factor-graph belief and adaptation primitives cleanly while keeping
game-theoretic minimax/security-loss evaluators downstream in Aelfrice (`aw-78wq`).

## Acceptance Criteria

- Combine discrete moves, continuous control bins, a threshold event
  (`cwp-0t4k`), switching authority (`cff-831g`), masked outcomes (`cff-uerz`),
  observed stops (`cff-7i74`), branch forking (`cff-y8xx`), and online opponent
  inference (`cwp-cplw`). Demonstrate a one-bin reversal and zero post-warmup
  retracing at fixed shape.
- Check calibrated opponent-policy posteriors and predictive action outcomes
  against exact enumeration under a known biased opponent law. Keep minimax
  saddle-gap and security-loss evaluation downstream (`aw-78wq`) and duel
  tournaments external.
- Test asymmetric lockouts and simultaneous release with public state between
  turns, keeping current choices secret. Verify multi-turn continuation
  predictions and bin-refinement error near a discontinuity; match a fair
  committed bit with probability `1/2` given no signal and `1` after a public
  reveal (see `cwp-ysay` for full sequential information sets).
- Test ties, empty/single legal masks, `f32`/`f64`, 100× turns, and checkpoint
  reload.

## Design & Guardrails

- Runtime numerical or status invariant (`AGENTS.md` standing surfaces).
- Non-FE minimax/QRE and security-loss evaluators live in Aelfrice (`aw-78wq`);
  simulator duels belong in FGBench.
