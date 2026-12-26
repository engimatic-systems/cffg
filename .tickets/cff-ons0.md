---
id: cff-ons0
status: open
deps: [cff-y8xx, cff-uerz, cff-831g, cwp-xhnu, cwp-0t4k, cff-7i74]
links: []
created: 2026-12-15T06:04:11Z
type: epic
priority: 2
assignee: coopwilliams
tags: [gamer-roadmap, yomi-hustle, tom, game-theory, hybrid]
---
# Wave 4 · Separate security and adaptation in a simultaneous control problem

## Why / Capability

A simultaneous decision can require accurate discontinuous predictions and a
trade between security and exploiting a learned bias. Demonstrate these
separately on a reproducible bounded model.

## Acceptance Criteria

- Combine discrete moves and continuous control bins, a threshold event,
  switching authority and per-turn measured outcomes. Compare projected
  physics with the supplied outcome table. Demonstrate a one-bin reversal and
  no post-warmup retracing at fixed shape.
- On a zero-sum bounded duel evaluate the raw saddle gap divided by the
  nonzero payoff range. Target below 5% against exhaustive legal responses,
  including candidates omitted by pruning. Handle constant payoffs separately.
  A sampled opponent only lower-bounds exploitability.
- Check the expected gain and security lost against a known biased law by
  enumeration. Positive held-out gain with paired uncertainty belongs
  to the separate four-tool duel (Aelfrice aw-vska). Keep inputs private and
  match latency, legal masks and access to outcomes. Include ties, no choice,
  f32/f64, 100× turns and restored model weights.
- Distinguish stage-game guarantees from full contingent strategy guarantees.
  Trace a changed action to the updated model and a declared objective.
- Test asymmetric lockouts and simultaneous release with public state
  between turns. Keep current choices secret. Compare continuation values
  over at least two turns to full enumeration. Check bin refinement error
  near a discontinuity. A hidden commitment needs information sets for any
  multi-turn guarantee (cwp-ysay). Match a fair committed bit with
  probability 1/2 given no signal and 1 after a public reveal.

## Design & Guardrails

- Runtime numerical or status invariant. Verify host/JIT, flooding/scheduled
  predictors, single/vmap and current/legacy reload in the composed proof.
- YOMI Hustle integration and actual simulator use remain external (fgb-nmln,
  fgb-za4q).
