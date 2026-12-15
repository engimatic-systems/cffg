---
id: cff-ons0
status: open
deps: [cff-y8xx, cff-3fjn, cff-uerz, cff-831g]
links: []
created: 2026-12-15T06:04:11Z
type: epic
priority: 2
assignee: coopwilliams
tags: [gamer-roadmap, yomi-hustle, tom, game-theory, hybrid]
---
# Qualify simultaneous-turn opponent ToM, sandbox payoff binding and mixed equilibria for YOMI Hustle

## Why / Capability

Gamer-roadmap frontier epic targeting FGBench `fgb-nmln` (YOMI-Lite micro-duel)
and `fgb-za4q` (BOSS 3: simultaneous-turn Godot YOMI Hustle arena). Bridges
`cff-wgf9` passive inverse Theory of Mind with game-theoretic Quantal Response /
minimax mixed strategies, zero-recompilation Ghost-Sandbox payoff binding
(`H8`), and bilinear regime-switched control.

## Acceptance Criteria

1. Close `cff-y8xx`, `cff-3fjn` (belief-weighted QRE / minimax readout),
   `cff-uerz` (dynamic sandbox payoff tensor binding), and `cff-831g` (bilinear
   `A_s x + B_s u` + interval hitbox switches).
2. Qualify a simultaneous-turn continuous-DI + discrete-move duel fixture: prove
   <5% Nash exploitability against an adaptive best-response oracle in mirror
   play while achieving statistically positive exploitation gain against a
   biased-DI / predictable free-cancel opponent tracked by `Colony`
   (`cff-wgf9`), with zero XLA recompilation across turns.
3. Update `README.md`, `docs/ARCHITECTURE.md`, `docs/DERIVATIONS.md` and
   `docs/LIMITATIONS.md` (`H5`, `H8`, `S1`).

## Design & Guardrails

- Target FGBench benchmarks: `fgb-nmln`, `fgb-za4q` (`fgb-iz3i`).
- Architecture change-path rows & duplicated execution surfaces are verified in
  each child ticket; `N/A` at the epic level.
