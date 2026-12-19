---
id: cff-3fjn
status: open
deps: [cff-wgf9]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ons0
tags: [gamer-roadmap, yomi-hustle, game-theory, qre, tom]
---
# Solve belief-weighted Quantal Response and minimax mixed equilibria over joint action cavities

## Why / Capability

Targets FGBench `fgb-za4q` (BOSS 3: YOMI Hustle) and `fgb-nmln`
(simultaneous/imperfect-info PvP). Even with `cff-wgf9` inverse ToM,
single-agent GFE best-response (`H5`) commits deterministically or oscillates on
Rock-Paper-Scissors clashes (`H1`), allowing adaptive opponents to parry/punish
predictable counter-moves.

## Acceptance Criteria

1. Derive (in `docs/derivations/`) and implement a simultaneous-move
   **Belief-Weighted Quantal Response Equilibrium (QRE) / Saddle-Point Readout**
   over joint `(u_ego, u_opp)` payoff potentials combined with `Colony`'s
   posterior weights `w_m` and predictive opponent priors `q_m(u_opp)` from
   `cff-wgf9`.
2. Support tunable strategic rationality `(beta_ego, lambda_prior)`: smoothly
   interpolating from Bayesian exploitation of `Colony`-inferred opponent habits
   (`lambda_prior = 1`) to unexploitable entropy-regularized minimax / Nash
   equilibrium (`lambda_prior -> 0`, solved via damped primal-dual / mirror-prox
   globalization with a falsifiable dual-gap certificate).
3. Verify exact 1/3-1/3-1/3 equilibrium on symmetric RPS (where naive loopy
   BP/GFE oscillates), asymmetric biased-RPS Nash odds, and calibrated
   exploitation shift when `Colony` observes 5 consecutive opponent 'Rock'
   plays.
4. Hostile inputs: handle dominated exact-zero (`NEG`) forbidden actions (e.g.
   out-of-meter burst/super moves excluded with exact 0.0 probability), tied
   saddle points, float32/float64 dual-gap tolerances, and `64 x 64` joint
   action grids in <10 ms.

## Design & Guardrails

- Target FGBench tickets: `fgb-za4q`, `fgb-nmln`.
- Change-path row: **Runtime numerical or status invariant** (new
  `src/cffg/game_equilibria.py` readout/solver module, `colony.py`,
  `docs/derivations/`).
- Duplicated execution surfaces: verify `host/JIT` and `single-instance/vmap`
  (batched state/matchup solves); `flooding/scheduled` and `current/legacy
  checkpoint` are `N/A` for the equilibrium solver over converged cavity
  beliefs.
