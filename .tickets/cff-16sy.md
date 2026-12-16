---
id: cff-16sy
status: open
deps: [cff-1710, cff-m3xj, cff-qmx7]
links: []
created: 2026-12-15T06:04:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-4ya5
tags: [gamer-roadmap, nethack, navigation, sparse, plates]
---
# Execute degree-bounded sparse spatial transitions and masked entity-slot plates without O(K^2) tables

## Why / Capability

Targets FGBench `fgb-siyn`, `fgb-lukq` and >300-room `fgb-nxwa` maps. A single
21x79 NetHack floor has `K = 1,659` cells (`|U| * K^2 ~= 44M` floats per dense
transition factor `H4`/`S7`), even though grid movement reaches at most `deg <=
10` neighbors (8 directions + stay + stairs) and monsters occupy a small active
entity bank.

## Acceptance Criteria

1. Design and register `sparse_transition_cat` parameterized by fixed-shape
   `neighbors[U, K, D_max]` index tables (`-1` padded) and `probs[U, K, D_max]`
   weights (plus conjugate sparse-Dirichlet `Learnables` over valid `(u, src,
   slot)` arcs), computing forward, backward, action-selector, `semiring='max'`
   traceback, and BFE/GFE-novelty terms in `O(|U| K D_max)` time and memory.
2. Pair with active-masked entity-slot plates (`D_entities <= 32`) for wandering
   monsters/items whose visibility mask gates observation and contact factors
   without recompiling when monsters spawn or die.
3. Verify exact marginal, BFE, MAP and Dirichlet-update parity against dense
   `transition_mixture` on a `K=32` graph with blocked walls, duplicate
   self-loop stay arcs (collisions), one-way traps/stairs, and exact-zero
   (`NEG`) impassable edges; then benchmark `K=2,048, U=16, D_max=10` in <5 ms
   per sweep and <5 MiB factor storage.
4. Hostile inputs: reject malformed row sums or out-of-range neighbor indices at
   compile/set_params, test isolated disconnected rooms, float32/float64
   precision, and `.cffgz` persistence.

## Design & Guardrails

- Target FGBench tickets: `fgb-siyn`, `fgb-lukq`, `fgb-nxwa`. Realizes
  `chr-zcfm` Future Work and `docs/todo-notes/engine-refinements.md` item 3
  (delete/update that todo-note bullet when landing).
- Change-path rows: **New factor or rule family** and **Learnable or checkpoint
  feature** (`discrete_kernels.py`, `learn.py`, `ledger.py`, `estimate.py`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` /
  `two_pass`, `single-instance/vmap` (`Colony`), and `current/legacy checkpoint`
  bundles.
