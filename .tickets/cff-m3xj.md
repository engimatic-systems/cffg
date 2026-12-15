---
id: cff-m3xj
status: open
deps: [cff-czln, cff-zndo]
links: []
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, structure-learning, learnables, scoring]
---
# Generalize incident-star structure operators, natural-coordinate migration and causal prequential scoring

## Why / Capability

Audit 0.1, 0.2, 0.4 and 0.6 reveal domain shrinkage across shipped structure
learning: built-in operators stop at one-prior, one-emission stumps (`0.1`),
reject or discard active `Learnables` counts (`0.2`), cannot promote online
`ComponentBank` discoveries into graph learners (`0.4`), and reset
`init_state()` on every held-out tick during sequence evaluation (`0.6`).

## Acceptance Criteria

1. `0.1`: Refactor `SplitState`, `MergeStates`, `AddRegime` and
   `PruneGaussianInput` around `cff-czln`'s `FactorAxisMap` to update every
   incident port across multi-sensor emissions, self-transitions (both row and
   column axes), `noisy_max`/`additive_logit`/`gaussian_affine` nodes and plates
   inside reserved `Arena` capacity (`cff-pjyu`).
2. `0.2 & 0.4`: Transfer `Learnables` experience in each family's additive
   natural coordinates ($\Delta\eta = \eta_{\text{post}} - \eta_{\text{prior}}$,
   never subtracting displayed Gaussian means/covariances or double-counting
   priors on merge), keeping `ComponentBank` donor-prior reset semantics
   distinct from state merges. Label jittered split allocations as approximate
   warm-starts compared against replay (including between-group scatter), and
   evaluate candidates on isolated snapshots so rejection rolls back live graph,
   counts and PRNG keys atomically.
3. `0.6`: Add causal sequential prequential evaluation to `structure_scoring.py`:
   from a shared training cutoff, score each held-out reading once using frozen
   pre-reading priors before committing boundary (and optional adapting-mode
   learner) updates, keeping frozen-parameter and adapting modes separate and
   never double-charging historical parameter KL. Require a common scoring
   question (matching target objective, conditioned `DATA` ports/domains and
   normalization) with zero solver whitelist so exact tree, loopy Bethe and EP
   candidates compete directly. Verify against exact HMM/Kalman sequence
   $-\log p(y_{1:T})$, future-reading invariance, episode reset and shuffling.
4. Exercise sparse support, float32/64 and $10\times$ trace/state scale. Update
   `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path rows: **New IR field** / edits (`structure_operators.py`),
  **Learnable or checkpoint feature** (`learn.py`, `component_bank.py`), and
  **Runtime numerical or status invariant** (`structure_scoring.py`). Analytic
  BMR screening (`0.3`) and automatic proposal invention (`0.5`) remain deferred.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (`Colony` grouped candidate scoring) and `current/legacy
  checkpoint` bundle reload after accepted structural edits.
