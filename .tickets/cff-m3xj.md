---
id: cff-m3xj
status: open
deps: [cff-czln, cff-zndo, cff-mlah]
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
   from a shared cutoff, score each held-out reading once via its
   pre-observation **normalized one-step predictive log-likelihood**
   $-\log q_t(y_t \mid y_{<t})$ (closed-form `logsumexp` predictive mixture
   $\sum_s w_{t,s}\mathcal{N}(y_t; \bar{y}_{t,s}, S_{t,s})$ for
   `gaussian_mixture*`; never summing raw inconsistent-marginal `Engine.bfe`)
   before committing boundary/adapting updates, keeping frozen and adapting
   modes separate without double-charging parameter KL. Allow a compiled
   exact-tree batch `two_pass` fast path when frozen exact $-\log p(y_{1:T})$
   equals $-\sum_t \log p(y_t \mid y_{<t})$ identically. Require a common
   scoring question with zero solver whitelist so exact tree,
   `gaussian_mixture*`, loopy Bethe and EP compete directly. Verify exact
   HMM/Kalman $-\log p(y_{1:T})$, future-reading invariance, reset/shuffling,
   and an add-and-prune gate where 1-regime `gaussian_linear` beats a spurious
   2-regime mixture while true switching data selects the mixture.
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
