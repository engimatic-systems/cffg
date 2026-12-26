---
id: cff-m3xj
status: open
deps: [cff-czln, cff-zndo, cff-mlah]
links: [cwp-wdcz]
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, structure-learning, learnables, scoring]
---
# Generalize incident-star structure operators and migrate learned statistics in natural coordinates

## Why / Capability

A candidate edit must preserve real learning. Today, built-in operators
stop at one-prior, one-emission stumps (`0.1`),
reject or discard active `Learnables` counts (`0.2`) and cannot promote online
`ComponentBank` discoveries into graph learners (`0.4`).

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
3. Compare migration against replay in the same model on correlated inputs.
   Require mass and owner conservation, support and parameter validity.
   Reject a lossy mapping unless explicitly declared and quantify its error.
   cwp-wdcz scores candidates independently of implementing edits.
4. Exercise sparse support, float32/64 and $10\times$ trace/state scale.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Change-path rows: **New IR field** / edits (`structure_operators.py`),
  **Learnable or checkpoint feature** (`learn.py`, `component_bank.py`), and
  **Runtime numerical or status invariant** (transactional validation). Analytic
  BMR screening (`0.3`) and automatic proposal invention (`0.5`) remain deferred.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (`Colony` grouped candidate scoring) and `current/legacy
  checkpoint` bundle reload after accepted structural edits.
