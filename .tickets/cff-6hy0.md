---
id: cff-6hy0
status: open
deps: []
links: []
created: 2026-12-21T22:29:00Z
type: feature
priority: 2
assignee: coopwilliams
tags: [gaussian, sensing, readouts]
---
# Extend Engine.eig to linear-Gaussian trees for missing-sensor mutual information ranking

## Why / Capability

Continuous estimation workflows need to rank unobserved `DATA` sensors by
conditional mutual information $I(X_q; Y_p \mid \mathcal{D}_{\text{obs}}) =
\frac{1}{2}\log\frac{\det\Sigma_{pp}}{\det\Sigma_{p \mid q}}$ in nats.
`Engine.eig` (`src/cffg/vm/readouts/sensing.py`) currently supports categorical
sum-product trees only and rejects all continuous edges.

## Acceptance Criteria

1. Extend `Engine.eig` to accept a Gaussian `query_edge` and unobserved
   Gaussian `PortRole.DATA` candidate `ports` (`not state.g_mask[row]`) on an
   acyclic sum-product linear-Gaussian component (`gaussian`, `gaussian_linear`,
   `gaussian_affine`, `equality`, and already-bound `observe_interior` taps),
   computing exact conditional MI in nats via stable Cholesky / log-det tree
   propagation without materializing a dense whole-graph precision matrix.
2. Match dense linear-Gaussian conditioning across direct/remote sensors,
   multi-parent `gaussian_affine` trees with off-path observations, zero-MI
   separated branches, rank-deficient observation matrices with $R \succ 0$,
   and monotone precision ranking flips.
3. Reject (`KeyError`/`ValueError`): cycles, cross-domain pairs, already-observed
   ports, unobserved noiseless `observe_interior` taps, improper/singular
   covariances (vacuous cavities or infinite MI), and components touching
   nonlinear, interval, mixture, recurrence, or precision-VMP factors.
4. Hostile inputs (`AGENTS.md` contract): `f32`/`f64` parity under $10^3\times$
   scaling and near-zero correlation (`finfo`-scaled guards, zero literal
   ridges), $100$-slice / $d \ge 16$ chains; update `CAPABILITIES.md`,
   `LIMITATIONS.md`, and Guide 03.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Keep missing-sensor MI distinct from `D05` Prop. 5 LGSSM rollout GFE and
  unknown-parameter novelty; never add silent precision floors.
- Change-path row: **Runtime numerical or status invariant** / typed readouts.
  Verify `flooding/scheduled` and `host/JIT`; `vmap` and `current/legacy` N/A.
