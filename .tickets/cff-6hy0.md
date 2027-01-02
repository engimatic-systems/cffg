---
id: cff-6hy0
status: closed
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

## Notes

**2026-12-31T01:08:10Z**

Pre-code design check — Runtime numerical or status invariant / typed readouts. Extend Engine.eig at the existing sensing owner with dimension dispatch, shared tagged-tree traversal and ordered port validation. Use a host square-root elimination over the active Gaussian component, from packed parameter rows and live observation masks. Cholesky-whiten each structural prior or affine residual, QR-eliminate free children locally, keep conditional gains and innovation roots and pass one compressed root toward the query. Propagate the query signal and conditional noise outward. Evaluate the log determinant ratio with log1p of squared whitened singular values. Fixed tap classes separate branches. No global precision, fresh engine run, fictitious sample, ridge, new IR, state or execution path. Keep discrete results intact. Host/JIT execution, flood/auto, active/packed parameters, off-path observations, multi-parent colliders, weak and near-deterministic sensors, f32/f64 at 1000× and a 100-slice 16D chain get independent controls. Reject singular and invalid inputs, unavailable candidates, cycles and unsupported factors throughout the query component. Exact finite elimination has no iterative convergence, inner solves, categorical support or damping changes. Vmap and current/legacy persisted state N/A.

**2026-12-31T01:08:10Z**

Side research — How do we keep screening exact before replay or after a rebind? Rebuild square roots from state.params, active DATA masks and equality tap rows. Integrate siblings before reading a local gain, allow zero incoming likelihood rows, and require resolved free directions. A remote parent can gain information from observing a shared child. Factor-local C = chol(W).T [I, -A], QR on nonparent columns, and log1p of singular values avoid normal-equation cancellation. Sources: D20 §§1–2, Gaussian packing and taps, compiler/resolution/gaussian_taps.py, vm/lifecycle.py, vm/reserved_parameters.py, core/numeric.py. High confidence. Independent oracles are a two-parent collider with MI ½ log(10/9) after conditioning, gain 1e-9 and variance 1e-18.

**2026-12-31T01:32:18Z**

Engine.eig now ranks missing Gaussian DATA ports in nats conditional on live bindings. Dense reference conditioning covers forward and reverse paths, rank-deficient observation matrices, and jointly eliminated affine siblings. Observing a common effect changes information about an independent cause from zero to ½ log(10/9). Clamping an interior tap screens distant sensors. No rollout objective or parameter novelty is added.

One traversal and port validator now serve both domains. Extracted resolved_cholesky from the hybrid likelihood owner to share precision-aware admission. All new Gaussian algebra lives in one typed readout using local QR and SVD. No graph-wide precision, compilation change, binding API, or persisted state. Scenarios stay in tests.

Against `wave2/23-cwp-0t4k`, `src/cffg/` has +220 / −22 lines (net +198). No file moves. Core totals 62055 nonblank, non-comment Python lines excluding Studio, within the 75,000-line limit through 2C.

Runtime numerical or status invariant / typed readouts. Host readout on current parameters and observations before or after host/JIT execution and on scheduled or flooding solves. Active and reserved storage agree. Vmap, current/legacy state and iterative solver changes are N/A. Only proper sum-product linear Gaussian trees qualify. Unsupported side factors, cycles, singularities and noiseless candidates fail explicitly. Guide 03 and D20 §4 record the scope and derivation.

Validation — 104 focused tests passed across sensing, likelihood, readout owners, rolling, hygiene and README. Guide 03 executed in f32 and f64. Checks include 1000× scaling, a 100-slice 16D chain with bounded local QR width, weak correlation and near-deterministic noise, and a ranking reversal after a live precision edit. `uv run python tools/dashboard.py --run-suite` passed twice with 4,534 passed and 3 skipped each time, 505.3 s then 495.052 s warm. Documentation, dependency and diff checks passed.

Final Wave 2C entry. Review stacked above #411. No benchmark or deployment claim.
