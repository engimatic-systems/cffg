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

Continuous estimation and control workflows need to rank candidate unobserved
`DATA` sensors by how much uncertainty each reading would remove about a named
latent state edge $X_q$ given evidence already bound. `Engine.eig(state,
query_edge, ports)` (`src/cffg/engine.py:772`, `src/cffg/readouts/sensing.py`)
currently accepts categorical sum-product trees only, rejecting all continuous
edges (`tests/test_sensing_boundaries.py:57-60`). Extending `Engine.eig` to
proper linear-Gaussian trees computes exact conditional mutual information
$I(X_q; Y_p \mid \mathcal{D}_{\text{obs}}) = \frac{1}{2}\log\frac{\det\Sigma_{pp}}{\det\Sigma_{p \mid q}}$
in nats across direct, remote, and off-path conditioned Gaussian sensors.

## Acceptance Criteria

1. Extend `Engine.eig` (`src/cffg/readouts/sensing.py`,
   `src/cffg/readouts/views.py`, `src/cffg/engine.py`) to accept a Gaussian
   `query_edge` and unobserved Gaussian `PortRole.DATA` candidate `ports`
   (`not state.g_mask[row]`) on an acyclic sum-product linear-Gaussian component
   (`gaussian`, `gaussian_linear`, `gaussian_affine`, `equality`, and already-bound
   `observe_interior` taps), computing exact conditional MI in nats via stable
   Cholesky / log-determinant propagation along the tree without materializing a
   dense whole-graph joint precision matrix.
2. Match independent dense linear-Gaussian conditioning across direct and distant
   sensors, multi-parent `gaussian_affine` trees with side observations off the
   query-to-port path, zero-MI conditionally independent branches (including an
   observed `observe_interior` tap separating `query_edge` and `port`),
   rank-deficient observation matrices $C$ with positive-definite sensor noise
   $R \succ 0$, and monotone sensor-precision ranking flips.
3. Reject invalid or non-exact queries clearly (`KeyError` / `ValueError`):
   cyclic components, cross-domain `(categorical, Gaussian)` pairs
   (`tests/test_sensing_boundaries.py:59-60`), already-observed candidate ports,
   unobserved noiseless `observe_interior` candidate taps or improper/singular
   query or conditional covariances (vacuous `init_state()` cavities or infinite
   MI), and components touching `gaussian_nonlinear`, `gaussian_interval` /
   `gaussian_box` / `gaussian_range`, `gaussian_mixture*`, `recurrence_link`, or
   `gaussian_prec`.
4. Hostile inputs & docs: verify `float32` vs. `float64` parity under $10^3\times$
   coordinate scaling and near-zero correlation (using `np.finfo(dtype).eps`-scaled
   roundoff guards, zero literal ridges), scheduled two-pass vs. converged
   flooding parity, and $100$-slice / $d \ge 16$ chains; update
   `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`, and
   `docs/guides/03-continuous-and-hybrid.md`, and pass
   `uv run python tools/check_docs.py` and
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Keep query-specific missing-sensor MI distinct from `D05` Proposition 5's
  policy-independent LGSSM rollout GFE theorem and unknown-parameter novelty;
  never add silent precision floors to rescue improper priors or singular noise.
- Change-path row: **Runtime numerical or status invariant** / typed readouts
  (`docs/architecture/README.md`, `src/cffg/readouts/sensing.py`,
  `src/cffg/readouts/views.py`, `src/cffg/engine.py`,
  `tests/test_sensing_information.py`, `tests/test_sensing_boundaries.py`).
- Duplicated execution surfaces: verify `flooding/scheduled` message parity and
  `host/JIT` state compatibility; `single-instance/vmap` and
  `current/legacy checkpoint` are `N/A`.
