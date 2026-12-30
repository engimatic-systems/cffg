---
id: cff-831g
status: in_progress
deps: [cff-ic9i, cgir-a7rb]
links: [cwp-0t4k]
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ons0
tags: [gamer-roadmap, yomi-hustle, hybrid, interval, control]
---
# Learn and plan with regime-dependent control gains

## Why / Capability

Control authority can change with a hidden regime. A single shared input
matrix cannot model two modes that respond differently to the same command.

## Acceptance Criteria

- Derive the regime-specific A_s x + B_s u + b_s model with noise Q_s and
  centered component_mniw learning of [A_s,B_s,b_s,Q_s]. Use input ports for
  applied controls. Keep planned actions, learner observations and prior
  parameters distinct.
- Propagate shared-subspace backward goal messages and interval action bounds.
  Compare a regime reversal of the optimal action to conditional Gaussian
  integration and a small action grid. Include a zero-authority mode and a
  common-gain case matching the current implementation.
- Verify sufficient statistics, support, bound labels, signed ledger,
  override, restart and failure rollback. Test exact-zero regimes, vacuous and
  improper cavities, singular control maps, f32/f64 and 10× dimensions.
  Require truthful solver exits and dtype-scaled guards.
- Exercise the actual `GaussianFilterSpec` control port, unified
  `RollingAgent` constructor (`agents/_rolling.py` / `agents/gaussian_agent.py`),
  `agents/regime_filter.py` learner, and restored plan. A successful offline
  kernel alone cannot establish that the public agent uses the gain.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family and Learnable or checkpoint feature. Cover
  compiler, component_mniw, planning and rolling. Test host/JIT,
  flooding/scheduled, single/vmap on supported buckets and current/legacy
  archives.
- Build on cff-tn98, chgr-g6k8 and cgir-a7rb. cwp-0t4k handles threshold
  events independently.

## Notes

**2026-12-30T16:07:38Z**

Pre-code design check — New factor or rule family and Learnable or checkpoint feature. Add gaussian_switched_affine(out,x0,x1,selector) with one [K,dy,d0+d1] matrix to the existing hybrid group. Select the DATA role explicitly. Join free cavities and reuse D3 for predictive, selector, energy and centered statistics. Integrate the other input before each backward subspace projection. Substitute a measured input exactly and restore its coordinate with zero dispersion. Use component_mniw and the rolling regime boundary for the conditioned reads and one path-weighted update. No new agent, runtime or checkpoint format. Test host/JIT and vmap, flood/scheduled, reserved compact addressing, current and legacy bundles, analytic conditional integration and grid direction, active bounds, zero masses, rank loss, missing/improper inputs, both precisions, 10x coordinates, override and failed retries.

**2026-12-30T16:07:38Z**

Can the additive mixture encode gains? Its shared matrix cannot. In D3 absorb the other proper parent into b_s and Q_s before rank analysis. Different live subspaces (including zero authority) require separate conditionals for honest rolling action readout. Independent quadrature for unit priors, residual variance one, target 1, B=(1,-1,0), bounds ±1 gives mean ±0.17090573085 vs grid mode ±0.432 when swapping masses .8 and .1. High confidence from core/affine_mixtures.py, kernels/mixg.py, vm/mixture_rank.py and a standalone Gaussian integral.

**2026-12-30T16:07:38Z**

Where can applied learning reuse existing state? RegimeFilter already pools path weights once, _GaussianWindows distinguishes actual inputs from measurements, and component_mniw consumes joint centered records. Keep [out,x0,x1] order, with zero x1 dispersion for applied DATA. Validate sharing through equality and check a fresh proposal after observing on a pending restart. High confidence from agents/regime_filter.py, core/gaussian_agent.py, kernels/hybrid_learning.py, tests/test_controlled_affine.py and tests/test_regime_control.py.
