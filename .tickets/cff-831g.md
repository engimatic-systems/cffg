---
id: cff-831g
status: closed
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

**2026-12-30T16:29:26Z**

`gaussian_switched_affine` admits two Gaussian inputs and one categorical selector. It integrates the other parent before projecting each backward likelihood, substitutes applied DATA and restores deterministic coordinates in centered component MNIW updates. Rolling plans score live regimes separately. With gains (+1, −1, 0), exchanging masses changes the bounded command from +0.17090573 to −0.17090573 as predicted by independent integration. The grid mode has magnitude 0.432. BP and interval EP retain no general evidence bound.

Core and compiler extend the existing mixed group with explicit DATA-role addressing. Kernels reuse D3 messages and signed energy. One weighted regression conversion now serves both input layouts. VM reuses the existing rank diagnostics and separator forest, the rolling filter calls the canonical staged learner fold in place of its private parameter-validation sequence. No parallel graph runtime, alternative learner or new checkpoint schema.

Against `wave2/12-cwp-b6s3`, `src/cffg/` has +392 / −112 lines (net +280). No file moves. Core totals 60278 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

New factor or rule family and Learnable or checkpoint feature. Checked host/JIT, automatic mixed and flood updates, vmap, exact separator versus projected BP, padded state, DATA on all three coordinates, structural edits, current planning and feedback bundles, pending and post-learning restore. Existing legacy archive handling stays in force. The switched rolling plan uses a shared boundary selector. The filter uses the transition destination. The matrix remains frozen until `cwp-f4cu`.

Validation — `uv run pytest -q tests/test_switched_affine.py tests/test_switched_control.py -m 'slow or not slow'` and two subsequent layout/eligibility checks (16 passed across selections). Both precisions, missing versus fixed inputs, 10D, common gain parity, rank loss, signed energy, intervention, rollback and learned cold restart. `uv run pytest -q tests/test_mixg.py tests/test_hybrid_learnables.py tests/test_regime_control.py tests/test_controlled_affine.py` (43 passed). `uv run python tools/dashboard.py --run-suite` (4,351 passed, 3 skipped, 479 s). `uv run python tools/check_docs.py`, `uv run pytest -q tests/test_hygiene.py tests/test_readme.py`, `git diff --check`, `tk dep cycle`.

Continue from this branch with `cwp-f4cu`. Preserve pairwise source/destination credit and atomic folding.
