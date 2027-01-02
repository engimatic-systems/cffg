---
id: cff-zwmp
status: closed
deps: []
links: []
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, hybrid, kernels, mniw]
---
# Generalize gaussian_switched_affine to arbitrary ordered parent roles

## Why / Capability

- **User story:** On the solar rover, wheel velocity depends on previous velocity, motor command, and terrain slope all switching together under traction regime; similarly, an industrial furnace controller needs outlet temperature to depend on previous temperature, fuel flow, and ambient intake under discrete burner modes without concatenating vectors manually in host code.
- **Approach & North Star:** Generalize `gaussian_switched_affine` from hardcoded two-parent `(x0, x1)` slots to arbitrary ordered unequal-width Gaussian parents `x0, x1, ..., x_{m-1}` with one discrete `selector`, using `D20 §1` per-branch nullspace elimination, `D03.8` log normalizers, and full cross-parent MNIW learning—advancing North Star factor generality and eliminating artificial arity ceilings.
- **Before vs. after:** Today `gaussian_switched_affine` hardcodes `("out", "x0", "x1")` across `src/cffg/core/ir.py`, `src/cffg/vm/separator.py`, compiler lowering, readouts, and hybrid learning, refusing 1-parent, 3+-parent, or >1 simultaneous `DATA` parent inputs (`compiler/specialized/mixed.py`). Afterward, callers wire any positive number of unequal-width continuous parents (with any subset carrying `DATA`) cleanly through one unified factor rule, `Learnables`, and separator lowering.
- **Not included yet:** Factored cross-component `condition_discrete` calibration (`cff-el72`), direct `P_SUBSTITUTION` GFE on `gaussian_switched_affine` (`L10`, preserved as loud compile refusal), and recurrent `x → z` gating (`cff-qv2d`, `cff-zqn3`).

## Acceptance Criteria

- Support arbitrary ordered parent roles `x0..x_{m-1}` ($m \ge 1$) of unequal vector widths on `gaussian_switched_affine` across IR validation, `FactorAxisMap` permutation/edits, compiler lowering (including two or more simultaneous `DATA` parent inputs), `Engine` BP/readouts, `separator.py` lowering to `gaussian_affine`, `Learnables` (full joint cross-parent MNIW `[A_0, ..., A_{m-1}, b, Q]` per mode), `.cffgz` bundles, and `Colony`. Preserve loud refusal on direct switched `P_SUBSTITUTION`.
- Verify exact per-mode elimination then projected BP (matching `tests/test_switched_affine.py`), `D03.8` log normalizers, `D20 §1` parent-order permutation invariance, and loud incompatible-subspace refusal on `m = 1`, legacy `m = 2` (backwards parity), and `m = 3` unequal-width parents with 0, 1, and 2 simultaneous `DATA` parent ports.
- Verify joint cross-parent MNIW sufficient statistics and credit assignment match direct conjugate regression algebra when parent dimensions differ and some parents are observed `DATA` vs. uncertain latent Gaussians.
- Numerical robustness: check zero-weight selector modes (sparse support), singular/improper incoming parent precision (proper combined precision vs. truly improper loud `DIVERGED`), vacuous messages, `float32` and `float64` (dtype-scaled guards, no literal floors), `10×` parent count/width (`m = 12` parents) without shape explosion, and active-dimension invariance under padded plates.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` how `gaussian_switched_affine` reuses `D20` multi-parent `gaussian_affine` role resolution (`FactorType.resolved_roles`) and what hardcoded `("x0", "x1")` / single-`DATA` branches get deleted across `core/`, `compiler/`, `kernels/`, and `vm/`.
- **Architecture change-path row:** `New factor or rule family` and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check all four duplicated surfaces: host vs. JIT, flooding vs. scheduled, `Engine` vs. `Colony`, and current vs. legacy checkpoints/bundles.
- Keep orthogonal to `cff-qv2d` (Phase 0 compile gate); zero domain-specific code in `src/cffg/`.

## Notes

**2027-01-02T08:03:26Z**

Pre-code design check on #419. North Star reusable factor algebra. New factor or rule family and Learnable or checkpoint feature. Extend FactorType.resolved_roles and FactorAxisMap in the D20 order, reuse the existing exclusive QR elimination per mode, D03.8 projection and centered joint regression. Replace two-parent kernels and one-observation metadata in core/compiler/kernels/vm with ordered active blocks. Keep direct switched P-substitution refused. No second inference route.
Research — how can singular cavities be eliminated without losing relative mode volume? D20 §1, D03.8, kernels/{multiparent_gaussian,mixture_subspace,gaussian_projection} and compiler/{specialized/mixed,registered/lowering} point to unsquared whitened quotient rows, per-mode log constants and common-image checks per target. High confidence. Test a flat nuisance integrated at scales 1 and 2 for relative volume 1/s, plus incompatible subspaces. Pin live precision failure, vacuous messages, exact unsupported modes, unequal widths, data subsets including multiple pins, 1/2/3/12 parent cases, f32/f64, padded copies, BP vs exact conditional and cross-parent MNIW. Compare host/JIT, flooding/scheduled, single/Colony and current/legacy bundles.

**2027-01-02T08:55:08Z**

Implemented ordered multi-parent switched affine regression, multiple DATA taps, full conditional sufficient statistics, per-mode D20 elimination and centered D03.8 volumes. Direct switched P-substitution stays refused. A partial-child f32 plan exposed nonfinite derivatives of a singular basis. Differentiate the Schur marginal and stationary conditional residual on fixed support instead. Forward/reverse probes matched finite differences on seven layouts. At readings up to 1e6 both mean/reading and slope stay 5/6.
Subtraction and modularity — the existing compiler bindings, kernels, VM and learnable blocks replace two-parent reduction and single-clamp addressing. Core +429/−211 net +218, no moves, 82,041 tracked lines (76,554 Python) below 100k–120k. Checked host/JIT, scheduled/flooded, Engine/Colony and legacy/current bundles, no wire change.
Validation — 37 focused passes (test_switched_parents, test_shared_context and test_switched_affine), 2 slow shared-context and 2 slow high-dimensional passes. uv run python tools/dashboard.py --run-suite 4,593 passed, 3 skipped, 691.08s. Above 600s target, cff-26gs. New file 71.28 worker seconds, largest existing three 113.7/71.3/62.2s. Kept all coverage. check_docs, hygiene/readme, tk dep cycle, git diff --check passed. Next cff-el72 generalizes exact conditioning.
