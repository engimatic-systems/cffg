---
id: cff-zwmp
status: open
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
- **Before vs. after:** Today `gaussian_switched_affine` hardcodes `("out", "x0", "x1")` across `src/cffg/core/ir.py`, `src/cffg/vm/separator.py:102`, compiler lowering, readouts, and hybrid learning, refusing 1-parent or 3+-parent switched dynamics. Afterward, callers wire any positive number of unequal-width continuous parents (with any subset carrying `DATA`) cleanly through one unified factor rule, `Learnables`, and separator lowering.
- **Not included yet:** Factored cross-component `condition_discrete` calibration (`cff-el72`) and recurrent `x → z` gating (`cff-qv2d`, `cff-zqn3`).

## Acceptance Criteria

- Support arbitrary ordered parent roles `x0..x_{m-1}` ($m \ge 1$) of unequal vector widths on `gaussian_switched_affine` across IR validation, `FactorAxisMap` permutation/edits, compiler lowering, `Engine` BP/GFE/readouts, `separator.py` lowering to `gaussian_affine`, `Learnables` (full joint cross-parent MNIW `[A_0, ..., A_{m-1}, b, Q]` per mode), `.cffgz` bundles, and `Colony`.
- Verify exact numerical parity against independent dense-Gaussian elimination on `m = 1`, legacy `m = 2` (exact backwards parity with existing tests), and `m = 3` unequal-width parents (including mixed `DATA` ports and free Gaussian parents) for both forward/backward messages and exact `D03.8` log normalizers.
- Verify joint cross-parent MNIW sufficient statistics and credit assignment match direct conjugate regression algebra when parent dimensions differ and some parents are observed `DATA` vs. uncertain latent Gaussians.
- Numerical robustness: check zero-weight selector modes (sparse support), singular/improper incoming parent precision (proper combined precision vs. truly improper loud `DIVERGED`), vacuous messages, `float32` and `float64` (dtype-scaled guards, no literal floors), `10×` parent count/width (`m = 12` parents) without shape explosion, and active-dimension invariance under padded plates.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` how `gaussian_switched_affine` reuses `D20` multi-parent `gaussian_affine` role resolution (`FactorType.resolved_roles`) and what hardcoded `("x0", "x1")` branches get deleted across `core/`, `compiler/`, `kernels/`, and `vm/`.
- **Architecture change-path row:** `New factor or rule family` and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check all four duplicated surfaces: host vs. JIT, flooding vs. scheduled, `Engine` vs. `Colony`, and current vs. legacy checkpoints/bundles.
- Keep orthogonal to `cff-qv2d` (Phase 0 compile gate); zero domain-specific code in `src/cffg/`.
