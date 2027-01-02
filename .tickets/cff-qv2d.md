---
id: cff-qv2d
status: open
deps: []
links: []
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, switching, hybrid, compile-gate]
---
# Gate Engine-native recurrent switching compile time with batched lax.scan hybrid separators

## Why / Capability

- **User story:** On the solar rover, traction regime switches depend on continuous wheel position and slip (`x_t → z_{t+1}`), so planning over a 10–20 step horizon requires recurrent switching inside `Engine`; similarly, a biomechanical prosthetic controller switches gait modes based on continuous knee angle and load and must compile once in seconds rather than stalling for minutes per horizon length.
- **Approach & North Star:** Implement the Phase 0 core hybrid `(z, x)` separator kernel using homogeneous `jax.lax.scan` over batched $2d$ pair-Gaussian transitions plus the `D12 §3` signed full-tilt ordinary adapter—gating compile time at `<10s/shape` before building Phase A/B learning and planning, advancing North Star fast, honest compiled inference.
- **Before vs. after:** Today `Engine` has no scan-batched recurrent `(z, x)` separator; naive Python unrolling over switching horizons explodes XLA compile time (`O(H)` unrolled graphs) and `RollingAgent` cannot run recurrent switching at all (`L8`). Afterward, we have a verified, scan-compiled hybrid `(z, x)` separator kernel (or a crisp, early hard stop if XLA compile exceeds `10s/shape` before investing in Phase A/B).
- **Not included yet:** Online causal PG/MNIW learning & `RegimeFilter` filtering retirement (`cff-zqn3`), shared-$u_0$ preventive planning & `_GaussianWindows` retirement (`cff-fqqd`), and epistemic recurrent probing (needs MI enclosure + P-substitution, unscheduled).

## Acceptance Criteria

- Implement homogeneous `jax.lax.scan` / batched $2d$ pair-Gaussian `(z, x)` hybrid separator updates and the `D12 §3` signed full-tilt ordinary adapter inside existing `kernels/` / `vm/` separator primitives (zero Python loop unrolling across horizon steps).
- **Hard compile-time gate (`<10s/shape`):** Measure cold XLA compile time (`--no-jax-cache` / fresh compile) and inspect **lowered scan graph size** at two distinct horizons (e.g. `H = 8` and `H = 32`) proving constant-graph `lax.scan` compilation (no horizon unrolling) and `<10s/shape` cold compile. **Hard stop:** if `<10s/shape` cannot be met cleanly, stop and report diagnostics rather than proceeding to `cff-zqn3`/`cff-fqqd`.
- **Honest approximation & `D12` adapter contract:** Explicitly disclose both the Polya-Gamma/Jaakkola-Jordan logistic gate bound (`D8`/`D9`) and the `D12 §4` temporal history-collapse approximation (`approximate=True`, no false exact-evidence claim) separately in run metadata/ledgers. Exercise the `-1/3` adapter precision case, EC residuals, and globalized inner solves.
- Numerical robustness: exercise zero-weight regimes (sparse support), **signed/vacuous cavities when active tilts and separators remain proper** (`D12`, `tests/test_hybrid_separator_derivation.py`), truly improper combined/active states (loud `DIVERGED`, never silent clamping), `float32` and `float64` agreement (dtype-scaled guards from `jnp.finfo`), `10×` horizon/state dimension (`H = 80`, `d = 8`), falsifiable inner convergence (`CONVERGED` / `BUDGET_EXHAUSTED` / `DIVERGED`), and active-dimension invariance under padded buffers.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` the exact scan-batched $2d$ pair-Gaussian state layout inside existing `vm/` / `kernels/` modules and confirm zero new parallel runtime is introduced.
- **Architecture change-path row:** `Derived component coordinate` and `Runtime numerical or status invariant` (`docs/architecture/README.md`). Check host vs. JIT parity, flooding vs. scheduled (`lax.scan` chain), single `Engine` vs. `Colony` `vmap`, and checkpoints (`N/A` kernel gate).
- Keep all benchmark/toy dynamics strictly in `tests/`; record measured compile timings in the `tk` handoff.
