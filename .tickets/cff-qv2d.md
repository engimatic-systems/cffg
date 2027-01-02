---
id: cff-qv2d
status: closed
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

## Notes

**2027-01-02T11:00:14Z**

Pre-code design check on reviewed #423 d540aa2a. North Star compositional inference with explicit failure. Derived component coordinate + Runtime numerical or status invariant. Keep Phase 0 as a pure JAX transition/port kernel consumed by vm/separator, no new IR or scheduler, no changes to ordinary Engine.run dispatch, exact condition_discrete or agent lifecycles. H+1 sites [K] natural log coefficients, [K,d] information, [K,d,d] precisions, H source-first [K,K,2d] joint [x,y] and [K,K,2d,2d] covariance, destination-indexed affine channels, [H,K,K-1] auxiliaries. Initialize supports and causal messages by scan. Batch local projected tilts and use shared residual-backtracked EC iteration. Carry first-active common gauge and structural log support. Distinct JJ-bound and temporal projection diagnostics. No global covariance or time unrolling.
Read-only side research, high confidence — D12 §§1–4 and tests/oracles/hybrid_separator.py require between-pair covariance, full-tilt quotients, proper active combinations even with signed cavities, FE and moment consistency, plus exposed squared-logit stationarity. kernels/structured_recurrence._pg_mean takes the square root of xi. Its shared-drive D9 table cannot represent these messages. kernels/mixture_evidence.joint_blocks uses [y,x]. agents/regime_filter.py stores destination first, so retain source-first inside and leave axis conversion to future integration. Keep finite tails through conditional normalization, including for learning. Check against independent enumerations and fixed-JJ EC oracle.
Exercise eager vs JIT, single vs vmap (Colony primitive), compact active vs padded inputs, support holes, signed/vacuous and improper tilts, both precisions, H=80 d=8 scale, falsifiable budgets, step rejection, stable FE, adapters. Schedule-independent kernel, no checkpoint change. Cold host CPU gate uses the whole scan solve in fresh cache-disabled processes at H=8,32 plus stress, counts lowered operations, absolute stop before A/B on >=10s/shape. No performance claim for generic Engine or a compiled policy.

**2027-01-02T11:19:11Z**

Phase 0 gate PASSED on 448e6d54. Implemented D12 grouped x/y pair tilt and signed adapters, support and causal initialization scans, residual-backtracked EC with fixed or fitted squared PG auxiliaries, primal/dual checks and host RunStatus plus signed ledger. JJ is a local bound. Temporal projection has no global evidence bound. Exact dispatch remains unchanged. Common log shifts are removed before normalization and charged once to the ledger.
Cold XLA on M2 Max CPU, JAX 0.10.2, fresh cache-disabled process per shape, K=2. At d=2 H=8/32, f64 0.554/0.586s with 3593 StableHLO operations on both, f32 0.570/0.589s with 3591 operations on both. H=80 d=8 f32/f64 0.800/0.758s. Five loops in every graph. All converged below 10s/shape. Reproduce via notes/benchmarks/schedules-and-colony.md §9. Eager vs JIT maximum pair discrepancy 4.45e-16. vmap, padding, sparse, invalid, vacuous, signed −1/3, backtracking and oracle checks passed.
Subtraction/modularity — shared kernels and the VM separator, reusing PG, joint affine blocks, centered scatter, status and ledger. No agent loop or second engine. Core +643/−2 net +641 with no moves. 83,910 tracked lines, 78,423 Python. 108 focused passed. uv run python tools/dashboard.py --run-suite passed 4,665 with 3 skips in 532.225s. Docs, dependency graph and diff checks pass. Ready for cff-zqn3.
