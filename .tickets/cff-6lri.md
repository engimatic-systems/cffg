---
id: cff-6lri
status: open
deps: [ct1r-renn, ct1r-9qqy, cff-94mg, cff-zndo, cff-toie, cff-dft8]
links: []
created: 2026-12-15T03:04:29Z
type: feature
priority: 3
assignee: coopwilliams
parent: cff-wgf9
tags: [reduce-limitations, colony, vmap, gfe, scale]
---
# Vectorize Colony execution across exact trees, mixed-GFE phases, adaptive Gaussian charts and mu3

## Why / Capability

Audit 5.5 (`colony.py`). `Colony.run` falls back to sequential Python member
loops whenever a bucket runs an exact tree pass, the default mixed-GFE
trust-region outer phase, an adaptive sigma-point Gaussian chart update, or a
stochastic `mu3` estimator—making parallel mental-model banks (Theory of Mind)
and branched belief-tree rollouts (Sophisticated Active Inference) pay serial
host-dispatch overhead.

## Acceptance Criteria

1. Execute homogeneous `_batch_signature` `Colony` buckets under batched
   `jax.vmap` device kernels across exact conditioned/unconditioned trees,
   mixed-GFE trust-region phases, adaptive sigma-point Gaussian linearizations,
   and split-key `mu3` runs without per-member host Python dispatch loops or
   per-member host `float()`/`bool()` branches.
2. Preserve strict per-member isolation across iterative and exact routes:
   - For iterative paths (mixed-GFE trust-region, adaptive Gaussian, `mu3`),
     permute a 3-member batch (early-converging, full-sweep, and diverging or
     low-ESS/budget-exhausted member) with member-bound keys, verifying
     identical status, beliefs, energies, failure diagnostics, learned updates
     and key advancement (strictly where a key is consumed) against untouched
     standalone `Engine` runs.
   - For exact `two_pass` trees (`exact_strategy.py:52–59`), permute one
     conditioned-tree bucket (`shared_sensor` identity sensors at labels `0` and
     `1` plus reversed second sensor at label `0` $\implies$ `CONVERGED`,
     `CONVERGED`, `INFEASIBLE`, each in 1 iteration in float32/64) and a
     separate unconditioned ordinary tree, asserting `two_pass` ran and matching
     standalone status, support, iteration count and energy.
3. Instrument and benchmark XLA trace counts, host-to-device dispatches,
   resident/peak workspace memory and wall-time throughput separately from the
   3-member correctness test across $1\times$, $16\times$ and $128\times$
   members, requiring zero new compilations after bucket warmup.
4. Exercise exact-zero (`NEG`) sparse support, vacuous messages, masked
   observations and float32/float64 precision across mixed-status batches.
5. Update `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`.

## Design & Guardrails

- `docs/ARCHITECTURE.md` **Runtime numerical or status invariant** (`colony.py`,
  `compiled_iteration.py`, `exact_strategy.py`, `gfe_trust_region.py`,
  `mu3.py`). Freeze converged or failed members in-place via array masks
  (`jnp.where` / `jax.lax.while_loop`) while active neighbors continue, honoring
  `cff-94mg`'s undamped fixed-point residual gate and `cff-zndo`'s fixed-shape
  per-member `Learnables` payloads.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` /
  `two_pass` / `mixed`, and `single-instance/vmap` parity; `current/legacy
  checkpoint` is `N/A` beyond `cff-zndo` bundle spawns.
