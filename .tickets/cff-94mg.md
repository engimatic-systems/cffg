---
id: cff-94mg
status: closed
deps: [ctmr-tlet]
links: []
created: 2026-12-14T21:50:53Z
type: bug
priority: 1
assignee: coopwilliams
parent: cff-ic9i
tags: [solver, csp, rslds, hybrid]
---
# Enforce undamped solver residuals, persistent decimation clamps and row-masked hybrid observations

## Why / Capability

Audit 5.4, 5.8, 3.3 and 3.8 allow silent loss of solver or observation
integrity: heavy damping reports `CONVERGED` near initialization because step
size is checked after multiplying by `1 - damp` (`5.4`), `csp.py` decimation
overwrites earlier `clamp_edge` choices on later sweeps (`5.8`), `rslds_fit`
strips `MaskedArray` masks and fits dummy numbers (`3.3`), and switching
Gaussian outputs reject direct `DATA` (`3.8`).

## Acceptance Criteria

1. `5.4`: Enforce `0.0 <= damp < 1.0` before any batch or state mutates. Gate
   `Engine.run` and `Colony.run` convergence on the undamped fixed-point
   residual $\|\text{norm}(\mathcal{T}(\mu_{\text{ret}})) - \text{norm}(\mu_{\text{ret}})\|_\infty \le \text{tol}$,
   exact boolean support match and dtype-scaled FE stationarity at the returned
   state across ordinary, mixed and batched schedules (isolating failed batch
   members). For EP sites (which may be signed or singular), verify proper
   cavities/tilts where required, finite moments and a proper combined belief.
2. `5.8`: Persist `clamp_edge` commitments across sweeps, retries and decimation
   rounds as fixed-shape JAX mask/evidence arrays on `EngineState` (never
   edge-keyed Python dicts, preserving `Colony` `_batch_signature`). Validate
   returned tuples via `ctmr-tlet` and distinguish `SATISFIED`,
   `INFEASIBLE_PROVEN` (contradiction or exhaustive search under original
   evidence) and `SEARCH_FAILED` (spent node/depth cap or greedy dead branch,
   exercised with a valid solution just beyond the cap).
3. `3.3`: Reject partially masked correlated vector rows before `np.asarray`
   coercion in both `rslds_init` and `rslds_fit`; keep fully masked ticks on the
   timeline (`g_mask=0`) with zero emission-count contribution and full
   invariance to extreme masked payloads in float32 and float64.
4. `3.8`: Admit direct Gaussian `DATA` (observed or masked) on
   `gaussian_mixture` and `gaussian_mixture_linear` outputs without synthetic
   downstream linear factors. For incoming $\mathcal{N}(m, P)$, compare branch
   $s$ against $\log \mathcal{N}(y \mid C_s m + d_s, C_s P C_s^\top + R_s)$
   including two equal-mean, unequal-variance branches (checking absolute
   log-normalizers, selector log-odds and emission statistics separately), unit
   likelihood with zero emission count while time advances when fully masked,
   sparse selector support, vacuous inputs, float32/64 and $10\times$ scale.
5. Reconcile `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path rows: **Runtime numerical or status invariant** (`5.4`, `5.8`) and
  **New factor or rule family** / conditioning (`3.3`, `3.8`). Do not add an
  `rslds_fit`-only partial-row Schur imputation path; cross-window deadline
  automaton carry (`3.5`) remains deferred with its loud refusal preserved.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` and
  `single-instance/vmap` (including a 3-member permuted mixed-outcome `Colony`
  run); `current/legacy checkpoint` is `N/A`.

## Notes

**2026-12-16T05:25:47Z**

Damping now validates before dispatch. Host and compiled iterations probe the undamped map at the returned candidate, including normalized categorical support, natural parameters and FE. Strong damping cannot freeze individual Colony members into false convergence. Focused solver, schedule, iteration and Colony tests passed (134). Remaining components are row masks, persistent clamps and direct mixture DATA.

**2026-12-16T05:54:15Z**

Implemented all four repairs in 02ceae6..f92cd1b. Masked rSLDS excludes emissions and only interpolates latent seeds. Clamps persist as two state arrays, certified against the original live evidence, including after DATA rebind. Direct Gaussian output DATA uses point densities, flat-input Jacobians, zero-count missing rows and conditional moments. Focused groups passed (29 rSLDS, 72 clamp/lifecycle plus 2 slow, 121 mixture/learning). Initial dashboard 3718 passed and 3 failed. Fixed traced mask handling and stale byte accounting. All 66 affected tests now pass. Revalidate at the next stack tip before closing. Shared rank-deficient mixtures remain tracked by chgr-blty and chgr-g6k8.

**2026-12-16T06:13:58Z**

Combined dashboard at df0ffb5 passed all 3735 tests in 643.55s with no incomplete workers. This verifies the transformed-step fix and the revised byte assertions. The 600s target remains open. No coverage removed.
