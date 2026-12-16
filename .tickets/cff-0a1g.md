---
id: cff-0a1g
status: closed
deps: [cff-czln, cff-94mg]
links: []
created: 2026-12-14T21:50:53Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ic9i
tags: [hybrid, rolling, nonlinear]
---
# Carry hidden discrete regimes and nonlinear dynamics through rolling control

## Why / Capability

Audit 1.4 and 2.1 block realistic closed-loop rolling models: `HybridRollingAgent`
forces its discrete switch to be observed `DATA` and carries only one Gaussian
across ticks (`1.4`), while `GaussianRollingAgent` rejects saved nonlinear and
neural dynamics bundles that already plan in `Engine` (`2.1`).

## Acceptance Criteria

1. `1.4`: Allow unobserved categorical regime variables in `HybridRollingAgent`
   alongside known applied commands, supporting both declared `MEAN_FIELD`
   factored carry and a $K$-component regime-conditioned Gaussian mixture
   boundary $q(s_t)\mathcal{N}(x_t; m_s, P_s)$. Disclose the IMM one-step
   history-merge projection in result metadata and `docs/LIMITATIONS.md`.
2. Qualify `1.4` on opposite-mean regimes ($\pm m$, zero global mean) with a
   known command in the same tick, showing the next reading disambiguates the
   modes and flips the next command. Quantify two-step history-merge decision
   error against exact short-horizon enumeration where distinct histories land
   in the same current mode with different state beliefs.
3. `2.1`: Admit registered nonlinear and neural transitions (`Taylor`,
   sigma-point, `NeuralMean`) through rolling control. Verify closed-loop
   multi-tick filter state transfer, overridden applied-command accounting,
   finite Bethe free energy, checkpoint/restore and bundle round-trip parity
   against direct `Engine` stepping in float32 and float64.
4. Exercise sparse discrete regime support, vacuous sensor dropouts, float32/64
   and $10\times$ horizon/state dimension scale without silent fallback.
5. Update `README.md`, `docs/ARCHITECTURE.md` and `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path rows: **New IR field** / rolling `AgentSpec` admission and
  **Learnable or checkpoint feature** (`src/cffg/core/gaussian_agent.py`,
  `src/cffg/gaussian_agent.py`, `src/cffg/neural_schema.py`). Reuse `cff-czln`'s
  explicit boundary-factorization rules rather than inferring independence from
  numerical symmetry.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` and
  `current/legacy checkpoint` round-trips (rejecting mismatched boundary forms
  cleanly); `single-instance/vmap` is `N/A` for single-agent rolling wrappers,
  while underlying factor kernels remain `vmap`-compatible.

## Notes

**2026-12-16T09:00:50Z**

Implemented declared JOINT IMM and MEAN_FIELD boundaries in the shared Gaussian/hybrid rolling adapter. Every supported old/new pair runs through Engine, then centered motor statistics pool once. Version 5 restores the mode-conditioned carry and projection. 32 focused and five slow tests passed across float32/64, ten dimensions, neural and cubic means, both nonlinear rules and overrides. Scalar two-step commands -0.083912 projected vs -0.083456 without history merge and -0.085387 for exact enumeration including control. Integration with EP bounds remains cff-ic9i. Docs and cycles passed.
