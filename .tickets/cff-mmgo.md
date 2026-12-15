---
id: cff-mmgo
status: open
deps: [cff-czln, cff-tn98, cff-zndo]
links: []
created: 2026-12-15T03:04:29Z
type: feature
priority: 3
assignee: coopwilliams
parent: cff-wgf9
tags: [reduce-limitations, particles, learning, gaussian, colony]
---
# Weight SMC parameter particles by marginal predictive density and bound rejuvenation lag

## Why / Capability

Audit 2.7 and 2.8b (`parameter_particles.py`). `static_parameter_particles`
requires exact observed regressor vectors outside `RollingAgent`/`Colony`
(`2.7`), and `move_steps > 0` replays the full historical reading log at
$O(T^2)$ cumulative cost (`2.8b`; `move_steps=0` storage is dropped in
`cff-czln`). Agents tracking unknown continuous parameters under uncertain latent
states need proper marginal predictive particle weights and bounded-lag
rejuvenation persisted cleanly inside rolling and batched checkpoints.

## Acceptance Criteria

1. `2.7`: Weight each parameter particle $\theta_i$ strictly by its **log
   marginal predictive density**
   $\log \int p(y_t \mid x_t, \theta_i)\,q(x_t \mid y_{<t}, \theta_i)\,dx_t$
   against pre-observation state beliefs—never
   $\mathbb{E}_{q(x_t)}[\log p(y_t \mid x_t, \theta_i)]$, which drops
   particle-dependent predictive variance. Carry per-particle state predictions
   $q(x_t \mid y_{<t}, \theta_i)$ whenever states depend on $\theta_i$ (any
   shared-state shortcut requires an independence proof or explicit
   approximation opt-in).
2. Verify closed-form affine-in-$x$ integration against
   $\log \mathcal{N}(y_t \mid a_i m_i, a_i^2 P_i + R_i)$ and `logsumexp`
   sigma-point quadrature inside the outer `log` for nonlinear means, covering
   the $P_i \to 0$ known-regressor limit and an equal-mean,
   unequal-predictive-variance control where one reading shifts particle odds.
3. `2.8b`: Support configurable fixed-lag-$L$ `move_steps > 0` rejuvenation
   ($O(L)$ per-tick cost and memory), pairing the $L$ retained readings with an
   explicit prior summary or disclosing the sliding-window target in metadata
   and diagnostics. Separate full-history, fixed-lag-$L$ and `cff-czln`'s
   history-free (`move_steps=0`) checkpoint formats; fail closed if
   `move_steps > 0` is requested on a history-free checkpoint without declaring
   the alternative target, and benchmark tracking and ESS against full replay
   across regime shifts.
4. Persist particle state, PRNG cursors and window buffers in `RollingAgent` and
   `Colony` checkpoints across full-row observation masks, near-degenerate ESS
   resampling, float32/64 and $10\times$ particle/dimension scale.
5. Update `README.md`, `docs/ARCHITECTURE.md`, `docs/DERIVATIONS.md` and
   `docs/LIMITATIONS.md`.

## Design & Guardrails

- `docs/ARCHITECTURE.md` **Learnable or checkpoint feature**
  (`parameter_particles.py`, `gaussian_agent.py`, `colony.py`, `bundle.py`).
  Never silently convert between exact full-posterior and windowed-target MCMC.
- Duplicated execution surfaces: verify `host/JIT`, `single-instance/vmap`
  (`Colony` member-keyed PRNG isolation) and `current/legacy checkpoint`
  round-trips; `flooding/scheduled` applies to underlying state inference.
