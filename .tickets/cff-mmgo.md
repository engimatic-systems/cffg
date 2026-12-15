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

Audit 2.7 and 2.8b (`static_parameter_particles.py`). `static_parameter_particles`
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
   ($O(L)$ per-tick cost and memory) where incoming weights and Metropolis moves
   target the **same** distribution at window eviction: under a declared
   sliding-window target, downdate unresampled weights for evicted readings
   (two equal-weight $\pm 1$ unit-noise particles, readings `1` then `0`,
   $L=1$, ESS threshold `0.01`, rejected first-tick moves $\implies$ `1:1`
   pre-move odds vs. `exp(2):1` under full history or an exact sufficient
   summary, checked across save/restore at eviction). Specify which normalizer
   `log_evidence` estimates under each policy (`DERIVATIONS.md` D6d applies only
   when the full target is preserved). Separate full-history, fixed-lag-$L$ and
   `cff-czln` history-free (`move_steps=0`) checkpoint formats, failing closed
   on undeclared target switches, and benchmark tracking/ESS across shifts.
4. Propagate per-particle conditional state carries through resampling
   `ancestors` (including duplicates) and accepted/rejected Metropolis moves
   (persistent $x \sim \mathcal{N}(0, 1)$, $y = \theta x + \epsilon$, $y_1 = 1$:
   filtered `(0.5, 0.5)` at $\theta = 1$, forced accepted move to $\theta = 2$
   $\implies$ next predictive `(0.8, 1.8)` rather than stale `(1, 3)`, plus
   rejected-move and save/restore parity on next increment and key; rebuild
   against the declared boundary for bounded replay). Persist in `RollingAgent`
   and `Colony` across full-row masks, low-ESS resampling, float32/64 and
   $10\times$ scale.
5. Update `README.md`, `docs/ARCHITECTURE.md`, `docs/DERIVATIONS.md` and
   `docs/LIMITATIONS.md`.

## Design & Guardrails

- `docs/ARCHITECTURE.md` **Learnable or checkpoint feature**
  (`static_parameter_particles.py`, `gaussian_agent.py`, `colony.py`,
  `bundle.py`). Never silently convert between exact full-posterior and
  windowed-target MCMC.
- Duplicated execution surfaces: verify `host/JIT`, `single-instance/vmap`
  (`Colony` member-keyed PRNG isolation) and `current/legacy checkpoint`
  round-trips; `flooding/scheduled` applies to underlying state inference.
