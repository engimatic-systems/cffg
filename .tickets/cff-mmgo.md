---
id: cff-mmgo
status: open
deps: [cff-czln, cff-tn98, cff-zndo]
links: []
created: 2026-12-15T03:04:29Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-wgf9
tags: [reduce-limitations, particles, learning, gaussian, colony]
---
# Weight parameter particles by their own marginal predictions and preserve state ancestry

## Why / Capability

Particles tracking continuous parameters need predictive likelihoods under
uncertain states. Integrate those states separately for each parameter before
updating, resampling or moving particles. cwp-8ax0 handles bounded replay.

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
   over log densities plus log weights on positive nodes for nonlinear
   means. Normalize weights, skip zeros exactly and reject signed rules.
   Weights (−1,1,1) and likelihoods (.99,.01,.01) would give −.97.
   Test all-impossible supports.
   Cover the $P_i \to 0$ known-regressor limit and an equal-mean,
   unequal-predictive-variance control where one reading shifts particle odds.
3. Propagate per-particle conditional state carries through resampling
   `ancestors` (including duplicates) and accepted/rejected Metropolis moves
   (persistent $x \sim \mathcal{N}(0, 1)$, $y = \theta x + \epsilon$, $y_1 = 1$:
   filtered `(0.5, 0.5)` at $\theta = 1$, forced accepted move to $\theta = 2$
   $\implies$ next predictive `(0.8, 1.8)` rather than stale `(1, 3)`, plus
   rejected-move and save/restore parity on next increment and key). Persist in `RollingAgent`
   and `Colony` across exact zeros, impossible or vacuous readings,
   full-row masks, low-ESS resampling, float32/64 and
   $10\times$ scale.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- `docs/architecture/README.md` **Learnable or checkpoint feature**
  (`static_parameter_particles.py`, `gaussian_agent.py`, `colony.py`,
  `bundle.py`). Keep full-history and history-free targets explicit.
- Duplicated execution surfaces: verify `host/JIT`, `single-instance/vmap`
  (`Colony` member-keyed PRNG isolation) and `current/legacy checkpoint`
  round-trips; `flooding/scheduled` applies to underlying state inference.
