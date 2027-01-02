---
id: cwp-h6o0
status: open
deps: [cff-0a1g, cap-sflr]
links: []
created: 2026-12-23T20:54:11Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave2, hybrid, goals]
---
# Run a substituted hybrid sensor through unified RollingAgent (Gaussian window)

## Why / Capability

Engine admission of a fixed hybrid preference alone does not let a rolling
model seek an informative observation. The native Gaussian rolling window
(`agents/gaussian_agent.py` behind unified `RollingAgent`) currently rejects
the planning constraint before inference.

## Acceptance Criteria

- Give the same leaf `P_SUBSTITUTION` model to `Engine` and the unified public
  `RollingAgent` constructor (`cwp-723z`). Qualify a supported hidden-selector
  window with sensing cost and a probe/idle reversal. Compare signed terms,
  selected method, bounds, action, and next filter posterior with fresh
  horizon solves.
- One admission decision must cover construction, restore, replanning, and an
  applied override. Explain any loss of guarantees before execution. Do not
  simply delete the constraint check. Resolve absent and partial readings
  without treating planned evidence as observed.
- Check `f32`/`f64`, vacuous and exact-zero selector inputs, rank loss,
  contradictory observations, `10×` horizons, failed retry, and restore before
  and after a probe. Separate unsupported geometry from divergence.
- Trace `damp` handling through `RollingAgent.act` / `propose` and hybrid
  groups as well as Gaussian dispatch. Compare effective options with
  `Engine.run`. Route eligibility through `cap-sflr` wherever behavior is
  identical.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Audit `agents/_rolling.py`, `agents/gaussian_agent.py`, `core/gaussian_agent.py`,
  and dispatch. Verify host/JIT and current/legacy restore. Compare
  flooding/scheduled on `Engine`. Single/vmap N/A for the host wrapper.
- Start with fixed preferences. Interior preferences and a new control gain
  are independent.
