---
id: cwp-dd3u
status: open
deps: [cff-czln, ct1r-ul0i]
links: [cff-toie]
created: 2026-12-23T20:50:50Z
type: feature
priority: 2
assignee: coopwilliams
tags: [goals, learning, wave2]
---
# Lower learned sensors and separate realized evidence from pending preferences

## Why / Capability

A sensor can learn from real observations even when a preference for its
output is itself learned. Their commit clocks must stay separate.

## Acceptance Criteria

- Support goals.lower with Dirichlet-learned matrix_cat sensors under BFE and
  GFE on a terminal preference. Preserve the parameter owner and verify the
  exact scope of any substitution, novelty or projection.
- Compare sensor A alone, preference C alone and both together on a rolling
  model. A only consumes realized observe evidence. C uses the Fig. 5
  idempotent plan stage and reset_episode commit. Planning, replay or
  overriding cannot manufacture sensor data.
- Compare learned tables, pending stages, signed FE, chosen actions and
  statuses against explicit updates. Exercise sparse support, impossible
  outcomes, vacuous missing readings, f32/f64 and 100× replanning. Fail,
  restore and retry after each type of stage.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature and Runtime numerical or status invariant.
  Exercise goals/lowering, agent, learn plans and bundles across host/JIT,
  flooding/scheduled, single/vmap with three permuted members and
  current/legacy archives.
- No general interior edge required. Verify later composition with cff-toie.
