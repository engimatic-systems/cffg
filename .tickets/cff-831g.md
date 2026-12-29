---
id: cff-831g
status: open
deps: [cff-ic9i, cgir-a7rb]
links: [cwp-0t4k]
created: 2026-12-15T06:04:11Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ons0
tags: [gamer-roadmap, yomi-hustle, hybrid, interval, control]
---
# Learn and plan with regime-dependent control gains

## Why / Capability

Control authority can change with a hidden regime. A single shared input
matrix cannot model two modes that respond differently to the same command.

## Acceptance Criteria

- Derive the regime-specific A_s x + B_s u + b_s model with noise Q_s and
  centered component_mniw learning of [A_s,B_s,b_s,Q_s]. Use input ports for
  applied controls. Keep planned actions, learner observations and prior
  parameters distinct.
- Propagate shared-subspace backward goal messages and interval action bounds.
  Compare a regime reversal of the optimal action to conditional Gaussian
  integration and a small action grid. Include a zero-authority mode and a
  common-gain case matching the current implementation.
- Verify sufficient statistics, support, bound labels, signed ledger,
  override, restart and failure rollback. Test exact-zero regimes, vacuous and
  improper cavities, singular control maps, f32/f64 and 10× dimensions.
  Require truthful solver exits and dtype-scaled guards.
- Exercise the actual `GaussianFilterSpec` control port, unified
  `RollingAgent` constructor (`agents/_rolling.py` / `agents/gaussian_agent.py`),
  `agents/regime_filter.py` learner, and restored plan. A successful offline
  kernel alone cannot establish that the public agent uses the gain.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family and Learnable or checkpoint feature. Cover
  compiler, component_mniw, planning and rolling. Test host/JIT,
  flooding/scheduled, single/vmap on supported buckets and current/legacy
  archives.
- Build on cff-tn98, chgr-g6k8 and cgir-a7rb. cwp-0t4k handles threshold
  events independently.
