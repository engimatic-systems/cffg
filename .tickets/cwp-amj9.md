---
id: cwp-amj9
status: open
deps: [cwp-zxso]
links: [cff-qmx7]
created: 2026-12-23T20:57:11Z
type: feature
priority: 2
assignee: coopwilliams
parent: cff-4ya5
tags: [wave4, persistence]
---
# Keep masked entity slots distinct across occlusion, departure and reuse

## Why / Capability

Represent many possible entities while distinguishing temporarily unobserved,
genuinely inactive and newly assigned slots. This is useful even with no
learned component births.

## Acceptance Criteria

- Declare stable scoped identity, generation and active/visible masks for at
  least 32 entities. An occluded entity can evolve unobserved. A dormant slot
  contributes no spurious probability, entropy, message, count or decision.
  Masks must not make an invalid all-empty model look feasible.
- Activate, hide, move, remove and reuse a slot with a different generation.
  Reject a stale observation. Compare evidence, marginals, FE, contacts and
  private and tied learner counts with a freshly built active-only model at
  every change.
- Require no retrace after capacity warmup and a named overflow outcome before
  mutation. Exercise exact zeros, vacuity, impossible contacts, f32/f64, 10×
  capacity, 100× ticks, permutation, restart and rollback. Track memory and
  workspace.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New IR field and Learnable or checkpoint feature. Extend plates, bindings,
  ledger, estimator and checkpoint identity. Check host/JIT,
  flooding/scheduled, single/vmap and current/legacy restoration.
- The caller supplies measured inputs. Inferring identity or birth is a
  separate model. Keep inferred component growth in cff-qmx7.
