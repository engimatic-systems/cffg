---
id: cwp-zxso
status: open
deps: [cff-czln, cff-zndo, ct1r-ksai, ct1r-42zq]
links: [cap-uqt0]
created: 2026-12-23T20:55:21Z
type: feature
priority: 2
assignee: coopwilliams
tags: [plates, wave2]
---
# Resolve scoped component addresses and size reserved plate storage without Studio

## Why / Capability

Resolve one element of a nested, reserved model by its stable address before
any user interface loads. A small edit must not force Python expansion of
every sibling.

## Acceptance Criteria

- Use reversible ScopedAddress paths across taps, bonds, Broadcast hubs,
  AgentSpec, learner manifests and template edits. Preserve all nested copy
  IDs and reject ambiguous, stale and out-of-range local names before binding.
  Verify private and tied owners through resize and reload.
- Extend plate_storage sizing to gaussian_affine, noisy_max and
  additive_logit. Report active bytes, reserve padding and total persistent
  storage by dtype, independent of peak workspace. Compare with actual
  allocated buffers in f32/f64 through 100× plates.
- Verify zero extra traces on matched-capacity rebinds after warmup
  (including reconstructed `Engine`), overflow rollback, and explicit rebuild
  for changed groups; leave broader repeated-retrace/invalidation benchmarking
  to `cap-uqt0`. Check invalid masks, exact zeros, vacuous and missing ports.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New IR field and Learnable or checkpoint feature. Cover `core/plates.py`,
  `core/edits.py`, `core/validate.py`, `compiler/resolution/`,
  `vm/plate_storage.py`, and `vm/bundle.py`. Test host/JIT and current/legacy
  archives. Flooding/scheduled and single/vmap N/A for lookup. Verify existing
  execution after rebinding.
- `cff-1710` (parked `P3`) consumes the host result in Studio. `cap-uqt0`
  owns broader repeated-retrace and invalidation measurement.
