---
id: cwp-zxso
status: closed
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

## Notes

**2026-12-30T12:50:15Z**

Pre-code design check — New IR field and Learnable or checkpoint feature. Keep existing v1 ScopedAddress records, resolve declared copies by namespace through PlateGrid and share lookup across wiring, validation, selector reload and transactional edits. Reuse grounded agent windows, avoid sibling enumeration on lookup. Extend the host estimator using registered parameter shapes and the compiler’s actual capacity buckets. No new mutable cache, Studio API, solver or checkpoint format. Compare allocated and predicted State leaves, active vs padded, in f32/f64 through 100 copies. Exercise both current and legacy readers and compiled reuse, missing and exact-zero bindings, failed edits and overflow. Schedules and vmap N/A for lookup, unchanged delivery on rebind.

**2026-12-30T12:50:15Z**

Scoped addressing question — can a single lookup avoid expansion? Walk v1 ScopedAddress by declared grid and namespace, reject ambiguous literal paths, consumed taps and stale suffixes. Retain enclosing copy IDs for owners. core/scoped_address.py, core/plates.py, core/validate.py, vm/plate_learning.py. Sizing question — what is allocated? Resolve variadic roles before ParameterSpec shapes, separate conditioned affine rows, count reserve bank and row padding against actual State leaves. compiler/registered/lowering.py, compiler/reserved_layout.py, vm/lifecycle.py, tests/test_capacity.py. High confidence from two independent source audits, verify with runtime tests.

**2026-12-30T13:03:27Z**

Check typed copy paths against live declarations, consuming bonds, hubs and tied owners. Reuse the addresses in compact window validation, edit bundles, learning manifests and sizing. Predict actual active and reserved State leaves for multi-parent affine and discrete factors.

Replaced separate port parsers in validation and sizing. Reused the existing row buckets, parameter shapes, copy installation and grounded rolling windows. A declaration edit changes the schema for every copy of the selected fragment. Private numerical bindings remain per copy. No copy-specific schema or new cache.

Against `wave2/02-cwp-a33l`, `src/cffg/` has +392 / −186 lines (net +206). No file moves. Core totals 58040 nonblank, non-comment Python lines excluding Studio, below the 100k–120k soft ceiling.

New IR field and Learnable or checkpoint feature. Unchanged v1 records, model schema and legacy archive inputs. Pre-bind rejection covers stale plate arrays and masked learners. Host-only lookup, no extra JAX traces for matched capacity. New equality groups rebuild separately. Studio remains parked.

Validation — 160 related checks including legacy bundles passed, as did 6 focused rechecks and reserved growth tests. f32/f64 inventories agreed for 1 and 100 copies with and without reserve. Editing a 100-million-copy source forbade enumeration. Dashboard --run-suite passed 4,211 with 3 skips in 372 s. Docs and dependency checks passed.

Next is cap-uqt0 for repeated invalidation and reuse measurements.
