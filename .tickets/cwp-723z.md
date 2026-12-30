---
id: cwp-723z
status: closed
deps: [cap-toqt]
links: [cff-sq28]
created: 2026-12-24T18:48:01Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [wave15, time, checkpoint]
---
# Unify rolling event ownership and atomic checkpoint recovery

## Why / Capability

Switching between discrete and continuous models should preserve what was
applied, which evidence is pending and how to recover after an interrupted
write.

## Acceptance Criteria

- Unify `RollingAgent` and `GaussianRollingAgent` behind one `RollingAgent`
  verb lifecycle (`propose`/`act`, `abandon`, `observe(applied, readings)`,
  `checkpoint`, `restore`, `reset_episode`) dispatched transparently from
  serialized specs via `RollingAgent.from_bundles(...)`, retiring the split
  `from_gaussian_bundles -> GaussianRollingAgent` surface and replacing
  `_rolling_bindings`/`_gaussian_rolling_bindings` once trace parity holds.
  Reuse the `cap-toqt` cursor across the unified agent and `Hierarchy` oracle.
- Give continuous and discrete proposals the same `abandon` path before
  execution. Verify retry and cancellation never invent observations, advance
  time, spend a key twice or silently drop an applied command. Unknown
  execution requires reconciliation. Include pending learned preferences.
- Replace direct _agent_checkpoint np.savez publication with a verified atomic
  write. Test interruption before and after replace, including a partial
  payload and disk failure. Keep the last valid version readable. Stage all
  validation before live mutation.
- Collapse repeated _gaussian_agent_checkpoint v2–v7 branches into explicit
  migrations or named refusals. Keep old readers for supported formats.
  Preserve missing-field distinctions, masks, diagnostics, learners, replay
  cursors and PRNG. Check incompatible implicit defaults and failed load
  rollback.
- Compare next command and subsequent trace with uninterrupted control. Cover
  sparse, vacuous, impossible and missing inputs, f32/f64 and 100× ticks.
  Document which pending states can safely resume.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature and Runtime numerical or status invariant.
  Check current/legacy explicitly, host/JIT and flooding/scheduled for
  underlying solves, single/vmap for batched members. No new bundle format by
  default. `cwp-e76h` freezes `Hierarchy` as the D16 oracle after `cff-03s5`.

## Notes

**2026-12-27T09:05:17Z**

Pre-code design check — Learnable or checkpoint feature / Runtime numerical or status invariant. Keep Template, Arena, Engine and bundle schema. Dispatch loaded specs from RollingAgent.from_bundles into native window hooks with one shared proposal, abandon, applied-feedback lock, cursor and checkpoint lifecycle. Replace the two binding modules with one typed resolver, direct NPZ publication with the verified atomic artifact writer and repeated Gaussian format branches with a checked version inventory.
Probes — Agent and action-selection tests require unclocked act to keep drawing, explicit proposals to own pending preferences separately and exact retries to leave PRNG untouched. Both binding modules share port/label/source logic, with distinct identity encodings and sparse sample conventions. Gaussian checkpoint v2–7 readers need compact/extended, v4 dispatch and regime/fallback distinctions. High confidence from agent, checkpoint and rolling test traces. Check v2–7 migrations and refusals, legacy discrete/functional readers, live and interrupted writes, sparse/missing and failed solves, f32/f64 and long traces. Host lifecycle above unchanged JIT auto/flood and single/vmap numerics.

**2026-12-27T09:26:52Z**

One RollingAgent.from_bundles dispatch and shared logical bindings/lifecycle now own requests through abandon, unknown execution, failed feedback retry and checkpoint. Old unclocked categorical act remains a fresh draw. Explicit proposals own preference updates until observation. Verified temporary NPZ readback, staged recovery and atomic replacement preserve the previous or next complete snapshot. A forged fresh decision inside an active hold exposed a reader gap, now a regression. Keep an external journal for the applied payload. No change to bundle schema or D16 numerics.
Validation — 79 targeted passes after the hold repair, 33 slow passes including 100-tick traces per family and dtype, uv run python tools/dashboard.py --run-suite 4030 passed (331s). Net +19 src/cffg lines. Next use this lifecycle in the component proof and the Wave 1.5 exit fixture.
