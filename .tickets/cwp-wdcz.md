---
id: cwp-wdcz
status: open
deps: [cff-mlah]
links: [cff-m3xj]
created: 2026-12-23T20:55:21Z
type: feature
priority: 2
assignee: coopwilliams
tags: [structure, wave2]
---
# Score predictions sequentially before adapting each candidate

## Why / Capability

Two graphs can explain the same observations with very different internal
energies. Compare the normalized predictions they actually made before seeing
each reading.

## Acceptance Criteria

- From a common cutoff, evaluate −log q_t(y_t | past, applied controls) before
  each observation and any learning. Freeze or adapt explicitly. Match
  support, units, base measure, masking and sensor calibration. Refuse
  incomparable outputs and unknown data-dependent normalizers.
- Respect the information cutoff. When a safety acknowledgment reveals
  the observation, score it jointly or condition on the acknowledgment and
  count its likelihood separately. A later deterministic copy adds zero
  log loss. No conditioning on a future applied command.
- Check exact HMM and Kalman chain likelihoods, analytic Gaussian mixture
  logsumexp and approximate loopy or EP predictions with error labels. No
  solver whitelist. Only use exact two-pass batch evidence when equivalent. Do
  not pool raw FE or charge parameter KL twice.
- Require future-reading invariance, independent reset, changed order and a
  held-out add/prune reversal on spurious versus real switching data. Exercise
  impossible branches, exact zeros, vacuity, f32/f64, 100× traces and failed
  or resumed updates. Preserve original candidates.
- Test the score on fixed likelihoods here. Run performance experiments
  with the four independently built tools before inferring task utility.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Runtime numerical or status invariant and Learnable or checkpoint feature.
  Use `agents/structure_scoring.py`, model predictions, and snapshots. Verify
  host/JIT, flooding/scheduled where supported, single/vmap grouped candidates,
  and current/legacy restoration.
- Independent of editing the topology. External evaluation decides what
  outcome matters.
