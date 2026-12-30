---
id: cwp-wdcz
status: closed
deps: [cff-mlah, cw-pc51]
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

## Notes

**2026-12-30T13:57:44Z**

Pre-code design check — Runtime numerical or status invariant and Learnable or checkpoint feature. Extend agents/structure_scoring with a sequential path using the existing Candidate, TickCursor.stage, Engine/Colony and Learnables. Compute normalized missing-port laws from native log messages, Gaussian moments and mixture cavities, preserving exact zeros and explicitly labeling approximation. Keep old independent-event BFE separate. Reuse the sensing predicate and Gaussian density kernel. Use one common ordered prefix with staged branch-local rollover, learner copies and resumable checkpoints. No parallel solver, IR, callback policy, or task-specific code. Check host/JIT, auto/flood, grouped/vmap and single, both precisions, sparse/vacuous/extreme inputs, 100× trace, same-step controls/copies, rollback, current and legacy restarts.

**2026-12-30T13:57:44Z**

What supplies a fair sequential prediction? The two read-only code audits found compare_candidates fits a single snapshot and sums independent-event FE. Use normalized predictive log laws before binding each reading, not raw expected-log weights. Reuse Engine.bind_data with explicit missing values, categorical log products (vm/readouts/discrete.py), Gaussian moments and gaussian_mixture_predictives, with declared units and lineage. Who owns the cutoff? TickCursor.stage validates same-time copies but the models have different revisions and a watermark cannot prove a common full history. Replay one caller-ordered prefix with applied primitives only. Branch the learner and commit adaptation once after scoring. High confidence from agents/structure_scoring.py, vm/ticks.py, core/clock.py and tests/test_{structure_scoring,observed_endings,clock}.py.

**2026-12-30T14:05:34Z**

Which inputs can silently change the score? Audits of core/phases.schedule, vm/ticks and vm/readouts/discrete found omitted held values, unobserved sensor exclusions, multi-transition gaps and exponentiated tail risks. A controlled static-state probe confirmed five rare float32 likelihoods made a possible event score infinite. Keep the posterior log vector through JSON restart and share the named writes with rolling and functional restore. Score a binary stop and its dependent packet in order. Retain omitted clamps as context only. Check coupled and disconnected credit, no-execution learning and affine scalar observations. Confidence high from the law and lifecycle audits and from the finite 116.04554-nat check.

**2026-12-30T14:18:29Z**

Score each applied transition in source order, then commit the boundary and any learning. Return individual log losses, approximation labels, explicit failures and restartable checkpoints. A verified copy costs zero. The rare float32 trace retains its finite 116.04554-nat loss. The grouped-prior fix in cw-pc51 keeps opposite priors independent.

One Candidate, compilation path, clock and learner constructor serve independent and sequential comparisons. The named log-prior writer replaces two direct scatter paths in rolling inference and functional restart. The new readout uses existing densities and mixture moments. No new IR or domain policy. All scenarios stay in tests.

Against `wave2/05-cff-464o`, `src/cffg/` has +555 / −53 lines (net +502). No file moves. Core totals 58870 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

Runtime numerical or status invariant and Learnable or checkpoint feature. This host path stages updates around the existing grouped vmap and individual Engine solves. It handles discrete and continuous point measurements. Joint switching carry is projected to labeled marginals. Submit co-firing owners in one step. Unseen buffered likelihoods, intervals and unknown normalizers are rejected. Legacy rolling checkpoints remain separate.

Validation — 34 focused comparison tests passed including the 400-step order checks in both dtypes, HMM and Kalman analytic predictions, log mixture tails, held-out reversal, loopy status, masks, controls, copies and restart. The 19 scalar and scoring checks and 6 selected rolling restart checks passed. `uv run python tools/dashboard.py --run-suite` passed with 4,250 passed and 3 skipped in 381 s. Documentation, hygiene, README, dependency graph and whitespace checks passed.

The next PR isolates exact fixed-assignment prior replacement. Use the predictive path for changes in topology and fractional hidden counts. No task-utility claim.
