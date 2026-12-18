---
id: cff-tn98
status: closed
deps: []
links: []
created: 2026-12-14T21:50:53Z
type: feature
priority: 1
assignee: coopwilliams
parent: cff-ic9i
tags: [learning, gaussian, continuous-control, training]
---
# Condition gaussian_affine control ports for MNIW motor learning and support streaming Adam continuation

## Why / Capability

Audit 1.3, 1.5 and 2.5 prevent online sensorimotor adaptation: controlled affine
filtering mutates `b + B @ applied` in place and collides with MNIW ownership
(`1.3`), conjugate `Gamma`, `Beta`, Gaussian precision and `gaussian_affine`
posteriors lack `Learnables` persistence (`1.5`), and `MeanTrainer` hashes fixed
observation arrays into its checkpoint digest so Adam cannot continue on new
readings (`2.5`).

## Acceptance Criteria

1. `1.3`: Extend `gaussian_affine` (`gaussian_kernels.py`,
   `multiparent_gaussian.py`) with exact input-port `DATA` conditioning for
   applied commands $u_t$ (folding deterministic $u_t$ without mutating
   `params["b"]` or adding variance ridges), lag-covariance
   `centered_affine_statistics` over $[x_{t+1}; x_t; u_{\text{applied}}; 1]$,
   and MNIW ownership of `([A, B], b, Q)` in `gaussian_learning.py`. Verify
   against dense Gaussian conditioning when proposed and applied commands
   differ, confirming applied $u_t$ updates once and reaches both rolling
   windows after save/restart.
2. `1.5`: Register `Learnables` owners for `Gamma`–`Poisson`, `Beta`–`Bernoulli`
   and Gaussian precision alongside `gaussian_affine` MNIW. Verify natural
   sufficient statistics and predictive beliefs match a single uninterrupted
   graph across sparse/boundary counts, masked readings, float32/64 and
   $10\times$ dimension scale.
3. `2.5`: Keep exact-dataset `MeanTrainer.resume()` distinct from schema-checked
   streaming continuation (`step_online()`), validating factor, role and
   `MeanImplementation` identity so swapped parameter meanings at equal shape
   fail closed. Separate physical and optimizer clocks: all-masked batches
   advance physical ticks while leaving Adam moments and step count unchanged;
   online restore across two distinct batches matches uninterrupted weights,
   moments, step counter and PRNG keys; retried failed ticks never double-apply
   conjugate or Adam updates.
4. Update `README.md`, `docs/ARCHITECTURE.md`, `docs/DERIVATIONS.md` and
   `docs/LIMITATIONS.md`.

## Design & Guardrails

- Change-path rows: **New factor or rule family** (`gaussian_affine` port
  conditioning and centered statistics) and **Learnable or checkpoint feature**
  (`learn.py`, `gaussian_learning.py`, `training.py`, `gaussian_agent.py`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`,
  `single-instance/vmap` (on `gaussian_affine` conditioning/kernels) and
  `current/legacy checkpoint` compatibility for `Learnables` and `MeanTrainer`.

## Notes

**2026-12-16T08:20:46Z**

Implemented applied DATA conditioning and centered lag moments for affine MNIW, scalar prior cavity updates and separate schema-bound online Adam. Focused gates passed: 48 affine/rolling (including slow), 92 schema/bundle/scalar plus EF/VMP cases and 9 trainer tests. Documentation/hygiene clean. Use one deterministic affine input, whole-row masks and the returned online state on gaps. The shared dashboard run will follow the portable owner dependency.

**2026-12-18T19:34:48Z**

Review #320 covers lossless control-port permutations and source identity for central affine learning. Check the New IR field and Learnable or checkpoint feature paths. Keep public command order stable across mapped DATA, MNIW priors, checkpoints and retries. Verify both MNIW variants against serialized flat and plated source declarations. Rule math and numerical guards stay unchanged. Host and compiled learning share resolution, including Colony reuse.

**2026-12-18T19:56:05Z**

Resolved both #320 findings. 90ab15c5 maps public commands by name into the affine DATA port. Verified a swap and a three-cycle through the next learned proposal, with mismatched names rejected. ff04988b retains gaussian_affine_mixture ownership for dense and square-root MNIW after lowering. Both families resumed flat and tied updates here and in a local #321 integration. Cached Colony kept nested source paths. Studio preserved the learner and a forged central factor type failed validation. The selector effects use D20 projected moments.

29 control and serialization tests passed including slow cases, plus 169 related cases. The four final resume cases passed on both branches. The dashboard at ff04988b completed 3,790 cases in 688.264 s with 3,788 passes and two Studio skips. Both passed separately in seven Studio checks with the extra installed. The online trainer took 25.425 s and the two-copy dense resume case took 10.079 s. cff-o339 tracks the 600 s target. Kept the runtime receipt in ~/agent-share/cffg-320-test-suite-runtimes.json to avoid overwriting #321 history. Ready for re-review.

**2026-12-18T22:30:24Z**

Second review of #320. Check shared action parameter axes before any raw writes, even for symmetric priors and tied or equality-linked motor edges. Preserve independent control-port ordering for unshared dynamics. Lower full-width action goals in public command order, including covariance and projected targets. Keep partial command views ineligible. Learnable or checkpoint and factor/rule paths cover ordinary versus goal layouts, filter feedback, restart and native BFE. No change to message equations or stochastic behavior.

**2026-12-18T22:48:09Z**

Second review resolved. 90d3cb23 checks the physical order of shared command axes across equality and tied parameters. A symmetric prior no longer hides mismatched layouts. Filter-only learning can still use independent command order. 1caf5eea maps full action goals, covariance and projected columns for planning while preserving public feedback. Commands and BFE agree with dense Gaussian conditioning. A delayed goal and pending restart matched over three ticks in both precisions.

Passed 23 focused checks including slow cases, 66 related cases and all 3,797 dashboard tests at 1caf5eea. Documentation, hygiene and dependency checks passed. Four workers took 691.340 s versus the 600 s target. The longest online trainer case took 26.071 s and the seven new tests totalled 10.281 case seconds. Runtime follow-up cff-o339. The receipt is ~/agent-share/cffg-320-1caf5eea-test-suite-runtimes.json to avoid conflicts with #321. Ready for re-review.
