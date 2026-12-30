---
id: cwp-f4cu
status: closed
deps: [cwp-sn63, cff-0a1g, cw-aqlj, cw-2uau, cw-9ahp, cw-2qno]
links: [cap-a5vd]
created: 2026-12-23T20:54:11Z
type: feature
priority: 2
assignee: coopwilliams
tags: [wave2, hybrid, learning]
---
# Learn regime transitions alongside affine coefficients from a joint boundary

## Why / Capability

A rolling switched plant can adapt its affine law while remaining unable to
learn how often regimes change. Give the transition matrix a single persistent
learner owner.

## Acceptance Criteria

- Bind a Dirichlet regime transition and centered MNIW plant without an
  externally writable alias. Compute joint source–destination credit after the
  informative reading and the correct cross moments for the applied control.
  Score forecasts before learning and update both owners atomically.
- Compare to a tiny switching path enumeration and a frozen-matrix control.
  Distinguish approximate fractional updates, filtered and smoothed targets,
  and early projection error. Missing evidence cannot reinforce a prediction.
  No independent-marginal product.
- Verify zero transition support, all missing, vacuity, invalid owners,
  f32/f64 and 100× ticks. Interrupt between phases and reload. Match counts,
  action, objective, status and rollback after a failed sibling.
- Check a constant context with eight uncertain motor observations then
  one precise cue. Compare immediately committed MNIW statistics against
  pending context-conditioned moments and unrolled smoothing. Verify real
  float32 log weights on the device as well as float64 references.
- Retire the dynamic prior and transition collision for supported bindings,
  keeping conflicting writes invalid. Audit RegimeFilter.validate and its
  host float64 assumption. Document actual accumulation and storage dtypes.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Learnable or checkpoint feature and Derived component coordinate. Check
  `core/gaussian_agent.py` validation and `agents/regime_filter.py` ownership
  through the unified `RollingAgent` lifecycle (`cwp-723z`). Preserve
  MU3/ordinary lifecycle separation. Host/JIT, current/legacy,
  flooding/scheduled on oracle and single/vmap where supported.
- Use current one-per-regime carry first. Check compatibility with cap-a5vd if
  promoted.

## Notes

**2026-12-30T16:32:08Z**

Pre-code design check — Extend the existing RegimeSpec filter transition with one dedicated matrix_cat Dirichlet LearnableSpec. Keep the single-reader, control and prior collision checks and remove public writes to this owned member. Condition each branch privately at its resolved address after ordinary Learnables.write. One pre-event normalized forecast feeds evidence, the joint and both staged owners. Share D16's informative-column test, preserve one Gaussian per destination and reuse the ordinary RollingAgent locked-feedback checkpoint without a second learner, IR, arena or smoother.

Change paths — Learnable or checkpoint feature and Derived component coordinate. Host rolling orchestration, JAX device log normalization for learned transitions and the same underlying Gaussian rules. Preserve frozen legacy carry and ordinary versus MU3 separation. No new flood/scheduled, single/vmap rule or solver, so compare those paths where supported. Check exact zeros, absent or uninformative evidence, invalid bindings, f32 tail revival and f64 path enumeration, 100× ticks, pending restart and failed sibling rollback.

**2026-12-30T16:32:08Z**

Independent probes — where to bind and which oracle distinguishes the update? Core dynamic inputs and compiler addresses permit a dedicated transition without exposing it to set_params. D16 §§4,6 stage normalized predictive columns, while Learnables.write uses expected log potential. NumPy enumeration of the two-regime fixture found joint-versus-product gap 0.19462, and eight ambiguous ticks followed by a cue gave immediate mass 4 vs pending 7.99979 on the first component. Compare augmented MNIW second moments with a full Gaussian trajectory conditional. High confidence in source audit and scalar witnesses. Production dtype and restart still require tests.

**2026-12-30T17:01:13Z**

A Gaussian rolling filter can assign a dedicated matrix_cat to a Dirichlet learner alongside centered MNIW dynamics. The forecast integrates one categorical draw using the pre-reading concentrations. Each supported path contributes its conditional evidence and applied-input moments once. The filter stages both owners together and skips transition columns that received no conditional information.

The update is an immediate fractional projection. D03.9 separates its error from early history merging and delayed evidence. A late cue shifts the first regime's eight-tick mass from 4 to about 7.9998 under delayed weighting. Full smoothing changes the within-regime cross moments as well.

The core window check admits the existing transition declaration and the compiler locks the owned member. VM conditioning reuses its resolved matrix address. The agents use one copy of Learnables and the existing RollingAgent checkpoint and retry lock. The same kernel now applies the informative-column test for both two-rate and Gaussian credit. No second runtime, IR field, or serialized state.

Against `wave2/13-cff-831g`, `src/cffg/` has +170 / −58 lines (net +112). No file moves. Core totals 60370 nonblank, non-comment Python lines excluding Studio, within the 68,000-line limit through 2B.

Learnable or checkpoint feature and Derived component coordinate. Learned log weights normalize on device at window precision. Frozen checkpoints retain host float64 log weights. Centered host accumulation preserves rare contributions to second moments. Conditional solves reuse the same rules and the single host lifecycle. No MU3 or solver changes.

The separate cw-aqlj commit fixes a reproducible next-proposal failure in both frozen and learned controllers. A free input mapped into the output certifies an unbounded forward image before Schur cancellation. Invalid rows still fail. Eager, JIT, vmap, flood and scheduled tests cover the shared kernel.

Validation — `uv run python tools/dashboard.py --run-suite` passed twice with 4,360 passed and 3 skipped. Initial wall time 505s, warm repeat 427s with unchanged coverage. All ten regime-learning cases passed including the 100-tick runs in f32 and f64. The broader focused selection passed 35 rolling, credit and adaptive cases, including the slow nonlinear and bounded controller tests. All 60 mixture-rank and switched-affine cases including slow sweeps passed. Docs, hygiene, readme, dependency cycle and diff checks passed.

Next up is the four-PR Zipper 3 review. The filter retains one Gaussian per regime or global moments and carries no pending smoother.

**2026-12-30T17:22:44Z**

Review found that the shared cw-aqlj kernel still let rotated rank-one inputs and a partially informed parent diverge in float32. Reopened while that prerequisite is repaired. Transition ownership, staged updates and restart passed independent review.

**2026-12-30T17:48:19Z**

Zipper 3 review — closed cw-aqlj, cw-2uau and cw-9ahp in this PR. Shared the ordinary and mixture Gaussian elimination and derivative, removed the coordinate-only guard, corrected reset timing and preserved direct status severity. Against wave2/13-cff-831g the final source delta is +246 / −94 (net +152), no moves, 60,398 core lines. All 148 Gaussian and 34 transition cases including slow tests passed. Full suite 4,372 passed, 3 skipped twice, 568s then 463s warm. Immediate fractional projection and one-history carry remain explicit. Next is re-review.

**2026-12-30T17:55:13Z**

Reopened with cw-aqlj for the gain-versus-source rank corner exposed during re-review. Keep transition and reset semantics unchanged.

**2026-12-30T18:06:36Z**

cw-2qno before coding — the adjacent ordinary gaussian_linear rule reproduces the gain/prior failure when a sibling in its batch is singular. Extract a shared projection kernel from cw-aqlj and remove batch-wide route selection, keeping proper covariance QR. Both new f32 and f64 tests fail before this change. This addresses the repeated rule at its two call sites.

**2026-12-30T18:28:13Z**

Second review repair — cw-aqlj and cw-2qno share the projected partial-input rule in kernels/gaussian_projection.py. Removed the batch determinant switch, joint-design test and ordinary pseudoinverse derivative. No files moved. Relative to wave2/13-cff-831g, src/cffg/ is +428 / −239 (net +189) and core totals 60,430 lines. After 206 targeted checks including bank products and switched control, another 184 including slow tests passed on the unified rule. Full dashboard passed twice, 4,380 passed and 3 skipped, 626s then 488s warm without changing selection. Docs, diagram, dependency and diff checks passed. Re-review before cwp-h6o0.
