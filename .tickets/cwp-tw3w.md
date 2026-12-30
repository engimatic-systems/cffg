---
id: cwp-tw3w
status: closed
deps: []
links: []
created: 2026-12-23T20:50:50Z
type: feature
priority: 1
assignee: coopwilliams
parent: cap-d9ci
tags: [goals, wave15]
---
# Solve a categorical P-substituted sensor facing a live preference parent

## Why / Capability

A slow context can affect a child preference and receive information back.
Start with a categorical observation facing a conditional preference with its
own parent, the smallest bidirectional case.

## Acceptance Criteria

- Derive the Part II facing pair for matrix_cat with separate q(z) and q(w),
  r(y) = Σ q(z)p(y|z). Use E_q(w) log C(y|w) and E_r log C(y|w) in the two
  directions. Preserve log r in the objective under expectation substitution.
  Show consistency, signs, support and every node and edge owner.
- For z ~ Bern(.75), y=z, w ~ Bern(.5), C=.9 on matches and .1 otherwise,
  minimize KL_z − H(z) + KL_w − E log C. Require qz(1)=r(1)=qw(1)=.75 and
  total .49779662348 nats. Verify gradients independently. Adding an extra
  +H(r) at the same beliefs would give 1.06013176810, a failing control.
  Joint conditioning solves a different problem.
- Recover fixed terminal goals. Vary an interior parent to flip an action, and
  vary a child to change its parent. Compare an independently optimized
  objective, undamped residual and returned beliefs. Preserve exact impossible
  faces without 0/0.
- Check sparse, all-zero, vacuous and tied cases, f32/f64 and 10–100× states.
  Project gauge and globalize solves. Distinguish convergence, exhaustion,
  invalid support and divergence including nonfinite FE.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest IR/Arena/Engine
  extension that passes the oracle and what code gets unified or deleted (`none`
  with evidence). Share the interior `P_SUBSTITUTION` composite hook with
  `cff-toie` (no one-ticket `FacingPairPlan`, no new goal type).
- New factor or rule family and Runtime numerical or status invariant
  (`AGENTS.md` standing surfaces; `current/legacy checkpoint` N/A).

## Notes

**2026-12-23T20:52:12Z**

Can a preference have a live parent before arbitrary interior admission? Yes, under the facing-pair factorization. Part I §5.5 (https://arxiv.org/abs/2306.08014), Part II §§4.1–4.4 (https://arxiv.org/abs/2306.02733). High confidence in this restricted case. The binary check above is independently derived. Equation 20 on the state does not license an unrestricted quotient at y.

**2026-12-24T18:47:16Z**

Why compare the signed owners? Part II Eqs. 7–17 (https://arxiv.org/pdf/2306.02733v3#page=12) and D05.1 give one net output entropy for the factorized pair. Adding it back twice changes the z derivative by log 3. Independently checked the stationary gradient and the Gaussian probe by quadrature. High confidence under these factorizations only.

**2026-12-27T10:17:38Z**

Pre-code design check — extend the existing P_SUBSTITUTION discovery and GfeClaim → GfePlan path with the optional preference-parent cardinality and ordinary gather/scatter slots. Require MEAN_FIELD on the facing matrix_cat, distinct z and w, fixed matrices. Reuse GFE ownership, packing, parameter addresses, ExecutionDelta, schedules, checks and ledger. No new IR, factor, goal type or second inference runtime. Replace the fixed-leaf-only restriction on this proven face. Keep general downstream regions in cff-toie.

Three probes — (1) Can this fit the existing composite? Yes, compiler/specialized/{discovery,composites,packing}, reserved_layout, vm/arena_tables and schedule need separate shapes but the same consumed nodes and excluded edge. (2) What survives absorption? One negative predictive entropy, both parent negative entropies and one cross energy in vm/ledger_terms with ordinary z,w corrections. D05.1, kernels/rules.py, vm/execution/{synchronous,failures}. High confidence. (3) Globalize? Eliminate w with a masked log normalizer. The reduced positive entropy curvature costs at most twice KL(z' || z) by data processing, the remaining negative log normalizer is concave. Use projected half steps, compare deterministic starts by energy and report the undamped residual. High confidence on descent, local stationarity only for multimodal objectives.

New factor or rule family + Runtime numerical or status invariant. Test signed owners, sparse and empty support, vacuous/tied, numerical failure, independent gradients, f32/f64 and 10–100× scale. Exercise host/JIT, flooding/mixed, single/vmap, reserved shapes. Checkpoints N/A, existing template serialization unchanged.

**2026-12-27T10:39:27Z**

D05.1a and the native GFE plan now admit a MEAN_FIELD conditional matrix_cat preference, with declared separate parents. Both extrinsic messages, signed objective, implicit derivative, support checks, reserved layout and overlay share the same composite. Verified the .75/.75 prediction at .497796623481 nats. The solver certifies a selected stationary face, no global optimum guarantee. The next extension cff-03s5 must condition on any shared context explicitly.

221 focused regressions and 9 slow checks passed. First dashboard exposed exact-reserve callback and unary ownership regressions. Fixed the callback default and reused registered unary potentials to seed compatible cavities. Then 62 focused checks and a clean exit dashboard with 4,108 passing in 352 s (teardown warning from JAX GC callback), docs/deps/diff checks passed.
