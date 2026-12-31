---
id: cff-dft8
status: in_progress
deps: [cff-toie, cpi-l6nv]
links: [cff-6lri]
created: 2026-12-14T21:52:30Z
type: feature
priority: 2
assignee: coopwilliams
tags: [reduce-limitations, gfe, multiparent, discrete]
---
# Extend observation GFE to compact multi-parent noisy_max and additive_logit channels

## Why / Capability

Audit 5.6 requires every discrete observation GFE composite to take one
categorical state edge, forcing models whose observations depend jointly on
multiple parents (such as position, context and user intent) to materialize a
Cartesian-product state and likelihood table before planning.

## Acceptance Criteria

1. Extend discrete observation `P_SUBSTITUTION` beyond single-parent
   `matrix_cat` to compact multi-parent `noisy_max` and `additive_logit`
   channels (`substituted_role="out"`), composing directly with `cff-toie`'s
   interior-edge cavity contract and `cpi-l6nv`'s adaptive variational parent
   coupling on `additive_logit`.
2. Qualify `noisy_max` and `additive_logit` separately on a two-cause
   shared-effect active-inference fixture whose exact joint reference exhibits a
   clear policy reversal when conditioning on the effect and revealing one
   cause. Compare action rankings, inter-parent dependence, outgoing parent
   messages and GFE ledger terms against the exact small-joint oracle.
3. Exercise exact-zero support, vacuous parent/goal messages, float32 and
   float64, and scale from 2 up to 16 parents and 64 outcomes without Cartesian
   table materialization, reporting intermediate workspace bytes as parent count
   grows. Include the 16-fault (`prior = 0.1`, $\sigma(2k - 4)$ alarm)
   17-coefficient exact conditioning reference (`16.44% -> 13.68% / 16.99%`) to
   benchmark directional explaining-away shifts and bound improvement over
   static D19 while verifying exact stationarity of `additive_logit`'s general
   variational bound (never a binary count-convolution shortcut).
4. Keep kernels pure `jax.vmap`-clean (`jnp.where` / `jax.lax.while_loop`, zero
   host syncs) and verify a 3-member permuted mixed-status `Colony` batch
   matches standalone `Engine` runs.
- When composed with `cff-6lri`, exercise a permuted homogeneous bucket
  and verify batched execution without a per-member serial fallback.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Change-path row: **New factor or rule family** (`compiler/specialized/discovery.py`,
  `compiler/specialized/composites.py`, `kernels/multiparent_discrete.py`,
  `vm/ledger_terms.py`). Do not lower multi-parent GFE nodes into dense
  $\prod K_i$ tables behind the scenes.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` and
  `single-instance/vmap`; `current/legacy checkpoint` is `N/A` (existing
  serialized `matrix_cat` GFE templates remain unchanged).

## Notes

**2026-12-31T00:05:45Z**

Pre-code design check — New factor or rule family. Extend the existing categorical GfeClaim/GfePlan with the fixed channel family and ordered parent cards. Reuse registered packing, the existing preference face, dynamic tables, ExecutionDelta, composite ledger and engine. Factor the D05.1a stationarity equations through outcome-space natural parameters and contract compact D19 likelihood columns in bounded workspace, with no Cartesian state, dense conditional, stored joint or scenario branch. Ordinary observed channels retain D19 conditional tilts. Check exact parent messages, prediction, signed energy, competing-cause policy ordering and conditional response against independent enumeration and the test-only 17-coefficient reference. Separate original and substituted support, including zero mass, missing/vacuous messages, sparse conditional preferences, both dtypes, 2–16 parents and 64 outcomes. Require gauge fixing, globalized descent, explicit finite undamped residual, budget and divergence, host/JIT, flood/scheduled, single/permuted mixed-status Colony vmap. Legacy and current checkpoint migration N/A, matrix_cat layout preserved.

**2026-12-31T00:05:52Z**

Side research — Can D05.1a preserve both the normalized physical prediction and paired parent dependence? q_b(X) ∝ d(X) exp(A_Xᵀ b − H(A_X)) and the half-step toward Lw−log r are exact in outcome coordinates. Cavity-dependent coarsenings can violate the envelope derivative and the static D19 minorant is not a channel. Sparse noisy maxima can be tested by the greatest minimum supported source level. The specialized claim, group, support, ledger and overlay must respect all canonical input roles and the conditional preference must not alias any input. Source: independent D05.1a/D19 derivations, kernels/interior_gfe.py, compiler/specialized/{discovery,composites,packing}.py, vm/{execution,ledger_terms}. High confidence in algebra and path inventory. Measure actual time and scratch at scale.
