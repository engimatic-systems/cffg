---
id: cff-dft8
status: open
deps: [cff-toie, cpi-l6nv]
links: [cff-wu6k, cff-6lri]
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
5. Delete the resolved single-input GFE item in
   `docs/todo-notes/engine-refinements.md` if fully superseded.
- When composed with cff-6lri, exercise a permuted homogeneous bucket
  and verify batched execution without a per-member serial fallback.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Change-path row: **New factor or rule family** (`specialized/discovery.py`,
  `specialized/composites.py`, `multiparent_discrete.py`, `ledger_terms.py`).
  Do not lower multi-parent GFE nodes into dense $\prod K_i$ tables behind the
  scenes.
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled` and
  `single-instance/vmap`; `current/legacy checkpoint` is `N/A` (existing
  serialized `matrix_cat` GFE templates remain unchanged).
