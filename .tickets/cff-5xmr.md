---
id: cff-5xmr
status: closed
deps: []
links: []
created: 2026-12-21T19:03:37Z
type: bug
priority: 1
assignee: coopwilliams
tags: [numerics, robustness, ledger, derivations]
---
# Remove literal 1e-12 categorical ledger cutoff and verify dual-dtype AXIOM spatial coupling

## Why / Capability

`src/cffg/efrules.py:141` defines `_CATEGORICAL_TERM_CUTOFF = 1e-12` (also
imported in `src/cffg/execution/indexed_transition.py:124`), violating the
`AGENTS.md` Numerical Robustness Contract by silently dropping legitimate
`float64` positive-probability contributions in $(0, 10^{-12}]$ inside
`JCategoricalFamily.energy` and `negative_entropy_from_moments` (which forced
`src/cffg/rules.py:298` to pass `cutoff=0.0` so node and interior-edge entropies
would not disagree on sparse `D06a` beliefs). Meanwhile, the `1e-8` scalar added
to every position-precision entry and centered gradient in
`src/cffg/experiments/axiom_spatial.py:66` (`docs/derivations/D04-gaussian-conjugate-learning.md:63`)
is **not** a numerical ridge: it is an explicit rank-one cross-axis model
coupling ($10^{-8}\mathbf{1}\mathbf{1}^\top$) from the released AXIOM position
model (`cov[0, 1] ≈ -2.5e-9` in both `float32` and `float64`) that must be
preserved and verified across both precisions rather than replaced with a
dtype-dependent epsilon guard.

## Acceptance Criteria

1. Replace `_CATEGORICAL_TERM_CUTOFF = 1e-12` in `src/cffg/efrules.py` (and audit
   `src/cffg/execution/indexed_transition.py`) with exact zero-mass / `NEG`-sentinel
   support masking (`probability > 0` with `log_support` guards, matching
   `JCategoricalFamily.kl` and `_state_negative_entropy`), removing the `cutoff`
   split between node and interior-edge categorical entropies.
2. Verify exact tree `BFE == -log Z` in `float64` when valid supported branches
   carry tail probabilities in $[10^{-20}, 10^{-12}]$, while preserving `0 log 0 = 0`
   on exact `NEG` structural zeros in both `float32` and `float64`.
3. Preserve the released `1e-8` rank-one cross-axis coupling term in
   `src/cffg/experiments/axiom_spatial.py:63-68` and document it explicitly as a
   model coefficient (not a numerical conditioning ridge) in `axiom_spatial.py`
   and `docs/derivations/D04-gaussian-conjugate-learning.md` (§D04.3). Extend
   `tests/test_axiom_spatial.py:test_released_scalar_precision_couples_two_position_axes`
   to verify the coupled two-axis posterior mean and off-diagonal covariance in
   both `float32` and `float64`.
4. Any numerical guard introduced or retained must have its own demonstrated
   failure mechanism and documented invariant derived from `jnp.finfo(dtype)`.
   Exercise exact `NEG` zeros, vacuous cavities, `float32` vs. `float64`
   deep-tail probabilities, and $100\times$ cardinality / batch scale; pass
   `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Never alter physical model coefficients with `finfo(dtype)` heuristics, and
  never introduce replacement literal probability floors.
- Change-path row: **Runtime numerical or status invariant**
  (`docs/architecture/README.md`, `src/cffg/efrules.py`, `src/cffg/rules.py`,
  `src/cffg/execution/indexed_transition.py`, `src/cffg/experiments/axiom_spatial.py`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`
  (including `Colony` sparse `indexed_transition`), and `single-instance/vmap`;
  `current/legacy checkpoint` is `N/A`.

## Notes

**2026-12-27T05:52:24Z**

Pre-code design check — Runtime numerical or status invariant. Keep the existing categorical natural family as the only owner of support-aware entropy and energy. Remove the cutoff parameter, per-caller overrides and indexed cutoff replay check. Preserve independent indexed range guards and the AXIOM rank-one coefficient. No new IR, Arena, Engine or runtime. Check host/JIT, flooding/scheduled and single/vmap (dense and indexed Colony), checkpoint N/A. Test exact zeros and vacuous inputs, tails through 1e-20 at 100× batch/cardinality in both dtypes, and tree evidence.

**2026-12-27T06:02:42Z**

Removed the cutoff and the associated indexed replay trigger. Both tree schedules reproduced an absolute ledger error of 6.93e-13 before the fix. The shared predicate keeps supported masses through 1e-20, including JIT/vmap and sparse Colony coverage. Both AXIOM precisions retain the cross-axis mean and covariance. Focused tree, indexed, spatial, D06a and ledger tests 63 passed. Full dashboard 3931 passed in 428.58s. Docs, dependency cycle and diff checks passed. Next cff-va5z and cff-r864.
