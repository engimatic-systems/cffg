---
id: cff-5xmr
status: open
deps: []
links: []
created: 2026-12-21T19:03:37Z
type: bug
priority: 1
assignee: coopwilliams
tags: [numerics, robustness, ledger, derivations]
---
# Remove literal 1e-12 categorical ledger cutoff and dtype-guard 1e-8 AXIOM spatial ridge

## Why / Capability

Two legacy numeric literals violate the `AGENTS.md` Numerical Robustness Contract
(*"No absolute numeric literals as floors, ridges, or clamps... Derive guards
from `jnp.finfo(dtype)`"*):
1. `src/cffg/efrules.py:141` defines `_CATEGORICAL_TERM_CUTOFF = 1e-12` (also
   imported in `src/cffg/execution/indexed_transition.py:124`), silently dropping
   legitimate `float64` positive-probability contributions in $(0, 10^{-12}]$ in
   `JCategoricalFamily.energy` and `negative_entropy_from_moments` (forcing
   `src/cffg/rules.py:298` to pass `cutoff=0.0` so node and edge entropies do not
   disagree on sparse `D06a` beliefs).
2. `src/cffg/experiments/axiom_spatial.py:66` and
   `docs/derivations/D04-gaussian-conjugate-learning.md:63` add a literal
   `1e-8` rank-1 precision ridge (`jnp.asarray(1e-8, prior.mean.dtype)`), which
   sits $12\times$ below `float32` machine epsilon ($\approx 1.19 \times 10^{-7}$).

## Acceptance Criteria

1. Replace `_CATEGORICAL_TERM_CUTOFF = 1e-12` in `src/cffg/efrules.py` (and audit
   `src/cffg/execution/indexed_transition.py`) with exact zero-mass / `NEG`-sentinel
   support masking (`probability > 0` with `log_support` guards, matching
   `JCategoricalFamily.kl` and `_state_negative_entropy`), removing the `cutoff`
   split between node and interior-edge categorical entropies.
2. Verify exact tree `BFE == -log Z` in `float64` when valid supported branches
   carry tail probabilities in $[10^{-20}, 10^{-12}]$, while preserving `0 log 0 = 0`
   on exact `NEG` structural zeros in both `float32` and `float64`.
3. In `src/cffg/experiments/axiom_spatial.py` and
   `docs/derivations/D04-gaussian-conjugate-learning.md` (§D04.3), replace the
   bare `1e-8` precision literal with a `jnp.finfo(dtype)`-derived guard (or an
   explicitly opted-in `float64`-only `VersesTech/axiom` reference-parity parameter
   that refuses silent `float32` underflow) and document the protected invariant.
4. Hostile inputs: test exact `NEG` zeros, vacuous cavities, `float32` vs.
   `float64` deep-tail probabilities, and $100\times$ cardinality / batch scale;
   pass `uv run python tools/dashboard.py --run-suite`.

## Design & Guardrails

- Never introduce replacement literal floors; derive any arithmetic threshold from
  `jnp.finfo(dtype)` and comment which invariant it protects.
- Change-path row: **Runtime numerical or status invariant**
  (`docs/architecture/README.md`, `src/cffg/efrules.py`, `src/cffg/rules.py`,
  `src/cffg/execution/indexed_transition.py`, `src/cffg/experiments/axiom_spatial.py`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`
  (including `Colony` sparse `indexed_transition`), and `single-instance/vmap`;
  `current/legacy checkpoint` is `N/A`.
