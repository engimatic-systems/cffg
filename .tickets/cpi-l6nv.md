---
id: cpi-l6nv
status: open
deps: [cff-ghmd]
links: []
created: 2026-12-09T23:32:53Z
type: task
priority: 2
assignee: coopwilliams
tags: [reduce-limitations]
---
# Couple parent beliefs in the additive-logit variational update

## Why / Capability

In `additive_logit` (`docs/DERIVATIONS.md` D19), the static Hölder lower bound decouples the log-normalizer across parents with fixed weights, so clamping or observing a child variable leaves its parents conditionally independent through that factor (zero inter-parent explaining away). Introducing a belief-dependent local variational bound (such as an adaptive shifted-Jensen, Bouchard, or Pólya–Gamma tilt updated around the current parent beliefs) unlocks genuine explaining away among competing discrete causes when their shared effect is observed, without materializing exponential joint parent tables.

## Acceptance Criteria

1. Derives (in `docs/DERIVATIONS.md` and code docstrings) and implements a belief-dependent local variational bound for `additive_logit` used consistently by both its parent/child message updates and `ledger.make_belief_energy` (true variational free-energy consistency: message fixed points correspond to stationary points of the reported local objective).
2. Demonstrates genuine parent-to-parent explaining away under an observed child (confirming a high-weight cause suppresses competing causes, and disconfirming one boosts alternatives) and quantifies marginal and log-evidence improvement over the static Hölder bound against exact joint enumeration on small multi-parent models.
3. Passes the numerical robustness contract across arbitrary parent counts (`2` to `16+` parents) and asymmetric parent/child cardinalities: exact-zero (`NEG`) sparse support, vacuous incoming messages, `float32` precision with dtype-scaled guards, and globalized/damped inner tilt updates if iterative.

## Design & Guardrails

- Must handle general `(K_out, K_1, ..., K_P)` cardinalities and `P >= 2` parents uniformly through the registered `FactorKernel` contract—do not restrict to binary variables or `P == 2` special cases, and preserve `ArenaTables` dynamic-operand compatibility (`with jax.no_tracing():` across rewires and `reserve=True` growth).
- Update `docs/LIMITATIONS.md` and `README.md` to reflect the coupled approximation in place of the current clamped-child independence caveat.
- Architecture change-path row: **New factor or rule family** (`src/cffg/multiparent_discrete.py`, `src/cffg/ledger_terms.py`, `tests/test_multiparent_discrete.py`, `docs/DERIVATIONS.md`, `docs/LIMITATIONS.md`, `README.md`).
- Duplicated execution surfaces: `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` (`Colony`) must agree; `current/legacy checkpoint` is `N/A` while parameter blob layouts remain unchanged.
