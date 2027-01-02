---
id: cpi-l6nv
status: closed
deps: [cff-ghmd]
links: [cwp-7fyc]
created: 2026-12-09T23:32:53Z
type: task
priority: 2
assignee: coopwilliams
tags: [reduce-limitations]
---
# Couple parent beliefs in the additive-logit variational update

## Why / Capability

In `additive_logit` (`docs/derivations/D19-multiparent-categorical.md`), the static Hölder lower bound decouples the log-normalizer across parents with fixed weights, so clamping or observing a child variable leaves its parents conditionally independent through that factor (zero inter-parent explaining away). Introducing a belief-dependent local variational bound (such as an adaptive shifted-Jensen, Bouchard, or Pólya–Gamma tilt updated around the current parent beliefs) unlocks genuine explaining away among competing discrete causes when their shared effect is observed, without materializing exponential joint parent tables.

## Acceptance Criteria

1. Derives (in `docs/derivations/D19-multiparent-categorical.md` and code docstrings) and implements a belief-dependent local variational bound for `additive_logit` used consistently by both its parent/child message updates and `ledger.make_belief_energy` (true variational free-energy consistency: message fixed points correspond to stationary points of the reported local objective).
2. Demonstrates genuine parent-to-parent explaining away under an observed child (confirming a high-weight cause suppresses competing causes, and disconfirming one boosts alternatives), quantifying marginal and log-evidence improvement over the static Hölder bound against exact joint enumeration on small asymmetric multi-parent models and against the 16-fault (`prior = 0.1`, alarm $\sigma(2k - 4)$) 17-coefficient count-polynomial control $\prod_i ((1 - p_i) + p_i z)$ (`16.44% -> 13.68%` confirmed / `16.99%` ruled out vs. static D19 Hölder flat `12.50%`).
3. Passes the numerical robustness contract across arbitrary parent counts (`2` to `16+` parents) and asymmetric parent/child cardinalities: exact-zero (`NEG`) sparse support, vacuous incoming messages, `float32` precision with dtype-scaled guards, and globalized/damped inner tilt updates if iterative.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Must handle general `(K_out, K_1, ..., K_P)` cardinalities, unequal real parent weights, and `P >= 2` parents uniformly through the registered `FactorKernel` contract—do not restrict to binary variables, `P == 2` special cases, or a symmetric binary count-polynomial convolution shortcut (which serves strictly as an exact reference control for equal-slope count effects; likewise, the Gaussian Propeller bound in `cdr-091t` relies on Gaussian partition geometry and does not supply a discrete-parent `D19` bound). Preserve `ArenaTables` dynamic-operand compatibility (`with jax.no_tracing():` across rewires and `reserve=True` growth).
- Architecture change-path row: **New factor or rule family** (`src/cffg/kernels/multiparent_discrete.py`, `src/cffg/vm/ledger_terms.py`, `tests/test_multiparent_discrete.py`, `docs/derivations/D19-multiparent-categorical.md`).
- Duplicated execution surfaces: `host/JIT`, `flooding/scheduled`, and `single-instance/vmap` (`Colony`) must agree; `current/legacy checkpoint` is `N/A` while parameter blob layouts remain unchanged.

## Notes

**2026-12-30T23:43:53Z**

Pre-code design check — New factor or rule family. Replace the fixed Hölder surrogate in the registered additive_logit mode with a conditional product over parents given each child, and optimize a shifted Jensen bound using a normalized log tilt. Reuse the existing packed bias/weights, dynamic ArenaTables, ExecutionDelta, mixed schedule and Bethe edge corrections. Give the mode a variational joint readout and expose its actual local upper bound. Compare gradients and stationary beliefs, actual physical point assignments and signed FE against independent enumeration and a 17-coefficient reference confined to tests. Host/JIT, flood and scheduled, single and permuted Colony, rewiring and reserved growth. Sparse and vacuous inputs, 2–16+ unequal parents, 64 outcomes, both dtypes, gauge-normalized backtracking and explicit budget/divergence. Existing data layout unchanged. No extra IR parameter, stored optimizer state or checkpoint migration.

**2026-12-30T23:43:53Z**

Side research — How to couple discrete causes and keep a reviewable upper bound? Conditional shifted Jensen reduces each child solve to log E_d[exp(2Σu)/p(y|x)] with q_i=d_i exp(u_i). Excluding one parent gives an exact coordinate minimizer, and a parallel 1/(2P) step is safe by Hölder. Independent SciPy probes on the stated alarm produced 16.7356%, 13.9917%, 17.1544%. Static BP gain does not apply to this response. Alternative VMP curvature and bounded partition approaches were considered. Source: local derivation and two independent numerical checks, kernels/multiparent_discrete.py, vm/{ledger,schedule,outer_certificate}.py. High confidence in local inequality, implementation and derivative checks to follow.

**2026-12-31T00:03:39Z**

Fitted parent tilts now respond to evidence about competing causes. D19 derives the stationary bound and descent step, compares asymmetric enumeration and a 17-coefficient count control, and separates conditional responses from within-condition correlations. In the sixteen-parent control the competing marginal changes from 16.74% to 13.99% or 17.15%, against 16.44%, 13.68% and 16.99% exactly. The previous bound stayed at 12.50%.

Kernels replace the static product potential in the BP update and node ledger with a single fit, retaining the old lower bound only as the initial iterate. Compiler and VM reuse the registered binding, execution diagnostics, schedule and dynamic operand tables. Only an explicit full joint readout expands the Cartesian belief. Sensing projects pairs directly, and assignment scoring uses physical logits.

Against `wave2/20-cwp-dd3u`, `src/cffg/` has +290 / −64 lines (net +226). No file moves. Core totals 61273 nonblank, non-comment Python lines excluding Studio, within the 75,000-line limit through 2C.

New factor or rule family. Covered host/JIT, flood and mixed schedules, standalone and permuted Colony, padded growth, mutable params, graphs with cycles and implicit derivatives. No model layout or mutable solver state added. Kernel version records a new numerical contract. The local bound is explicit on the ledger. No global loopy evidence claim.

Validation — `uv run pytest tests/test_logit_bound.py tests/test_multiparent_discrete.py tests/test_sensing_information.py tests/test_sensing_boundaries.py` passed 52. Targeted compiler, plate, schedule, outer certificate and capacity checks passed. `uv run pytest -m slow tests/test_multiparent_discrete.py` passed both wide cases. `uv run python tools/dashboard.py --run-suite` passed 4,479, skipped 3 in 497.19 s. `uv run python tools/check_docs.py`, `uv run pytest tests/test_hygiene.py tests/test_readme.py`, `tk dep cycle`, `git diff --check`.

Next, cff-dft8 extends P-substitution with a separate predictive objective for the same physical channels.
