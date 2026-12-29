---
id: cdr-9z9j
status: open
deps: [cdr-d5zu, cff-94mg]
links: [cdr-091t]
created: 2026-12-17T19:57:30Z
type: feature
priority: 3
assignee: coopwilliams
tags: [derivation, hybrid, recurrence, vmp, parked]
---
# Solve two-slope destination-softmax transitions via 11-term Gaussian softplus VMP

## User Story

As a navigation or regime-switching modeler tracking 32+ fine-grained destination or maneuver labels whose continuous state dependence shares two directional responses (such as turn vs. straight), I want strong state uncertainty not to erase plausible switching modes by $200\times$, so my filter keeps live turn hypotheses and reports faithful free energy and state precision.

## Why / Capability

`D18` (`docs/derivations/D18-destination-softmax-recurrence.md`) parked destination-softmax VMP because Böhning's quadratic bound blew up as $K/4$ under label splitting while shifted Jensen crushed strong-drive source probability by $210\times$ (`0.070501 -> 0.000335`, node FE `+1.887914` vs. `-0.822580`, Gaussian precision `8.000000` vs. `1.556806` at $a = 4$). Grouping equal slope rows per source reduces any $K$-label, two-slope log-normalizer over $x \in \mathbb{R}^d$ to one affine term plus a 1D Gaussian softplus $\mathbb{E}\log(1 + e^T)$, where `cdr-d5zu`'s 11-term primitive (`arXiv:2611.32270v3`) recovers source mass, node energy, and Price-identity Gaussian precision to $< 10^{-10}$ nat.

## Acceptance Criteria

1. Extend `docs/derivations/D18-destination-softmax-recurrence.md` and register a two-slope destination-softmax VMP factor/rule admitting arbitrary label count $K \ge 2$ and state dimension $d \ge 1$ whenever each source's destination slope rows partition into $\le 2$ distinct slope vectors (retaining shipped `D08`/`D09` `recurrence_link` semantics unchanged and failing closed on $\ge 3$ distinct slopes with a diagnostic pointing to `recurrence_link` or `cdr-091t`).
2. Group equal slopes strictly inside the log-normalizer while retaining all $K$ individual destination offsets and full destination entropy $H(s)$ in the ledger (preserving exact invariance under $n$-fold label splitting). Couple categorical updates with a globalized, undamped-residual-checked (`cff-94mg`) nonlinear Gaussian drive solve using $\partial_\mu B$ and Price curvature $\partial_\mu^2 B = 2\partial_v B$ (with direct deterministic evaluation at $v = 0$, and separate two-sided error-interval tracking without perturbing optimized derivatives when a one-sided VFE bracket is requested).
3. Reproduce `D18.6` (`logits +-4Z` vs. flat source, $Z \sim \mathcal{N}(0, 1)$: driven mass `0.070501`, node energy `-0.822580` nats, precision `1.556806`) across $a \in \{0.1, 1.0, 4.0\}$ and $K = 32, d = 16$ replicated labels against quadrature, verifying VFE stationarity at message fixed points.
4. Hostile inputs: exercise exact-zero (`NEG`) source/destination cavities (excluded from $s$ while staying inside the conditional softmax denominator), single-slope degenerate sources ($v = 0$), vacuous or improper Gaussian cavities, `float32`/`float64` curvature guards ($\le \delta\sqrt{2/(\pi v)}$), and $K = 128, d = 64$ scale.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- Change-path rows: **New factor or rule family** and **Runtime numerical or status invariant** (`src/cffg/kernels/registry.py`, `src/cffg/vm/ledger_terms.py`, `docs/derivations/D18-destination-softmax-recurrence.md`, `docs/CAPABILITIES.md`, `docs/LIMITATIONS.md`).
- Duplicated execution surfaces: verify `host/JIT`, `flooding/scheduled`, `single-instance/vmap` (`Colony`), and `current/legacy checkpoint` `.cffgz` serialization.

