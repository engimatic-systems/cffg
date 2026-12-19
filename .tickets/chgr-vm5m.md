---
id: chgr-vm5m
status: open
deps: []
links: []
created: 2026-12-13T04:35:46Z
type: task
priority: 3
assignee: coopwilliams
parent: chgr-tnds
tags: [research, hybrid, ep, free-energy]
---
# Research cavity-tilted mixture updates for different informative subspaces

## Why / Capability

Research for audit 3.1. One action constrains position and another constrains
velocity. Their backward likelihoods have equal rank but no common informed
line. Can an expectation propagation update preserve both alternatives in
a larger graph without inventing certainty or corrupting the objective?

## Acceptance Criteria

1. Derive the tilted moments and component masses using a proper incoming
   state cavity. Compare moment matching followed by cavity division against
   quadrature or enumeration on switching-axis and branching graphs.
   Include rotated directions, correlated cavities and multimodal targets.
2. Derive a consistent energy with site scales, counting corrections and
   fixed-point conditions. Check it independently. Compare the resulting
   beliefs, action decisions and energy with exact references and the
   shared-range rule where it applies. State which comparisons are exact.
3. Exhibit a posterior broader than its cavity. Distinguish negative site
   precision from improper combined beliefs. Evaluate damping or safeguarded
   updates and report any bias from projection. Never silently clip a site.
4. Cover vacuous, singular and invalid cavities, exact log zeros, coincident
   components, float32/64 and 10× state or selector dimensions. Specify
   dtype-relative guards, gauge handling and globalization. Distinguish
   convergence, exhaustion, unsupported input and numerical divergence.
   Nonfinite FE or residuals must fail.
5. Record a go/no-go decision with a reproducible comparison, failure cases,
   computational cost and a plain-language account of the supported domain.
   Keep production changes contingent on a separately reviewed proposal.

## Design & Guardrails

- `docs/architecture/README.md` **New factor or rule family** and **Runtime numerical
  or status invariant**. Start at `docs/derivations/D03-gaussian-mixtures.md`, `mixg.py`, the Gaussian
  ledger and tests/test_mixg.py. Treat cff-ulbz as historical research.
- A local cavity update and long-horizon action search answer different
  questions. Host reference study only. Production host/JIT parity,
  flooding/scheduled, single/vmap and checkpoint formats are N/A here.
