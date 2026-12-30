---
id: cwp-7sud
status: open
deps: [cff-7i74]
links: []
created: 2026-12-23T20:50:50Z
type: feature
priority: 3
assignee: coopwilliams
tags: [time, wave2, parked]
---
# Infer unobserved option endings without turning a probability into an event

## Why / Capability

A probabilistic end changes beliefs about elapsed time and regime even when
nobody observed whether the option finished.

## Acceptance Criteria

- Derive a normalized joint recursion over regime, fast state, option and
  elapsed age. Integrate over both continuations and endings, including
  survival evidence, action dependence and censoring. Derive the entropy
  correction before admitting the rule.
- Compare posterior, event responsibilities, pending and finalized transition
  statistics and ledger term by term with exhaustive histories for observed,
  unobserved and partly observed gates. Recover hard gates at zero and one. A
  soft posterior alone cannot issue a real actuator command.
- Show a later reading changing the most likely end time. Preserve mixture
  correlations through restart and failed updates. Test hazards changing with
  age, all missing, contradictory support, vacuity, f32/f64 and 10–100×
  durations. State the memory bound and any explicit projection.

## Design & Guardrails

- Pre-code check: before coding, record in `tk` the smallest extension to
  existing IR/Arena/Engine primitives that passes the oracle and what existing
  code gets unified or deleted (`none` allowed with evidence).
- New factor or rule family and Learnable or checkpoint feature. Extend Engine
  and scheduled RollingAgent. Compare fixed periods with frozen D16 Hierarchy.
  Check host/JIT, flooding/scheduled, single/vmap for the rule and
  current/legacy replay. Single/vmap N/A for the host coordinator.
- External stop policy and task-specific termination predicates stay
  downstream.

## Notes

**2026-12-23T20:52:12Z**

Why split interruption? A censored dwell, an observed end and a hidden hazard have distinct likelihoods. See Johnson & Willsky §2.2 (https://jmlr.org/papers/v14/johnson13a.html) and Daniel et al. Eq. 1 (https://www.ias.tu-darmstadt.de/uploads/Site/EditPublication/Daniel2016ECML.pdf). High confidence in that distinction. The D16 extension remains to derive.
