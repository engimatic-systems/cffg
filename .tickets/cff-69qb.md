---
id: cff-69qb
status: open
deps: [cff-el72]
links: [cap-wy3h]
created: 2027-01-02T07:11:29Z
type: task
priority: 3
assignee: coopwilliams
tags: [wave25, separator, hybrid, research, parked]
---
# Research budgeted selective hypothesis retention for over-budget discrete-Gaussian separators

## Why / Capability

- **User story:** On a large NetHack floor or rover mission where a continuous bridge couples many discrete switches beyond `cff-el72`'s exact junction-tree budget, an agent may eventually need to keep only the top-$M$ discrete hypotheses rather than collapsing all modes to one Gaussian; similarly, in multi-target radar tracking, dense cross-sensor coupling can exceed exact clique budgets while a single unimodal Kalman collapse loses distinct track identities.
- **Approach & North Star:** Parked research gate investigating whether selective hypothesis retention over over-budget discrete-Gaussian separators can deliver certified decision-loss bounds without breaking North Star objective honesty (`D23 §1` forward-KL non-additivity across future observations).
- **Before vs. after:** After `cff-el72`, graphs exceeding exact junction-tree budget refuse loudly (`BUDGET_EXHAUSTED`, naming the bottleneck clique/bridge) so callers either simplify the bridge or opt into declared approximate BP. Reopening this ticket requires downstream FGBench evidence showing real decision-loss benefit that justifies a bounded approximate retention mode.
- **Not included yet:** Any production `src/cffg/` implementation or rolling multi-history bank (`cap-wy3h` / `cap-zgem` track rolling history retention separately).

## Acceptance Criteria

- Remain parked (`P3`) until an FGBench milestone exhibits a concrete over-budget discrete-Gaussian separator where exact `cff-el72` refuses and declared BP suffers a replicated, statistically significant decision-loss failure at matched compute.
- Before authorizing any implementation ticket, derive a falsifiable discarded-mass certificate (accounting for `D23 §1` non-additivity under future readings where discarded hypotheses can become posterior-dominant) and define explicit `approximate=True` / `evidence_bound` semantics distinct from exact `condition_discrete`.
- Numerical robustness (at research-gate evaluation): test sparse/zero support, near-tied hypotheses that flip under a later observation, `float32` and `float64`, and `10×` hypothesis count to prove any proposed certificate cannot report false tightness.

## Design & Guardrails

- **Pre-code design check:** Research gate only — zero production code in `src/cffg/` until FGBench evidence and a mathematical certificate are reviewed and approved by Cooper.
- **Architecture change-path row:** `N/A` (parked research gate; distinct from `cap-wy3h` rolling history retention and `cff-el72` exact factored conditioning).
- Never allow silent fallback from exact `condition_discrete` to approximate hypothesis pruning.
