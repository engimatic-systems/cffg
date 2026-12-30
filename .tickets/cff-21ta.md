---
id: cff-21ta
status: closed
deps: [cff-t2g3, cff-cr8s]
links: []
created: 2026-07-05T23:57:38Z
type: epic
priority: 2
assignee: coopwilliams
tags: [benchmark, glucose]
---
# SG: simglucose TIR benchmark (side project)

## Why / Capability

Evaluates white-box, continual-learning CFFG basal insulin control in `simglucose` against Cooper's VERSES-era 8-hour adult-and-adolescent unannounced-meal benchmark (**67% TIR, 0 critical episodes**), alongside the repository's existing 10-adult 24-hour reactive reference harness (`tools/benchmarks/glucose.py`, `tests/test_glucose.py`).

## Acceptance Criteria

1. Both child tickets are complete and closed:
   - `cff-cr8s`: 8-hour adult + adolescent unannounced-meal basal-only benchmark protocol, critical-episode (`< 10` / `> 600 mg/dL`) and excursion (`< 54` / `> 250 mg/dL`) accounting, while preserving the 10-adult 24-hour `ReactiveController` reference suite.
   - `cff-t2g3`: modular continual-learning basal-only CFFG controller achieving **> 67% combined TIR and 0 critical episodes** on the 8-hour comparison protocol.
2. Final closure evidence reports all results in a protocol-matched table (cohorts, episode duration, meal announcement, basal-only action constraint, seeds, TIR, TBR/TAR, critical episodes, and `< 54` / `> 250 mg/dL` excursions) and never compares the 24-hour adults-only `87.6%` reactive baseline directly against the 8-hour adult+adolescent `67%` bar.

## Design & Guardrails

- Remain parked until Cooper reopens this work. Any new simulation study
  requires dedicated CFFG, PPO, hybrid-aif and RxInfer builders and the
  downstream comparison gate. Preserve historical results as context only.

- Architecture change-path row & duplicated execution surfaces: tracked in child tickets `cff-cr8s` (harness) and `cff-t2g3` (`single-instance/vmap` `Colony` parity and `.cffgz` checkpoint resume); `N/A` at the epic tracking level.

## Notes

**2026-07-05T23:57:38Z**

24-hour 10-adult reference harness and `ReactiveController` (87.6% cohort TIR, 1.7% TBR) landed and green in `tests/test_glucose.py`; epic remains open for `cff-cr8s` -> `cff-t2g3`.

**2026-12-30T06:40:00Z**

Relocated out of CFFG per Cooper's Single-Domain Red Flag rule (`cwp-4tox`): 8-hour benchmark protocol moved to FGBench `FGB-vu0t` (`P3`, parked) and modular basal-only controller Scion candidate moved to Aelfrice `ael-d60q` (`P3`, parked). Deleted `docs/todo-notes/glucose-cffg-agent.md`.
