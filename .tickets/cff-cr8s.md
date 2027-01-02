---
id: cff-cr8s
status: closed
deps: []
links: []
created: 2026-12-12T04:25:24Z
type: task
priority: 3
assignee: coopwilliams
parent: cff-21ta
tags: [benchmark, glucose]
---
# Extend simglucose benchmark to 8-hour adult and adolescent unannounced-meal protocol

## Why / Capability

`tools/benchmarks/glucose.py` currently evaluates only a 10-adult, 24-hour, three-meal reference scenario without critical-episode accounting. Cooper's target comparison protocol evaluates unannounced-meal basal-only control across both adults and adolescents over 8-virtual-hour episodes with strict critical-episode and severe-excursion tracking. Extending the benchmark harness cleanly first lets controller development (`cff-t2g3`) iterate against a deterministic, reproducible evaluation contract without altering the existing 24-hour reference baseline.

## Acceptance Criteria

1. Adds a separately named 8-hour comparison protocol in `tools/benchmarks/glucose.py` covering `adult#001..010` and `adolescent#001..010` with explicitly recorded start times, meal schedules/gram amounts, and simulator seeds, while leaving the existing 10-adult 24-hour reference benchmark and its tests intact.
2. Presents only noisy CGM sensor readings to evaluated controllers (zero meal notifications, meal sizes, or future meal schedules) and enforces **strictly basal-only insulin control** (any nonzero bolus command is rejected or masked and verified zero across all scored steps).
3. Tracks critical episodes from `simglucose`'s native termination rule (`step.done` with interval-average simulated blood glucose `step.info["bg"] < 10` or `> 600 mg/dL`), recording the first terminating step, direction, and glucose value while keeping every started episode in the denominator.
4. Reports simulated blood-glucose Time in Range (`70–180 mg/dL`), Time Below/Above Range, critical-episode counts, and stricter excursion counts (`< 54` or `> 250 mg/dL` sample and episode counts) broken down per episode, patient, cohort, and combined aggregate.
5. Focused deterministic tests in `tests/test_glucose.py` verify repeatability from fixed seeds, strict bolus prohibition, and both low (`< 10 mg/dL`) and high (`> 600 mg/dL`) native critical-episode boundaries.

## Design & Guardrails

- Remain parked. When authorized, require the four-tool comparison in
  cff-21ta before scoring any experiment. Keep rivals outside the wheel.

- Keep the 24-hour reference protocol and 8-hour comparison protocol distinct in code and reports so results from different cohorts or durations are never conflated.
- Architecture change-path row: isolated benchmark harness extension (`tools/benchmarks/glucose.py`, `tools/benchmarks/glucose_scoring.py`, `tests/test_glucose.py`); no core IR, compiler, or inference VM changes.
- Duplicated execution surfaces (`host/JIT`, `flooding/scheduled`, `single-instance/vmap`, `current/legacy checkpoint`): all `N/A` for this simulator harness task.

## Notes

**2026-12-30T06:40:00Z**

Relocated out of CFFG per Cooper's Single-Domain Red Flag rule (`cwp-4tox`) to FGBench `FGB-vu0t` (`P3`, parked benchmark protocol).
