---
id: cff-t2g3
status: closed
deps: [cff-x0sv, cff-cr8s]
links: [cff-cz6v]
created: 2026-07-05T23:57:38Z
type: task
priority: 3
assignee: coopwilliams
parent: cff-21ta
tags: [benchmark, glucose]
---
# Build modular continual-learning basal-only CFFG glucose controller

## Why / Capability

Cooper's VERSES-era hand-tuned baseline achieved **67% Time in Range (TIR) with zero critical episodes** on 8-hour unannounced-meal episodes across adults and adolescents using basal-only control. This ticket builds a white-box, continual-learning CFFG basal insulin controller with compositional physiological modules that beats that bar under the `cff-cr8s` comparison protocol.

## Acceptance Criteria

1. Implements a white-box, continual-learning CFFG controller whose model structure lives entirely in serialized `Template`s and `.cffgz` per-patient bundles, with separately inspectable, compositional insulin-response and meal-response modules updated online via declared `Learnables` (no black-box neural action policy).
2. Enforces **strictly basal-only insulin delivery (`bolus == 0`)** and safe basal bounds via a hard post-inference action mask that assigns exact zero probability to forbidden actions—including under sparse/exact-zero factor support—rather than relying on soft goal preferences alone.
3. Clears **> 67% combined TIR and 0 critical episodes** on the preregistered 20-patient (10 adult + 10 adolescent) 8-hour unannounced-meal evaluation set from `cff-cr8s`, separating continual-learning episodes from scored evaluation episodes and reporting per-patient, per-cohort, and aggregate metrics.
4. Survives full 8-hour execution in `float32` and `float64` with truthful runtime status reporting (never scoring non-finite, missing-sensor, `BUDGET_EXHAUSTED`, `DIVERGED`, or `INFEASIBLE` runs as successful episodes), deterministic replay under explicit JAX PRNG keys and `.cffgz` per-patient checkpoint round-trips, and numerical parity between single-patient `Engine`/`RollingAgent` execution and cohort-batched `Colony` execution.
5. Deletes `docs/todo-notes/glucose-cffg-agent.md` in the landing commit.

## Design & Guardrails

- Remain parked. When authorized, require the four-tool comparison in
  cff-21ta before scoring any experiment. Keep rivals outside the wheel.

- **Model family is open:** the physiological model may use discrete factored, hybrid switching, or continuous/nonlinear CFFG factor families as long as insulin-response and meal-response dynamics remain modular, white-box, and continually learned through CFFG inference. If a missing core engine rule is needed, split it into a prerequisite engine ticket rather than special-casing benchmark code.
- Mark multi-episode cohort evaluations `@pytest.mark.slow` while keeping fast deterministic protocol, safety-mask, `float32`, and checkpoint-resume tests in the default suite (`tests/test_glucose.py`).
- Architecture change-path row: consumer integration over **Learnable or checkpoint feature** and **Runtime numerical or status invariant** (`tools/benchmarks/glucose.py`, controller templates/bundles, `tests/test_glucose.py`).
- Duplicated execution surfaces: `single-instance/vmap` (single-patient vs `Colony` cohort parity required) and `current/legacy checkpoint` (`.cffgz` per-patient learning resume required); `host/JIT` and `flooding/scheduled` are `N/A` unless a new core rule is introduced.

## Notes

**2026-07-06T00:06:03Z**

Target baseline (from Cooper, 2026-07-05): VERSES-era hand-tuned experiments achieved 67% TIR on unannounced adults + adolescents, 0 critical episodes, 8-virtual-hour episodes. Current reactive controller (87.6%) is adults-only, 24h, without critical-episode accounting and is not comparable.

**2026-11-28T05:33:27Z**

Pinned `simglucose` 0.2.11 (`a6f6777586c8`) `T1DSimEnv.step` averages simulated model `Gsub` over each 3-minute Dexcom interval and sets `step.done` when interval-average `step.info["bg"]` is strictly `< 10` or `> 600 mg/dL` (exact 10 and 600 do not terminate). Earlier CFFG branch `sim-glucose` (`5427d48`) also tracked `< 54` and `> 250 mg/dL` sample/episode excursions; `cff-cr8s` records both metrics.

**2026-12-30T06:40:00Z**

Relocated out of CFFG per Cooper's Single-Domain Red Flag rule (`cwp-4tox`) to Aelfrice `ael-d60q` (`P3`, parked `wind-up` Scion candidate; pairs with FGBench `FGB-vu0t`). Deleted `docs/todo-notes/glucose-cffg-agent.md`.
