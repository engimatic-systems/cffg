---
id: cff-zqn3
status: open
deps: [cff-qv2d, cff-d8li]
links: [cff-kul2]
created: 2027-01-02T07:11:29Z
type: feature
priority: 1
assignee: coopwilliams
tags: [wave25, switching, hybrid, learning]
---
# Compose Engine-native recurrent switching and causal PG/MNIW learning, retiring RegimeFilter filtering

## Why / Capability

- **User story:** On the solar rover, two independently authored switching subsystems (e.g., wheel traction and thermal load) share an uncertain continuous state and must learn their switching boundaries online as observations arrive; similarly, a wind-turbine health monitor combines blade-vibration and gearbox-bearing switching models over a shared shaft-load estimate so evidence on one sensor updates both regime posteriors and transition learners once.
- **Approach & North Star:** Wire `cff-qv2d`'s scan-batched `(z, x)` hybrid regions into `Engine`, `Learnables`, and `cff-d8li`'s composable `CarrySpec` with exactly-once causal Polya-Gamma/MNIW updates, retiring `RegimeFilter`'s duplicated filtering/pooling loop at parity—advancing North Star unified Engine execution and subtraction of host-side inference loops.
- **Before vs. after:** Today `D9` composes ordinary `recurrence_link` factors, but `Engine` lacks joint `(z, x)` boundary exchange and online causal recurrent rolling (`L8`), while `RegimeFilter` (`src/cffg/agents/regime_filter.py`) maintains a separate host-side IMM filtering/pooling loop. Afterward, composed recurrent switching components exchange joint `(z, x)` beliefs and learn causally inside `Engine` + thin `RollingAgent`, and `RegimeFilter`'s filter/pool loop is deleted (keeping `RegimeFilter.propose` only until `cff-fqqd`).
- **Not included yet:** Preventive shared-$u_0$ planning and deleting `RegimeFilter.propose` + `_GaussianWindows` (`cff-fqqd`), and retroactive late-evidence credit retraction (`cwp-9w2u`, parked `P3`).

## Acceptance Criteria

- **Witness W1 (Joint `(z, x)` hybrid cut — `D11 §5`):** With zero logits, observed destination, identical singleton inputs, and unchanged pair counts, swapping source means (`+2/-2` vs. `-2/+2`) reverses the recurrence slope increments (`±½`), proving the boundary carries joint `(z, x)` ownership rather than an `x`-only cut.
- **Witness W2 (Two-component Engine composition — revived `cff-kul2`):** Compose two independently authored recurrent switching components coupled via an uncertain continuous state `x`—first via `Engine` without `RollingAgent`, then via thin `RollingAgent`, alongside a **disconnected control**—proving informative evidence crosses strictly once and changes the second component's posterior, transition credit, and an **existing pre-Phase-B decision readout** against tiny-path quadrature within **predeclared tolerances** (with `approximate=True` disclosed).
- **Causal PG/MNIW learning & `RegimeFilter` filter retirement:** Enforce strictly causal once-only updates (predictions/forecasts earn zero learning credit; solver retries never double-count), retire `RegimeFilter`'s filtering/pooling loop cleanly at parity with existing Wave 1–2 tests (`cff-ic9i`, `cwp-f4cu`, `cwp-vsda`), and verify bundle/checkpoint round-trips.
- Numerical robustness: check zero-probability regimes (sparse support), valid signed/vacuous cavities vs. truly improper active states (loud `DIVERGED`), `float32` and `float64` agreement, `10×` horizon/component scale (re-verifying `cff-qv2d`'s `<10s/shape` compile ceiling), falsifiable loop status, and active-dimension invariance under padded plates.

## Design & Guardrails

- **Pre-code design check:** Record in `tk` the exact `RegimeFilter` filtering/pooling lines deleted (`src/cffg/agents/regime_filter.py`) and how `Engine` + `CarrySpec` absorb them with net negative or minimal LOC delta.
- **Architecture change-path row:** `Derived component coordinate` and `Learnable or checkpoint feature` (`docs/architecture/README.md`). Check all four duplicated surfaces: host vs. JIT, flooding vs. scheduled, `Engine` vs. `Colony`, and current vs. legacy checkpoints.
- Update `docs/LIMITATIONS.md` (`L8`) and `docs/CAPABILITIES.md` in the delivering commit; keep `src/cffg/` domain-agnostic.
