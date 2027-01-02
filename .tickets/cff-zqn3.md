---
id: cff-zqn3
status: closed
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

## Notes

**2027-01-02T11:24:20Z**

Pre-code design check. North Star and architecture rows Derived component coordinate, Learnable or checkpoint feature. Remove agents/regime_filter.py:209–291 (filter and _stage), move 59–72 evidence normalization to its VM owner. Keep only proposal and legacy lifecycle/validation through cff-fqqd. Use one explicitly selected Engine EC coordinate on recurrence_link plus the associated switched affine star. Compile from scoped equality classes. Keep unselected D9 intact. Use shape-batched D12, ordinary exterior kernels, full-tilt cavity division, and one entropy ledger. A JOINT CarrySpec with a switched Gaussian prior owns the conditional bank and its categorical mass. No extra solver in RollingAgent. Reuse Learnables pooling and rollback across current/legacy checkpoints, host/JIT, scheduled/flooding and Engine/Colony. Reject ambiguous cuts. Prefer this to duplicating a whole-model solver or running an Engine per recurrent label.

Research handoff (high confidence from source and independent quadrature). How do we retain conditional credit? D11 §5, D12 §3 and kernels/hybrid_chain.py call for source-first joint moments per pair, exposure-conditioned PG, destination-conditional centered MNIW. Legacy test_regime_learning.py:226–257 needs float64 host scatter even when learned log weights use device float32. Keep inactive slots, exact log zeros, signed/vacuous cavities and explicit failure on improper tilts. Check both dtypes, padding and 10× cold scale.

Predeclared W2. x ~ N(0,1), P(i=0) .6/.55, source logit lines (.2x−.1,−.1x+.1) and (.25x+.2,−.15x−.1). y=x+(-1)^j b+N(0,.25), b=.1/.8. Readings y+N(0,.25) at ±1.5 and 0. Independent 96-point logistic quadrature gives B destination-zero .87227/.14250 vs .51624 disconnected and .93830/.06930 if A counted twice. Require absolute error ≤.005 probability, ≤.01 B pair moments and natural increments, exact decode for .9/.1 action child. W1 slopes ±.5 with fixed counts. Check command, feedback, retry, missing evidence and replay.

**2027-01-02T11:35:52Z**

Scale probe before integration sign-off. 10 replicated 10-link chains with shared coefficients and opposite terminal readings compile in 1.81 s (f32) but expose a stalled max-residual line search, residual 0.07051 on one terminal label in f32 and f64. Keep the original FE, incidence and auxiliary tests. Test a nonmonotone reference across one message transit time, retaining strict backtracking against a decreasing envelope and the existing rejection witness. A compile pass alone does not qualify the scale case.

**2027-01-02T12:13:56Z**

Delivered joint recurrence, PG/MNIW credit and rolling replay on c99e523f. W1 reverses slopes ±0.5 at the same pair counts. W2 matches independent 16-path Hermite integration in the connected and disconnected models, including regression and gate increments. Forecast-only components and retries get zero new learning. Added directional predictive readouts with withheld outputs, exact-zero face reopening, two simultaneous applied inputs, signed cavities, owner tying, padded plates and Colony parity. Default D9 is intact. The joint path is approximate, without a global evidence bound.

Subtraction/modularity — retired the legacy filter and pooling loop. Conditional filtering uses VM member dispatch, shared centered moments, Learnables and existing checkpoints. Custom Engine.run methods retain their per-member checks. Remaining RegimeFilter proposal and window admission belong to cff-fqqd. Added +955/−226 net +729 src/cffg lines, no bulk moves, 84,639 tracked (79,152 Python).

Validation — all 12 cold compiles and solves passed in fresh JAX processes. XLA 0.571–0.764 s kernel, 1.586–1.721 s Engine including ten parallel 80-link chains, equal H=8/32 StableHLO counts at fixed width. See notes/benchmarks/schedules-and-colony.md §10. First dashboard caught a missing compiler export and bypass of custom run on rollback. Fixed both, reused lowerings across independent trials and preserved coverage. Full uv run python tools/dashboard.py --run-suite passed 4,681 with 3 skips in 565.535 s. Documentation, graph and diff checks passed.

**2027-01-02T13:07:06Z**

Review pre-code check at 6881b9ed. Same Derived component coordinate and Runtime numerical or status invariant paths. Test point constraints placed on every equivalent wire of a marked selector, including interior, DATA and absorbed ports, against one physical conditional law. Use the ordinary opposing incidence for the projected cavity so equality, clamps and DELTA have one owner. Preserve simultaneous signed Gaussian quotients, sparse support, f32/f64 and plate locality. If a region is improper its public numeric statistics must be shape-correct NaNs, without corrupting structural boolean masks or healthy neighbors. Recheck host vs JIT, mixed vs flood, Engine vs Colony and checkpoint regressions, then rerun cold compile and full validation before stacking #426.

**2027-01-02T13:23:18Z**

I reproduced both failures on `6881b9ed` and addressed them in two commits.

1. `cfedc539` reads the opposing categorical message at the boundary. This includes the equality tree’s clamp or DELTA at any sibling. The new test checks 16 placements across two classes including an extra equality fork and a DATA tap. Each copy matches its analytic FE, label marginals, pair law and Gaussian moments. I tested using opposing Gaussian messages too. Under flooding an unobserved peer then saw an improper prior on the first sweep. Gaussian equalities therefore retain direct addition of exterior natural parameters. They do not admit categorical hardening.
2. `eac2f4ab` masks failed pair, PG, Gaussian and predictive statistics with shape- and dtype-preserving NaNs. Literal support comes from the categorical cavities when the solver fails before a valid iterate. The test mutates a single motion precision in a sparse two-region graph and checks that every healthy field stays unchanged.

104 focused tests and the full dashboard passed (4,683 passed, 3 skipped, 590.213 s). All six fresh Engine compiles took 1.589–1.706 s, with equal StableHLO counts for H=8 and H=32 within each precision.

Updated core totals vs b5e14317, +961/−226 net +735 with no file moves. The same compiler and VM paths own the fix. Host, JIT, schedule, plate, Colony and checkpoint checks passed. No separate executor. Rebase #426 after review.
