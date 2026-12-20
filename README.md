# CFFG — Constrained Forney-Style Factor Graphs & Active Inference in JAX

**CFFG** builds, compiles, and runs **Constrained Forney-style Factor Graphs (CFFGs)** and **Lagrangian Active Inference (LAIF)** agents in JAX, following [Koudahl et al., Part I](notes/cffg-pt-1.pdf) and [van de Laar et al., Part II](notes/cffg-pt-2.pdf). State estimation, epistemic curiosity, multi-step planning, hard combinatorial constraints, and continual parameter learning all run on one unified Bethe / Generalised Free Energy objective.

Use CFFG when you want an explicit, auditable world model built from composable factors—not a black-box probabilistic programming tracer or a raw-pixel neural network. Requires **Python 3.12+**.

![Two-step GFE active-inference rollout rendered by cffg.viz](docs/assets/gfe-rollout.svg)

---

## Install (via `uv`)

From an experiment folder next to a local `cffg` checkout:

```sh
mkdir my-cffg-experiment
cd my-cffg-experiment
uv init --python 3.12
uv add --editable ../cffg
uv run python -c 'import cffg; print(cffg.Engine, len(cffg.__all__))'
```

JAX defaults to `float32`. When you need 64-bit precision, set `JAX_ENABLE_X64=1` before Python imports JAX (`JAX_ENABLE_X64=1 uv run python experiment.py`).

---

## 60-Second Quickstart

Declare a `Template`, compile it once into a static `Engine`, bind observations onto a `State`, verify convergence, and read back posteriors and free energy. Ordinary iterative runs check an undamped sweep at the returned state even with `damp` close to one.

<!-- executable-quickstart:start -->
```python
from cffg import Engine, build_gridworld, compile_template

template, arrays = build_gridworld(past=1, steps=1, k=2, acc=1.0)
engine = Engine(compile_template(template, arrays=arrays))
state = engine.bind_data(engine.init_state(), {"act1": 1, "obs1": 0})

result = engine.run(state, 20, tol=1e-6)
state = result.require_converged()

posterior = engine.marginals(state)["zm1"]
energy = engine.bfe(state)
print(posterior, energy, engine.objective_contract)
```
<!-- executable-quickstart:end -->

`Engine.plan(state, action_edges=["a0"])` selects chain planning or ordinary inference and reports the solver and evidence bound. `Engine.plan_hybrid` reads the latest `Learnables.write` points, Gaussian `DATA` and normalized BFE preferences. `Engine.run` propagates shared partial directions through switching dynamics. The [D3 comparison](docs/derivations/D03-gaussian-mixtures.md) separates action error from energy error.

Call `result.require_converged()` before acting. If a linear mixture discards information at stationarity, the result reports `RunStatus.UNSUPPORTED` and identifies the factor and backward phase in `result.failure`.

Rolling selector chains plan from live parameters each tick. Inspect `decision.planner` and `decision.objective` before comparing scores. Use `planner="bp"` to open an older hybrid checkpoint.

Run `uv run python examples/rolling_interval.py /tmp/bounded` for two control windows with a box goal, actuator limits, range evidence and a learned sensor. Import the saved plan into Studio with `{"forecast":[0.4,1.0]}` to inspect the same initial decision.

For a full loop including `.cffgz` bundling, a receding-horizon `RollingAgent`, and checkpoint/restore, run `uv run python examples/discrete_agent.py`. A live agent can rewind changing transitions to a saved tick when the reset prior and hazard match. Carry coupled discrete blocks in one `JOINT` variable or declare `MEAN_FIELD` explicitly in both windows.

---

## What Can You Build?

| Domain | Entry Points | Free-Energy / Inference Mode | Runnable Example | Guide |
|---|---|---|---|---|
| **Graph IR, Plates & Edits** | `cffg.core.Template`, `PlateSpec`, `fan_out`, `lint` | Pure-Python graph IR & `.cffgz` serialization | [discrete_agent.py](examples/discrete_agent.py) | [01 · Mental Model](docs/guides/01-mental-model.md) |
| **Discrete POMDPs & LAIF** | `build_rollout`, `build_tmaze`, `RollingAgent`, `cffg.goals`, `Hierarchy` | Exact on trees; Part II Fig. 5 GFE (`P_SUBSTITUTION`, `mu3`, `epistemic_b`) | [discrete_rollout.py](examples/discrete_rollout.py) | [02 · Discrete AIF](docs/guides/02-discrete-aif.md) |
| **Linear-Gaussian & Exp. Family** | `lgssm`, `gaussian_affine`, `gamma`, `beta` | Exact Kalman/RTS smoothing & $-\log p(y)$ on trees | [linear_gaussian.py](examples/linear_gaussian.py), [exponential_family.py](examples/exponential_family.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Switching Hybrid & rSLDS** | `rslds`, `fit_rslds`, `Engine.plan_hybrid`, `recurrence_link` | Direct `DATA` or missing rows on moment-matched mixtures ([D3](docs/derivations/D03-gaussian-mixtures.md)) + Pólya–Gamma recurrence ([D8](docs/derivations/D08-polya-gamma-recurrence.md)) | [hybrid_rslds.py](examples/hybrid_rslds.py), [hybrid_control.py](examples/hybrid_control.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Nonlinear, Neural & Bounded Control** | `gaussian_nonlinear`, `neural_mean`, `BoundedChainRegion`, `gaussian_interval`, `Engine.interval_command`, `interval_activation` | Taylor / sigma-point Gaussian roots ([D13](docs/derivations/D13-adaptive-nonlinear-gaussian.md)) or exact piecewise intervals ([D13a](docs/derivations/D13a-exact-interval-activations.md)) | [cstr_planning.py](examples/cstr_planning.py), [bounded_coolant.py](examples/bounded_coolant.py), [Gaussian interval EP](examples/gaussian_interval.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Learning, Bundles & Structure** | `Learnables`, `MeanTrainer`, `save_bundle`, `search_round` | Conjugate / EM updates, online Adam, `.cffgz` agent and Colony continuation, held-out model ranking | [learning_bundle.py](examples/learning_bundle.py), [physical_mean_training.py](examples/physical_mean_training.py) | [04 · Learning & Bundles](docs/guides/04-learning-and-bundles.md) |
| **Hard Constraints & MAP** | `alldifferent`, `exactly_k`, `table`, `semiring="max"` | Constraint DP or MAP. `engine.score_assignment(state, labels)` names rejected factors and conflicting DATA. A cost of $+\infty$ rules out that tuple alone. | [hard_constraint.py](examples/hard_constraint.py) | [05 · Constraints & MAP](docs/guides/05-constraints-and-map.md) |
| **Colony Batching, Kernels & Viz** | `Colony`, `FactorKernel`, `cffg.viz.render_svg`, `estimate` | `jax.vmap` sweeps, SVGs, XLA sizing. Rejected `Colony.run` calls leave all members unchanged. | [continuous_control.py](examples/continuous_control.py) | [06 · Colony & Extensions](docs/guides/06-colony-and-extensions.md) |

See [docs/CAPABILITIES.md](docs/CAPABILITIES.md) for the **cross-surface support matrix** (`Engine × RollingAgent × Learnables × Goals × Colony × Studio`), all **26 built-in factors**, and all **16 runnable examples**.

---

## Roadmap at a Glance

Vision principles live in [docs/NORTH_STAR.md](docs/NORTH_STAR.md); wave details and live `tk` tickets live in [docs/ROADMAP.md](docs/ROADMAP.md):

| Wave | Milestone Focus | Status |
|---|---|---|
| **Wave 0** | Tree MAP traceback, Tier-1 contract/Studio fixes, 1D in-graph Gaussian interval EP, hybrid partial-goal chains | In flight |
| **Wave 1** | **Core Honesty + "Adaptive Robot" Gate** (undamped residuals, mask-honest observations, hidden-regime IMM and nonlinear rolling, `gaussian_affine` motor learning, portable `ScopedAddress` `Learnables`) | [Adaptive robot](examples/adaptive_robot.py) qualified |
| **Wave 2** | **Compositional Depth** (interior-edge `P_SUBSTITUTION` with zero new goal types, multi-parent GFE, two-clock `Hierarchy` learning, incident-star structure operators, Studio contingent UI) | Queued |
| **Wave 3** | **Cognitive Substrate** (vectorized `jax.vmap` `Colony` across GFE/adaptive/exact, SMC parameter particles, Sophisticated AIF & Theory of Mind) | Later horizon |

---

## Documentation Map

| Topic | Documents |
|---|---|
| **Vision & Plan** | [North Star](docs/NORTH_STAR.md) · [Wave Roadmap](docs/ROADMAP.md) |
| **Support & Limits** | [Capabilities & Factor Matrix](docs/CAPABILITIES.md) · [Known Limitations (`H1–H9` & Soft Gaps)](docs/LIMITATIONS.md) |
| **User Guides** | [01 Mental Model](docs/guides/01-mental-model.md) · [02 Discrete AIF](docs/guides/02-discrete-aif.md) · [03 Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) · [04 Learning & Bundles](docs/guides/04-learning-and-bundles.md) · [05 Constraints & MAP](docs/guides/05-constraints-and-map.md) · [06 Colony & Extensions](docs/guides/06-colony-and-extensions.md) · [07 CFFG Studio](docs/guides/07-studio.md) |
| **Math & Benchmarks** | [Derivations (`D1–D20`)](docs/derivations/README.md) · [Recommended Reading](docs/READING.md) · [Benchmark Archive](notes/benchmarks/README.md) |
| **Engine Internals** | [Architecture & Change-Path Index](docs/architecture/README.md) · [Contributor Rules (`AGENTS.md`)](AGENTS.md) |
