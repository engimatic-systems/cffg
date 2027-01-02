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

For a published wheel, use the tailnet index URL from your operator and the
exact pin from the publish job.

```sh
uv add --index 'engimatic-pypi=https://pypi.example.ts.net/simple/' 'cffg==<published-version>'
```

Set `explicit = true` in the generated index entry to reserve it for CFFG.
Run `uv lock` and commit the consumer's `uv.lock`.

Maintainers run **Publish private wheel** from `main` in GitHub Actions.
A dev build uses the next patch after the source version unless you supply
a higher series. For a tagged build, use a release tag matching the version
in the tagged `pyproject.toml`.

The workflow reads `TS_OAUTH_CLIENT_ID`, `TS_AUDIENCE`, and `CFFG_PYPI_HOST`
from Actions variables.

JAX defaults to `float32`. When you need 64-bit precision, set `JAX_ENABLE_X64=1` before Python imports JAX (`JAX_ENABLE_X64=1 uv run python experiment.py`).

---

## 60-Second Quickstart

Declare a `Template`, compile it once into a static `Engine`, bind observations onto a `State`, verify convergence, and read back posteriors and free energy:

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

For an end-to-end loop—`.cffgz` bundling, receding-horizon `RollingAgent` control, online parameter learning, and checkpoint/restore—run `uv run python examples/discrete_agent.py` or `uv run python examples/adaptive_robot.py`.

---

## What Can You Build?

Short names import from `cffg`. Qualified names identify their module. Quoted
strings such as `"gaussian"` are factor IDs. The `semiring` keyword selects the
inference algebra at compilation.

| Domain | Entry Points | Free-Energy / Inference Mode | Runnable Example | Guide |
|---|---|---|---|---|
| **Graph IR, Plates & Edits** | `Template`, `cffg.core.PlateSpec`, `cffg.core.fan_out`, `cffg.core.lint` | Pure-Python graph IR & `.cffgz` serialization | [discrete_agent.py](examples/discrete_agent.py) | [01 · Mental Model](docs/guides/01-mental-model.md) |
| **Discrete POMDPs & LAIF** | `cffg.models.build_rollout`, `cffg.models.build_tmaze`, `RollingAgent`, `cffg.goals`, `cffg.agents.hierarchy.Hierarchy` | Exact on trees; Part II Fig. 5 GFE (`P_SUBSTITUTION`, `mu3`, `epistemic_b`) | [discrete_rollout.py](examples/discrete_rollout.py), [observation_goal.py](examples/observation_goal.py) | [02 · Discrete AIF](docs/guides/02-discrete-aif.md) |
| **Linear-Gaussian & Exp. Family** | `cffg.models.lgssm`, `"gaussian_affine"`, `"gamma"`, `"beta"` | Exact Kalman/RTS smoothing & $-\log p(y)$ on trees | [linear_gaussian.py](examples/linear_gaussian.py), [exponential_family.py](examples/exponential_family.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Switching Hybrid & rSLDS** | `cffg.models.rslds`, `cffg.models.fit_rslds`, `cffg.Engine.plan`, `cffg.Engine.plan_hybrid`, `"recurrence_link"` | Direct `DATA` or missing rows on moment-matched mixtures ([D3](docs/derivations/D03-gaussian-mixtures.md)) + Pólya–Gamma recurrence ([D8](docs/derivations/D08-polya-gamma-recurrence.md)) | [hybrid_rslds.py](examples/hybrid_rslds.py), [hybrid_control.py](examples/hybrid_control.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Nonlinear, Neural & Bounded Control** | `"gaussian_nonlinear"`, `neural_mean`, `cffg.agents.bounded_chain.BoundedChainRegion`, `"gaussian_interval"`, `cffg.Engine.interval_command`, `"interval_activation"` | Taylor / sigma-point Gaussian roots ([D13](docs/derivations/D13-adaptive-nonlinear-gaussian.md)), in-graph interval EP ([D15a](docs/derivations/D15a-gaussian-interval-ep.md)), or exact piecewise intervals ([D13a](docs/derivations/D13a-exact-interval-activations.md)) | [cstr_planning.py](examples/cstr_planning.py), [kernels/gaussian_interval.py](examples/gaussian_interval.py), [rolling_interval.py](examples/rolling_interval.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Learning, Bundles & Structure** | `Learnables`, `MeanTrainer`, `save_bundle`, `cffg.agents.structure_search.search_round` | Conjugate / EM updates, online Adam, `.cffgz` agent and Colony continuation, held-out model ranking | [learning_bundle.py](examples/learning_bundle.py), [physical_mean_training.py](examples/physical_mean_training.py) | [04 · Learning & Bundles](docs/guides/04-learning-and-bundles.md) |
| **Hard Constraints & MAP** | `"alldifferent"`, `"exactly_k"`, `"table"`, `semiring="max"` | Exact combinatorial DP, certified forest MAP ([D21](docs/derivations/D21-tree-map.md)), & `score_assignment` conflict diagnostics | [hard_constraint.py](examples/hard_constraint.py) | [05 · Constraints & MAP](docs/guides/05-constraints-and-map.md) |
| **Colony Batching, Kernels & Viz** | `Colony`, `cffg.kernels.FactorKernel`, `cffg.viz.render_svg`, `cffg.vm.estimate.estimate` | `jax.vmap` parameter/observation sweeps, paper-notation SVGs, & XLA buffer sizing | [continuous_control.py](examples/continuous_control.py) | [06 · Colony & Extensions](docs/guides/06-colony-and-extensions.md) |

See [docs/CAPABILITIES.md](docs/CAPABILITIES.md) for the **cross-surface support matrix** (`Engine × RollingAgent × Learnables × Goals × Colony × Studio`), all **29 built-in factors**, and all **20 runnable examples**.

---

## Roadmap at a Glance

Vision principles live in [docs/NORTH_STAR.md](docs/NORTH_STAR.md); wave details and live `tk` tickets live in [docs/ROADMAP.md](docs/ROADMAP.md):

| Wave | Milestone Focus | Status |
|---|---|---|
| **Wave 0** | Tree MAP traceback, Tier-1 contract/Studio fixes, 1D in-graph Gaussian interval EP, hybrid partial-goal chains | ✅ Complete ([interval-ep.md](notes/benchmarks/interval-ep.md)) |
| **Wave 1** | **Core Honesty + "Adaptive Robot" Gate** (undamped residuals, mask-honest observations, hidden-regime IMM and nonlinear rolling, `gaussian_affine` motor learning, portable `ScopedAddress` `Learnables`) | ✅ Complete ([adaptive_robot.py](examples/adaptive_robot.py)) |
| **Wave 1.5** | Logical time, evidence ownership, delayed credit and decisions in independent or connected models | Proposed |
| **Wave 2** | Explain, edit and replay a model through public interfaces | Planned |
| **Wave 3** | Contingent planning, batched predictions and inverse inference | Planned |
| **Wave 4** | Persistent control first, then independent proofs for discovery, strategic interaction and transfer | Planned |

---

## Documentation Map

| Topic | Documents |
|---|---|
| **Vision & Plan** | [North Star](docs/NORTH_STAR.md) · [Wave Roadmap](docs/ROADMAP.md) |
| **Support & Limits** | [Capabilities & Factor Matrix](docs/CAPABILITIES.md) · [Known Limitations (`H1–H9` & Soft Gaps)](docs/LIMITATIONS.md) |
| **User Guides** | [01 Mental Model](docs/guides/01-mental-model.md) · [02 Discrete AIF](docs/guides/02-discrete-aif.md) · [03 Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) · [04 Learning & Bundles](docs/guides/04-learning-and-bundles.md) · [05 Constraints & MAP](docs/guides/05-constraints-and-map.md) · [06 Colony & Extensions](docs/guides/06-colony-and-extensions.md) · [07 CFFG Studio](docs/guides/07-studio.md) |
| **Math & Benchmarks** | [Derivations (`D1–D21`)](docs/derivations/README.md) · [Recommended Reading](docs/READING.md) · [Benchmark Archive](notes/benchmarks/README.md) |
| **Engine Internals** | [Architecture & Change-Path Index](docs/architecture/README.md) · [Contributor Rules (`AGENTS.md`)](AGENTS.md) |
