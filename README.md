# CFFG — Constrained Forney-Style Factor Graphs & Lagrangian Active Inference

**CFFG** is a JAX library for building, compiling, and running **Constrained Forney-style Factor Graphs (CFFGs)** and **Lagrangian Active Inference (LAIF)** agents ([Koudahl et al., Part I](notes/cffg-pt-1.pdf); [van de Laar et al., Part II](notes/cffg-pt-2.pdf)). Perception, epistemic exploration, multi-step planning, combinatorial constraints, and continual parameter learning compose inside one honest Bethe / Generalised Free Energy ledger.

It targets models with an explicit, auditable factor structure—not black-box universal probabilistic programming or raw-pixel representation learning. Requires **Python 3.12+**.

![Two-step GFE active-inference rollout rendered by cffg.viz](docs/assets/gfe-rollout.svg)

---

## Install (via `uv`)

From a sibling experiment directory next to a checkout named `cffg`:

```sh
mkdir my-cffg-experiment
cd my-cffg-experiment
uv init --python 3.12
uv add --editable ../cffg
uv run python -c 'import cffg; print(cffg.Engine, len(cffg.__all__))'
```

JAX uses `float32` by default. For 64-bit evidence or moment parity checks, set `JAX_ENABLE_X64=1` before importing JAX (`JAX_ENABLE_X64=1 uv run python experiment.py`).

---

## 60-Second Quickstart

Build a serializable `Template`, compile its static `Arena`, bind runtime data onto a `State`, gate on `require_converged()`, and read posteriors + free energy:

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

Run the complete bundle + receding-horizon agent + checkpoint example with `uv run python examples/discrete_agent.py`.

---

## What Can You Build?

| Modeling Domain | Key Entry Points | Objective / Contract | Runnable Example | User Guide |
|---|---|---|---|---|
| **Graph IR, Plates & Edits** | `cffg.core.Template`, `PlateSpec`, `fan_out`, `lint` | Pure-Python serialized source of truth | [discrete_agent.py](examples/discrete_agent.py) | [01 · Mental Model](docs/guides/01-mental-model.md) |
| **Discrete POMDP & Epistemic LAIF** | `build_rollout`, `build_tmaze`, `RollingAgent`, `cffg.goals`, `Hierarchy` | Exact on trees; Part II Fig. 5 GFE (`P_SUBSTITUTION`, `mu3`, `epistemic_b`) | [discrete_rollout.py](examples/discrete_rollout.py) | [02 · Discrete AIF](docs/guides/02-discrete-aif.md) |
| **Linear-Gaussian & Exp. Family** | `lgssm`, `gaussian_affine`, `gamma`, `beta` | Exact Kalman/RTS moments & $-\log p(y)$ on trees | [linear_gaussian.py](examples/linear_gaussian.py), [exponential_family.py](examples/exponential_family.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Switching Hybrid & rSLDS** | `rslds`, `fit_rslds`, `Engine.plan_hybrid`, `recurrence_link` | Assumed-density moment match ([D3](docs/derivations/D03-gaussian-mixtures.md)) + PG/JJ bound ([D8](docs/derivations/D08-polya-gamma-recurrence.md)) | [hybrid_rslds.py](examples/hybrid_rslds.py), [hybrid_control.py](examples/hybrid_control.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Nonlinear, Neural & Bounded Control** | `gaussian_nonlinear`, `neural_mean`, `BoundedChainRegion`, `interval_activation` | Frozen-chart Taylor/sigma-point root ([D13](docs/derivations/D13-adaptive-nonlinear-gaussian.md)) or exact interval forest ([D13a](docs/derivations/D13a-exact-interval-activations.md)) | [cstr_planning.py](examples/cstr_planning.py), [bounded_coolant.py](examples/bounded_coolant.py) | [03 · Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) |
| **Continual Learning & Structure** | `Learnables`, `MeanTrainer`, `save_bundle`, `search_round` | Conjugate/EM rollover, `.cffgz` schema 2, held-out Bethe ranking | [learning_bundle.py](examples/learning_bundle.py), [physical_mean_training.py](examples/physical_mean_training.py) | [04 · Learning & Bundles](docs/guides/04-learning-and-bundles.md) |
| **Hard Constraints & MAP** | `alldifferent`, `exactly_k`, `table`, `semiring="max"` | Exact combinatorial DP $-\log Z$ or Viterbi `objective` | [hard_constraint.py](examples/hard_constraint.py) | [05 · Constraints & MAP](docs/guides/05-constraints-and-map.md) |
| **Colony Batching, Custom Kernels & Viz** | `Colony`, `FactorKernel`, `cffg.viz.render_svg`, `estimate` | `jax.vmap` iterative sweeps, paper-style SVGs, XLA byte/FLOP sizing | [continuous_control.py](examples/continuous_control.py) | [06 · Colony & Extensions](docs/guides/06-colony-and-extensions.md) |

See [docs/CAPABILITIES.md](docs/CAPABILITIES.md) for the complete **26-factor vocabulary**, **cross-consumer matrix** (`Engine × RollingAgent × Learnables × Goals × Colony × Studio`), and all **16 runnable examples**.

---

## Roadmap Snapshot

Architectural principles live in [docs/NORTH_STAR.md](docs/NORTH_STAR.md); active tracks and `tk` ticket mappings live in [docs/ROADMAP.md](docs/ROADMAP.md):

| Wave | Milestone Focus | Status |
|---|---|---|
| **Wave 0** | Certified tree MAP, Tier-1 contract/Studio parity, 1D in-graph Gaussian interval EP, hybrid partial-goal chains | In flight |
| **Wave 1** | **Core Honesty + "Adaptive Robot" Gate** (undamped residuals, mask honesty, hidden-regime/nonlinear rolling, `gaussian_affine` motor learning, portable `ScopedAddress` `Learnables`) | Active / Next |
| **Wave 2** | **Compositional Depth** (interior-edge `P_SUBSTITUTION` with zero new goal types, multi-parent GFE, two-clock `Hierarchy` learning, incident-star structure operators, Studio contingent UI) | Queued |
| **Wave 3** | **Cognitive Substrate** (vectorized `jax.vmap` `Colony` across GFE/adaptive/exact, SMC parameter particles, Sophisticated AIF & Theory of Mind) | Later horizon |

---

## Documentation Map

| Section | Start Here |
|---|---|
| **Vision & Plan** | [North Star](docs/NORTH_STAR.md) · [Wave Roadmap](docs/ROADMAP.md) |
| **What Works & Where It Stops** | [Capabilities & Factor Matrix](docs/CAPABILITIES.md) · [Known Limitations (`H1–H9` & Soft Gaps)](docs/LIMITATIONS.md) |
| **User Guides (`docs/guides/`)** | [01 Mental Model](docs/guides/01-mental-model.md) · [02 Discrete AIF](docs/guides/02-discrete-aif.md) · [03 Continuous & Hybrid](docs/guides/03-continuous-and-hybrid.md) · [04 Learning & Bundles](docs/guides/04-learning-and-bundles.md) · [05 Constraints & MAP](docs/guides/05-constraints-and-map.md) · [06 Colony & Extensions](docs/guides/06-colony-and-extensions.md) · [07 CFFG Studio](docs/guides/07-studio.md) |
| **Math & Literature** | [Derivations Index (`D1–D20`)](docs/derivations/README.md) · [Recommended Reading](docs/READING.md) · [Papers & Benchmark Notes](notes/benchmarks/README.md) |
| **Contributors & Agents** | [Architecture & Change-Path Index](docs/architecture/README.md) · [Ground Rules (`AGENTS.md`)](AGENTS.md) |
