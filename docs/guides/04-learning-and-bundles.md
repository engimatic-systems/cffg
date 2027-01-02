# 04 · Parameter Learning, Persistence & Structure Search

[← Continuous & Hybrid Models](03-continuous-and-hybrid.md) · [Next: Hard Constraints & MAP →](05-constraints-and-map.md)

CFFG separates immutable graph declarations (`Template`) from accumulated Bayesian sufficient statistics (`Learnables`), point-parameter optimizers (`MeanTrainer`), and deployable archives (`.cffgz`).

---

## 1. Declared Conjugate & Empirical-Bayes Learning (`Learnables`)

Attach `LearnableSpec(name, family, blobs, sources=...)` to a `Template`, initialize `cffg.vm.learn.Learnables` with immutable priors, and update *only* from converged runs:

| Method | Cadence Semantics |
|---|---|
| `learnables.write(engine, state)` | Installs current expected natural/point parameters into a runtime `State` |
| `learnables.accumulate(engine, result)` | **Continual across independent trials:** adds converged sufficient statistics to the posterior |
| `learnables.replace(engine, result)` | **Single-sequence outer EM:** recomputes posterior from the immutable initial prior + current trial |
| `learnables.expected(name)` / `rollover(name)` | Returns point estimates or trial-boundary carry; `NIW.sample(key)` / `MNIW.sample(key)` draw joint parameter samples |

| Registered Family | Target Factors | Numerical Notes |
|---|---|---|
| `dirichlet` | `categorical`, `matrix_cat`, `transition_mixture` | Supports `change_hazard` column decay ([D1a](../derivations/D01-dynamics-curiosity.md)) |
| `niw` / `component_niw` | `gaussian` / `gaussian_mixture` | Consumes centered statistics (`gaussian_node_stats(..., centered_mixtures=True)`) |
| `gamma` / `beta` | Declare both prior blobs on `gamma` or `beta` | Prior cavities pool Poisson counts and exposures, Gaussian precision residuals or Bernoulli successes and failures. |
| `mniw` / `component_mniw` | `gaussian_affine`, `gaussian_linear`, central `gaussian_affine_mixture` regression / `gaussian_mixture_linear` | Empirical-Bayes point rollover ([D4](../derivations/D04-gaussian-conjugate-learning.md)) |
| `sqrt_mniw` / `component_sqrt_mniw` | Same targets as `mniw` / `component_mniw` | `SquareRootMNIW` preserves column-precision contrasts on large/collinear offsets |
| `pg_weights` | `recurrence_link` | Gaussian posterior over `[weight; offset]` gate owners via Pólya–Gamma moments ([D8](../derivations/D08-polya-gamma-recurrence.md), [D9](../derivations/D09-structured-categorical-recurrence.md)) |

For mixed continuous + categorical object banks outside a factor graph, `cffg.kernels.mixed_learning` provides `MixedBank` (two-word compensated updates, `state_dict(exact=True)`) and `RoundedBank` (single-word fast updates).

---

### Scheduling an observation and a parameter

Give a filter with a `reading` port and a learnable `emission` its clock before compiling.
This model admits a sample every tick and publishes the updated emission parameters on even ticks.

```python
from cffg.core import ClockSpec, Component, EventSource, Rate

clock = ClockSpec(
    sources=(EventSource("sensor", port="reading"),),
    components=(
        Component("filter", sources=("sensor",)),
        Component("update", learn=Rate(2), parameters=("emission",)),
    ),
)
```

Call `engine.run_tick(state, cursor, n_iters, events=packets, learner=learner)`.
Keep `step.state`, `step.cursor` and `step.learner` together on success.
The signed ledger belongs to `step.result.state` under the parameters used in that solve.

Check `step.phases` for due work and `step.commands` for retained choices.
An idle boundary or exact retry has `step.result is None`.
The [phase contract](../architecture/time.md#component-phases) explains holds and simultaneous input.

## 2. Point Training, Hypothesis Banks & Parameter Particles

| Parameter Workflow | Entry Point | Best Fit |
|---|---|---|
| **Streaming point updates** | `initial_online_state(key=...)`, `step_online(state, readings, tick=state.tick)` | Supply every `DATA` port and carry the returned state (masked ticks advance only clock/PRNG; failed steps leave state unchanged; persist via `save_online_checkpoint` / `load_online_checkpoint`). |
| **Differentiable physical or MLP constants** | `MeanTrainer` / `NeuralTrainer` + `TrainingConfig` | Full-batch deterministic Adam through certified adaptive roots (`step(state).require_applied()`); `GaussianAmortizer` warm-starts Gaussian messages over `PolynomialFeatures` ([D14](../derivations/D14-implicit-fixed-point-derivatives.md)). |
| **Exact discrete parameter candidates** | `cffg.kernels.finite_hypotheses.FiniteHypotheses` | Exact posterior weights and cumulative `log_evidence` over `[K, P]` candidate parameter rows under Gaussian or custom log-likelihoods. |
| **Continuous nonlinear static parameters** | `cffg.kernels.static_parameter_particles.StaticParameterParticles` | SMC + Metropolis rejuvenation over bounded Beta priors feeding a registered `FunctionSpec` ([D6d](../derivations/D06d-static-parameter-particles.md)). |

Runnable scripts: [examples/learning_bundle.py](../../examples/learning_bundle.py) · [examples/joint_gaussian_draws.py](../../examples/joint_gaussian_draws.py) · [examples/physical_mean_training.py](../../examples/physical_mean_training.py) · [examples/finite_hypotheses.py](../../examples/finite_hypotheses.py) · [examples/static_parameter_particles.py](../../examples/static_parameter_particles.py).

---

## 3. Persistence: Choosing the Right Artifact

| Artifact | API | Stores | Omits |
|---|---|---|---|
| **Model bundle (`.cffgz`, schema `"2"`)** | `save_bundle` / `load_bundle` | `Template`, point arrays, structure hash, complete `Learnables` immutable priors & posteriors | Mid-solve messages, agent tick/RNG, Adam moments |
| **Rolling checkpoint (`.npz`)** | `agent.checkpoint` / `agent.restore` | Carried boundary beliefs, learning state, tick cadence, tie/sampling RNG, `mu3` particle state and [outstanding decisions](../architecture/runtime-and-agents.md#receding-horizon-rollingagent-cffgagentsagent) | Environment and retry payloads stay with the caller. Reopen with the same source windows. |
| **Two-clock archive** | `Hierarchy.save_bundle` / `Hierarchy.load_bundle` | Parent & child templates/arrays, both clocks, joint boundary, staged child goal counts | External environment state |
| **Live bundle learning** | `RollingAgent.from_bundles(plan, filter)`, `Colony.spawn_bundle(path)` | Restores shared filter history or per-member `Colony` posteriors (`colony.accumulate(iid)` after convergence, then `colony.save_bundle(iid, path)`) | Pending actions and agent clocks (use `.npz` agent checkpoints) |
| **Optimizer / bank snapshots** | `MeanTrainer.save_checkpoint`, `FiniteHypotheses.save`, `StaticParameterParticles.save` | Parameters + Adam moments or particle/candidate weights & RNG cursor | General graph or rolling-agent state |

---

## 4. Structural Edits, Typed Fragments & Held-Out Comparison

Propose auditable JSON edit records, compose templates through typed ports, and rank candidate structures by held-out Bethe free energy:

```python
from cffg.agents.structure_operators import PruneState
from cffg.agents.structure_scoring import Partition
from cffg.agents.structure_search import ProposalTrigger, search_round

fit = Partition("train", {"ep1": [{"sensor": 0}, {"sensor": 1}]})
heldout = Partition("test", {"ep2": [{"sensor": 1}]})
round_result = search_round("rooms", {"rooms": (template, fitted_arrays)}, [PruneState("place", 2)], fit, heldout)
print(round_result.selected_id, round_result.reason)
```

- **Built-in operators (`cffg.agents.structure_operators`):** `MergeStates`, `SplitState`, `PruneState`, `AddRegime`, `PruneGaussianInput` (replayable via `cffg.agents.structure_proposals.replay_proposal`).
- **[Repository test fragments](../../tests/oracles/structure_fragments.py)** include `object_persistence()`, `contact_causality()`, and `agency()` with label-checked `GLUE` ports.
- **Surprise tripwire:** `ProposalTrigger(threshold=3.0, consecutive=2)` fires after repeated high-BFE monitoring windows.

### Edit one incident neighborhood

Pass the name of a hidden variable to `propose_operator`. A name in a plate copy
selects the compact declaration shared by all copies. Replay validates the parent
identity and each numeric array before exposing a new model.

| Operation | Effect |
| --- | --- |
| `SplitState("state", 1, .25)` | Divide outcome mass and duplicate conditioning columns. For changed child emissions supply a mapping by matrix blob. A self-transition changes on both axes. |
| `MergeStates("state", 1, 2)` | Add outcome rows. Weight conditional columns by the sum of distinct categorical priors, uniformly if none exist, or supply `masses=(left, right)`. Gaussian covariance includes between-group scatter. |
| `AddRegime` | Supply an observation and covariance per Gaussian head, naming the factors for multiple heads. The selected prototype supplies additional conditional inputs. |
| `PruneState` | Drop the category, then normalize surviving probability columns. A column with no remaining support rejects the proposal. |
| `PruneGaussianInput("sensor", "x1")` | Remove the entire input block. Preserve other readers and lower one remaining affine input to a linear factor. |

Ordinal outputs split in place and merge only adjacent states. Inspect
`StructuralCandidate.approximation` before using pooled conditionals. Score edits
on fresh data, especially when a merge changes correlations.

### Carry learning across an edit

Use `propose_learned` with a complete source learner. Give each resized owner an
explicit destination prior. Other owners retain their parameters unless you
supply a new prior for them.

```python
from cffg.agents.structure_migration import propose_learned, LearnedEdit

trial = propose_learned("current", models, operation, learner, priors=destination_priors)
if isinstance(trial, LearnedEdit):
    candidate = trial.replay(models, learner, measurements=measurements)
    print(trial.proposal.approximation)
else:
    print(trial.code, trial.detail)
```

Replay checks both learner versions and the graph artifacts. Compare the staged
`Candidate` on future data before adopting its template, arrays and `trial.learner`.
A split distributes evidence approximately, so use assigned replay when available.

`promote_components(model, learner, bank, rows, selector=..., gaussian=..., categories=...)`
takes a `(template, arrays)` pair and graph owner names. List live bank references
in destination order, using `None` for unchanged rows. Only empty destination
rows can receive evidence, and the bank retains its occupants.

### Compare forecasts before learning

Use a common clock and the same physical readings for every candidate. Declare the
measurement units, calibration and base measure at each measured port. Supply the
category order for named outcomes and confirm that each density has a known normalizer.

```python
from cffg.agents.structure_scoring import Candidate, Measurement, compare_predictions
from cffg.core import ClockSpec, EventSource

clock = ClockSpec((EventSource("sample", "sensor"),))
reading = Measurement("metre", "calibration-v1", "lebesgue", normalizer_known=True)
models = [Candidate(name, graph, arrays, measurements={"sensor": reading})
          for name, graph, arrays in alternatives]
rows = compare_predictions(models, prefix, clock=clock, adapt=False)
resume = {name: row.checkpoint for name, row in rows.items()}
suffix = compare_predictions(models, remaining, clock=clock, adapt=False, resume=resume)
```

Each element of `prefix` or `remaining` supplies the arguments to `TickCursor.stage`,
including the current execution for a controlled model. Use `adapt=True` for
post-observation learning. Inspect `row.status` and `row.approximation` before
comparing `row.total_nll` across candidates.

### Replace a prior on fixed assignments

When both models share a simplex face and the same observed category assignments,
`cffg.kernels.bmr.fixed_count_bmr(full, reduced, counts, axis=0)` gives the change
in log evidence from replacing the full Dirichlet prior. Use `axis=1` for a table
ordered by action, destination, origin. Pool readers of each tied parameter once.

```python
from cffg.kernels.bmr import fixed_count_bmr

change = fixed_count_bmr([1, 1], [2, 1], [1, 0])
print(change.delta_log_evidence, change.delta_nle)  # log(4/3), -log(4/3)
```

The ordered-data likelihood is $B(a+n)/B(a)$ per column. Common combinatorial
terms cancel. For inferred assignments, Gaussian merges or edits that change
the graph, compare future predictions with `compare_predictions` instead.
