# 03 · Continuous, Exponential-Family & Hybrid Models

[← Discrete Active Inference](02-discrete-aif.md) · [Next: Learning, Bundles & Structure →](04-learning-and-bundles.md)

CFFG runs Gaussian belief propagation in information form alongside scalar conjugate exponential families, assumed-density switching mixtures (rSLDS), nonlinear Taylor/sigma-point surrogates, and exact piecewise-linear interval forests.

---

## 1. Linear-Gaussian State-Space & Multi-Parent Affine Factors

![Three-step linear-Gaussian state-space model](../assets/lgssm-kalman.svg)

On linear-Gaussian trees (`lgssm`, `gaussian`, `gaussian_linear`, `gaussian_affine`), belief propagation matches exact Kalman/RTS smoothing and `engine.bfe(state) == -log p(y)`:

```python
import numpy as np
from cffg import Engine, compile_template
from cffg.models import lgssm

template, arrays = lgssm(
    n_steps=3, f=np.array([[0.8]]), q=np.array([[0.1]]),
    h=np.array([[1.0]]), r=np.array([[0.2]]),
    m0=np.array([0.0]), p0=np.array([[1.0]]),
)
engine = Engine(compile_template(template, arrays=arrays))
state = engine.bind_data(engine.init_state(), {"y0": np.array([0.2]), "y1": None, "y2": np.array([0.8])})
state = engine.run(state, 20, tol=1e-6).require_converged()
mean, cov = engine.gaussian_marginals(state)["x1"]
gain = engine.eig(state, "x1", "y1")["y1"]
assert np.isclose(gain, 0.5 * np.log1p(cov[0, 0] / arrays["R"][0, 0]))
```

To rank several missing `DATA` sensors, pass their names together. Each score is the conditional mutual information in nats between that reading and the query given the currently bound observations, with parameters held fixed. The [tree calculation](../derivations/D20-multiparent-gaussian-affine.md#4-information-from-a-missing-sensor) uses current bindings even before another sweep, so binding an interior state can make a distant sensor worth zero.

- **Multi-parent affine sums:** `gaussian_affine` models $y = b + \sum_j A_j x_j + \epsilon$ with `edges={"out": y, "x0": x0, "x1": x1}` and horizontally concatenated `matrix`. `gaussian_affine_mixture` adds discrete selector offsets `s0, s1, ...` ([D20](../derivations/D20-multiparent-gaussian-affine.md)).
- **Continuous goals (`cffg.goals`):** `g.var("pose")[0].near(4.0).prefer(sd=1.0, objective="bfe")` lowers projected Gaussian preferences onto affine factors; `between`, `at_most`, `minimize`, and `maximize` score host monitors or interval targets.
- **Scalar exponential families:** `gamma`, `beta`, `poisson_obs`, and `bernoulli_obs` propagate natural parameters; check `.proper` on every entry of `engine.ef_marginals(state)`.

Runnable scripts: [examples/linear_gaussian.py](../../examples/linear_gaussian.py) · [examples/continuous_control.py](../../examples/continuous_control.py) · [examples/exponential_family.py](../../examples/exponential_family.py).

---

## 2. Hybrid Switching Dynamics & rSLDS

![Two-step recurrent switching linear dynamical system](../assets/hybrid-rslds.svg)

Hybrid graphs combine `gaussian_mixture(_linear)` moment collapse ([D3](../derivations/D03-gaussian-mixtures.md)) with `recurrence_link` stick-breaking regime transitions ([D8](../derivations/D08-polya-gamma-recurrence.md), [D9](../derivations/D09-structured-categorical-recurrence.md)):

| Workflow | Entry Point | Notes |
|---|---|---|
| **Model a gain that depends on the regime** | `gaussian_switched_affine` with one or more ordered inputs `x0`, `x1`, … | Use any subset of inputs as `DATA`. For rolling control, share the planning regime with the boundary prior through equality, bind `control_port` to `x1` and learn all blocks together with `component_mniw`. [Derivation and limits](../derivations/D03-gaussian-mixtures.md#d038-switched-affine-factors). |
| **Build & infer an rSLDS** | `cffg.models.rslds(...)` | Supports `RecurrenceTree.decision_list(K)`, `.balanced(K)`, or custom `Gate` trees + `RecurrenceOwners` tying |
| **Fit rSLDS from observations** | `cffg.models.fit_rslds(...)` | Fully masked `np.ma` rows advance dynamics without emission evidence (partial vector masks raise); check inner and outer run statuses separately. |
| **Unified planning dispatch** | `engine.plan(state, action_edges=["a0"])` | Routes eligible switching chains to `plan_hybrid` (`evidence_bound="exact"` or `"upper"`) and other graphs to `Engine.run` (`evidence_bound=None`), returning `PlanResult` with `action_marginals`, `free_energy`, `status`, and `solver_dispatch`. |
| **Plan toward partial Gaussian goals** | `engine.plan_hybrid(state, mode="auto")` | Consumes live `Learnables.write` points, Gaussian `DATA`, and normalized BFE preferences (`<= 64` paths enumerate; wider shared-dynamics chains solve width-$2..4$ cliques). `Engine.run` propagates shared backward subspaces and returns `RunStatus.UNSUPPORTED` if a stationary mixture drops informative directions. |
| **Closed-loop rolling control** | `RollingAgent.from_bundles(plan_path, filter_path)` | Pairs `GaussianPlanSpec`/`GaussianFilterSpec` or `HybridPlanSpec`/`HybridFilterSpec` (plus optional hidden-sensor `RegimeSpec`). Selector chains default to `planner="auto"`, tagging `decision.planner` and `decision.objective` (pass `planner="bp"` for v2/v3 hybrid checkpoints). |

> [!IMPORTANT]
> Additive-control linear-Gaussian models have policy-independent epistemic terms ([D5](../derivations/D05-hybrid-gfe-epistemics.md)). Express curiosity in continuous systems through discrete regime or mode selectors on `gaussian_mixture*` nodes.

### Sensing with a rolling window

Put `P_SUBSTITUTION` on the planned mixture output facing a fixed Gaussian
preference or the output of a `gaussian_linear` preference with a separate
parent. Use `MEAN_FIELD` on that preference for independent parent feedback.
The default conditional rule matches parent moments and can send signed sites.

Give the filter an ordinary likelihood and bind the **applied**
command to its DATA port. A `matrix_cat` can map that command to a hidden
selector drawn anew on each use.

`agent.planning_dispatch` identifies the restriction to message passing
before the first action. After `decision = agent.propose(preview)`, inspect the
latest single solve with the same readouts as a standalone horizon.

```python
state = agent.last_plan_result.state
ledger = agent.plan.fe_breakdown(state)
sensors = agent.plan.hybrid_gfe_diagnostics(state)
```

For a switched plan, use `agent.last_conditional_plans` instead. Tie the
same categorical prior to the boundary, dynamics and preference parent
through equality. Inspect the signed cost of each supported context.

```python
branches = agent.last_conditional_plans
ledgers = {b.regime: agent.plan.fe_breakdown(b.result.state) for b in branches}
score = sum(b.contribution for b in branches)  # includes the regime KL
```

Reusing an entire command has no new score. A pending decision keeps its command, objective and score across restart.
The diagnostic state is ephemeral. Missing readings contribute no observation
to the next posterior.

### Holding a choice while replanning control

Give `GaussianPlanSpec` a `cffg.core.PlanOptions(port, names, values)` binding.
Its `values` blob has one row per name and one column per coordinate of a
separate plan DATA port. Use the same name order in the filter's `TerminationGate`.

```python
decision = agent.propose()
costs = dict(decision.option_scores)
request = decision.action  # Execution(decision.option, decision.command)
agent.observe(request, events=[])  # if executed unchanged without a reading
```

At renewal the lowest cost wins, with ties in declaration order.
Inside a hold the agent evaluates just the applied option. The command
can change each tick even when `decision.option_held` is true.

Pass `Execution(applied_option, actual_control)` on an override.
`act` and the callback to `step` also use `Execution` for these plans.
For `on_failure="hold"`, supply an `Execution` as `initial_command`.

### Comparing sensor bounds

Read `engine.hybrid_gfe_diagnostics(state)[factor]` for the selector weights,
`entropy_method` and the two node cost endpoints `gfe_lower_bound` and
`gfe_upper_bound`. The shared-covariance method bounds selector probability
error at fixed component moments. The moment bound handles more than two
live modes and any unequal predictive covariance.

Use `cffg.kernels.binary_mixture.resolved_order((lo1, hi1), (lo2, hi2))`
on comparable total costs. It returns `-1` if the first costs less, `1` if
the second costs less and `None` if their intervals overlap.
The [binary-channel derivation](../derivations/D05-hybrid-gfe-epistemics.md#d052b-held-binary-channel-and-selector)
shows why even a discrete entropy cap can reverse a decision.

Runnable scripts: [examples/hybrid_rslds.py](../../examples/hybrid_rslds.py) · [examples/hybrid_control.py](../../examples/hybrid_control.py) · [examples/adaptive_robot.py](../../examples/adaptive_robot.py).

---

## 3. Nonlinear / Neural Means, Actuator Bounds & Exact Intervals

```python
from cffg.core import FunctionSpec, MomentProjection, moment_matching
from cffg.kernels import MeanImplementation, register_mean_function
```

| Capability | Key API | Contract & Envelope |
|---|---|---|
| **Nonlinear Gaussian (`gaussian_nonlinear`)** | `FunctionSpec`, `register_mean_function`, `moment_matching(factor, role, MomentProjection.GAUSSIAN)` | Positive-definite noise; Taylor or sigma-point adaptive root ([D13](../derivations/D13-adaptive-nonlinear-gaussian.md)). CPU Taylor chains auto-accelerate via `directed_chain_certified`. |
| **Dense neural MLP means** | `neural_mean`, `initialize_neural_parameters`, `FixedPointDifferentiator` | Portable MLP `FunctionSpec`; implicit differentiation through certified adaptive roots ([D14](../derivations/D14-implicit-fixed-point-derivatives.md)). |
| **In-graph Gaussian interval EP** | `gaussian_interval`, `gaussian_box`, `gaussian_range`, `Engine.interval_command(result, edge, indices)` | Coupled scalar EP bounds, uniform box goals, and `[low, high]` / `None` range ports ([D15a](../derivations/D15a-gaussian-interval-ep.md)); `interval_command` verifies tilted-mean consistency and Studio accepts JSON range bindings like `{"forecast": [0.4, 1.0]}`. |
| **Frozen-block actuator bounds** | `BoundedChainRegion` (CPU Taylor chain) or `BoundedGaussianPlan` (frozen joint) | Exact truncated-Gaussian moments & box FE for 1–2 correlated action coordinates on a closed Gaussian block ([D15](../derivations/D15-bounded-actuator-planning.md)). |
| **Exact zero-noise piecewise activations** | `VariableSpec(..., interval_dim=d, interval_capacity=C)`, `interval_potential`, `interval_activation` | Exact sum-product on interval-only forests (`IntervalMessage`, `interval_marginals`, `interval_ledger`; [D13a](../derivations/D13a-exact-interval-activations.md)). |

Runnable scripts: [examples/nonlinear_gaussian.py](../../examples/nonlinear_gaussian.py) · [examples/cstr_planning.py](../../examples/cstr_planning.py) · [examples/bounded_coolant.py](../../examples/bounded_coolant.py) · [examples/gaussian_interval.py](../../examples/gaussian_interval.py) · [examples/rolling_interval.py](../../examples/rolling_interval.py) · [examples/physical_mean_training.py](../../examples/physical_mean_training.py).
