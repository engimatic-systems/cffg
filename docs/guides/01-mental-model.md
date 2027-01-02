# 01 · Mental Model, Graph IR & Execution Spine

[← README](../../README.md) · [Next: Discrete Active Inference →](02-discrete-aif.md)

Every CFFG workflow follows four steps: declare a JAX-free `Template`, compile its static structure into an `Arena`, bind observations or parameters onto an immutable `State`, and run `Engine.run(...).require_converged()`.

```mermaid
flowchart LR
    T["1. Template + Arrays<br/>(pure Python / .cffgz)"] --> C["2. compile_template()<br/>(static Arena & schedule)"]
    C --> S["3. init_state() & bind_data()<br/>(dynamic messages, params, masks)"]
    S --> R["4. Engine.run().require_converged()<br/>(marginals, stats, FE breakdown)"]
```

---

## Reading a CFFG Diagram

![Quickstart corridor factor graph](../assets/quickstart-gridworld.svg)

| Visual Mark | IR Object | Meaning |
|---|---|---|
| **Box (`Cat`, `T`, `TM`, `𝒩A`, `!=`)** | `FactorSpec` | Local factor potential $f_a(x_a)$; glyph identifies the factor family |
| **Box (`=`)** | `FactorSpec(..., "equality")` | Copies one variable across $3$ branches (FFG wires have max degree $2$) |
| **Labeled wire (`z0`, `x1`, `ℝᵈ`)** | `VariableSpec` | Random variable edge carrying forward/backward log-space or natural messages |
| **Open circle bead** | Default marginalization | Normalizes local variational belief $q_i$ on that edge |
| **Square bead** | `ConstraintKind.P_SUBSTITUTION` | Use $p(x \mid \text{rest})$ in place of $q(x)$ only in the local expectation weight. Keep the predictive $\log q(x)$ in the entropy numerator ([D1](../derivations/D01-dynamics-curiosity.md), [D5](../derivations/D05-hybrid-gfe-epistemics.md)). |
| **On-wire `δ` bead** | `ConstraintKind.DELTA` | Hardens discrete belief to argmax point mass during final sweeps |
| **On-wire `𝔼` + dashed half-edge** | `ConstraintKind.MOMENT_MATCHING` | Projects continuous endpoint onto Gaussian first & second moments |
| **Filled `δ` terminal** | `PortSpec(..., PortRole.DATA)` | Clamped runtime observation port (`bind_data`; pass `None` for missing) |
| **Filled black square** | `FactorSpec.param_blobs` | Fixed model parameter array stored outside the template JSON |
| **Three dots (`...`)** | `PortSpec(..., PortRole.GLUE)` | Open composition boundary for chaining or plate bonding |

---

## Compile, Bind, Run & Inspect

```python
from cffg import Engine, build_gridworld, compile_template

template, arrays = build_gridworld(past=1, steps=1, k=2, acc=1.0)
engine = Engine(compile_template(template, arrays=arrays, lint=True))

state = engine.bind_data(engine.init_state(), {"act1": 1, "obs1": 0})
result = engine.run(state, n_iters=20, tol=1e-6)
state = result.require_converged()  # Never read beliefs from an uncertified run!

print(engine.marginals(state, edges=["zm1"]))
print(engine.bfe(state), engine.objective_contract)
```

- **Batch or clear observations in one call:** `engine.bind_data(state, {"y0": val, "y1": None})`. Omitted ports keep prior bindings; `None` clears evidence.
- **Swap same-shape parameters without recompiling:** `state = set_params(engine, state, {"A": new_A})`.
- **Pre-reserve capacity for online graph edits:** `engine = Engine.from_template(template, arrays=arrays, reserve=True)` (or pass an explicit `CapacitySpec`) buckets message/factor tables geometrically to avoid XLA retracing across small structural edits.
- **Undamped returned-state verification:** Iterative runs (`0 <= damp < 1`) always verify an undamped sweep at the candidate state before reporting `RunStatus.CONVERGED`.

### Explaining a decision

Start with `template.ports[name].variable`. Find the factor roles sharing that
variable in `template.factors[key].edges` and follow `param_blobs` into the
supplied arrays. Validate and `lint` the model before compiling.

Run this after the example above. Store the request with the template and bound data so a fresh engine can replay it.

```python
from dataclasses import asdict

request = dict(action_edges=["zm1"], mode="bp", n_iters=100, tol=1e-6)
choice = engine.plan(state, **request)
print(asdict(choice.solver_dispatch), choice.objective, choice.evidence_bound)
print(choice.status, choice.free_energy, choice.result.iterations)
print(engine.schedule_for(state).describe())
```

| Decision | What changes | Reproduction and limits |
|---|---|---|
| Shared categorical DATA | A hard observation can cut a loop into a two-pass forest. Clear it with `None` and the schedule can return to colored sweeps. | [Run the public composition test](../../tests/test_observed_hubs.py). Compare one certified pass with `schedule="flood"` on the same observation, including signed ledger and iteration cost. Explicit `two_pass` requires a structural forest. |
| Switching-chain planning | `choice.path_count` counts paths with finite prior support. Auto enumerates through 64 within budget. Above that cutoff or budget, paired inference requires equal live matrices and covariances within each stage. | Exact gives negative log evidence. Paired returns a variational upper bound. A [motor update](../../tests/test_hybrid_rolling_agent.py) can force exact enumeration again. Exceeding the cap raises `PathLimitExceeded` unless auto has explicit `allow_budget_fallback=True`. |
| Message passing | Outside chain topology auto selects BP. Inspect `choice.result.solver_dispatch` for a second, outer-solver decision. | `mode="bp"` accepts run options. Only explicit `fallback_solvers` permits adaptive solver substitution. It never authorizes changing the planning objective. |

`SolverDispatch` lives in `cffg.vm.runtime_types`. Inspect the status before
using any action. Ordinary BP carries the declared ledger with no general
evidence bound.

Colony groups compatible lanes, applies outer options only to outer solves,
and rejects Picard. Rolling bundles bind planner requirements into checkpoint
identity. Studio reports the bound schedule for inference and keeps its
explicit chain job strict on unsupported topology.

### Interpreting `bfe(state)`, `fe_breakdown(state)` & `eig(...)`

`engine.bfe(state)` evaluates the graph's variational free energy; `engine.objective_contract` and `engine.objective_metadata` describe whether that value is exact or approximate:

| Graph Class | What `engine.bfe(state)` Means |
|---|---|
| Tree graph (sum-product) | Exact Bethe free energy $= -\log p(\text{observed data})$ |
| Loopy graph | Bethe approximation at a belief-propagation fixed point |
| `P_SUBSTITUTION` graph | Generalised Free Energy (preference risk + epistemic ambiguity/novelty) |
| `gaussian_mixture*` / `recurrence_link` | Moment-matched approximation with no general evidence bound ([D3](../derivations/D03-gaussian-mixtures.md)) or PG/JJ upper bound ([D8](../derivations/D08-polya-gamma-recurrence.md)) |
| Nonlinear / neural Gaussian | Local frozen-Gaussian surrogate ([D13](../derivations/D13-adaptive-nonlinear-gaussian.md)) |
| `semiring="max"` | `bfe(state)` raises by design; read `engine.decode(state)` and `engine.objective(state)` |

```python
# Decompose total free energy by factor/edge owner (signed nats):
for row in engine.fe_breakdown(state).entries:
    print(row.owner_kind, row.owner_name, row.total, dict(row.components))

# Score expected information gain (nats) of missing sensors on a discrete or linear Gaussian tree:
gains = engine.eig(state, query_edge="zm1", ports=["obs1"])
```

---

### Conditioning a hybrid model

A shared label can influence many sensors whose local modes are conditionally independent.
Use `engine.separator_cost()` to compare the number of local Gaussian solves with the product of all label counts.
Exact conditioning works on ordinary discrete graphs and on hybrids whose continuous components are Gaussian forests after conditioning.

```python
cost = engine.separator_cost()
result = engine.condition_discrete(state, budget=160)
if result.status.value == "converged":
    print(result.free_energy, result.discrete_marginals, result.gaussian_marginals)
    print(result.conditional_stats)
else:
    print(result.status, cost.local_solves, cost.table_work, result.reason)
```

An integer `budget` caps local Gaussian solves and the cell count of the largest discrete table separately.
The [signed ledger](../derivations/D03-gaussian-mixtures.md#d037-bounded-discrete-conditioning) describes the joint evidence.
`engine.run` and `engine.bfe(state)` keep their original schedules and objectives.

Request joint readouts on demand using your model's edge names.
For example, `result.joint_query(("s", "l1"), budget=4)` returns discrete `probabilities`, and `result.joint_query(("x1", "x2"), budget=8)` gives Gaussian `mean` and `covariance` in the requested order.
Check `status` on each query because its [table requirements](../architecture/arenas-and-hybrid.md#exact-conditional-forests) can exceed those for individual marginals.

## Compose Fragments, Compact Plates & Safe Edits

![Plated sensor bank](../assets/plated-sensors.svg)

Use `cffg.models` when a built-in builder matches your problem, or author `Template` fragments directly with `cffg.core`:

| Tool | Purpose |
|---|---|
| `cffg.core.compose` | Scope, merge, and bond `GLUE` ports across reusable `Template` fragments |
| `PlateSpec(fragment, dims, bonds, per_copy_blobs)` | Replicate a fragment $N$ (or $R \times C$) times with tied blobs by default; wire copies via `Chain`, `Broadcast` (balanced `=` tree), or `Expose` |
| `compile_template(plated_template, ...)` | Compiles compact plates directly into slot addresses without copying Python factor records; call `expand_plates(t)` only when bonding a generated copy port or `Broadcast` hub |
| `fan_out(template, edge, branch_count)` | Splits an existing wire through a balanced equality tree and returns new `GLUE` ports |
| `observe_interior(template, edge)` | Exposes a `DATA` tap on an interior variable (exact zero-covariance conditioning on affine Gaussian latents) |
| `cffg.core.edits` | Transactional all-or-nothing graph mutations (used by Studio and structure search) |
| `cffg.core.lint(template, arrays=...)` | Flags modeling pitfalls (`missing_p_substitution`, `unary_mean_field`, `goal_epistemic_crossover`, `goal_hard_zero`) |

Runnable baseline: [examples/discrete_agent.py](../../examples/discrete_agent.py).
