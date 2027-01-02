# 02 · Discrete Active Inference, Goals & Rolling Agents

[← Mental Model](01-mental-model.md) · [Next: Continuous & Hybrid Models →](03-continuous-and-hybrid.md)

Discrete Lagrangian Active Inference (LAIF) unifies state estimation, epistemic exploration, habit priors, and goal-seeking inside one factor graph by flipping future observation nodes to `ConstraintKind.P_SUBSTITUTION`.

![Two-step GFE rollout with Dirichlet A](../assets/gfe-rollout.svg)

---

## 1. Rollout Builders

All builders return `(template, arrays)` with no hidden global state:

| Builder (`cffg.models`) | Use Case | Key Switches |
|---|---|---|
| `build_rollout` | Generic finite-horizon discrete POMDP (`past` data slices + future planning slices) | `gfe`, `map_policy`, `learned_a`, `learned_c`, `mu3`, `epistemic_b`, `learn` |
| `build_tmaze` | Canonical Part I/II T-maze epistemic cue benchmark | Fixed or learned `A` across trials, `DELTA` policy variant |
| `build_gridworld` | Corridor navigation with tunable sensor accuracy ([example environment](../../examples/environments/corridor.py)) | `past`, `steps`, `k`, `acc`, `utility` |
| `build_factored_rollout` | Multi-block hidden states (`StateBlockSpec`, `CouplingSpec`, `ObservationSpec`) | Avoids dense $\prod K_i$ transition tables; supports per-block `transition_learnable` & `transition_hazards` |

Runnable scripts: [examples/discrete_rollout.py](../../examples/discrete_rollout.py) · [examples/discrete_agent.py](../../examples/discrete_agent.py).

### Epistemic Channels at a Glance

The first three rows assume `gfe=True`. For state $k$, the expected information about its sensor column from one observation is $H(\mathbb{E}[A_{\cdot k}])-\mathbb{E}[H(A_{\cdot k})]$. The two entropies coincide for a known column.

| Switch | What the Agent Seeks | Mathematical Contract |
|---|---|---|
| `gfe=True` (fixed `A`) | Observations that disambiguate hidden states while matching goal prior `c` | Exact Part II Fig. 5 local GFE composite |
| `learned_a=True, mu3=False` | State disambiguation and closed-form single-slice novelty about `A` | Part II Appendix C.1, Eq. (24) requires expected column entropy. At held Dirichlet $q_0(A)$, `DIRICHLET.expected_probability_log_probability` computes the exact moment $\mathbb{E}_{q_0(A)}[A\log A]$. |
| `learned_a=True, mu3=True` | Adds a backward functional message $\mu_3(A)$ that tilts the sensor belief across future slices (Part II Appendix C.6, Eq. (26)) | `cffg.mu3_is.v1` uses self-normalized importance sampling from $q_0(A)$, pooling slice scores on shared particles and charging one KL per shared matrix ([D6b](../derivations/D06b-functional-mu3.md)). Pass explicit JAX keys and check ESS. `score_mu3_epochs` averages epochs. |
| `epistemic_b=True` | Transitions that resolve uncertain Dirichlet `B` columns | Exact next-step Dirichlet KL priced as if $z_{t+1}$ were observed ([D1](../derivations/D01-dynamics-curiosity.md), optimistic under sensor noise) |
| `transition_hazards={name: h}` | Continual adaptation under per-column reset hazard $h \in (0, 1)$ | Single-Beta reset-history projection ([D1a](../derivations/D01-dynamics-curiosity.md)); read `predicted_transition_counts(name)` |
| `noisy_max` / `additive_logit` | Multi-parent discrete causes without $\prod K_i$ CPTs | `FactorSpec(..., "noisy_max" \| "additive_logit", edges={"out": y, "x0": p0, ...})` ([D19](../derivations/D19-multiparent-categorical.md)) |

---

## 2. Authoring Goals in Nats (`cffg.goals`)

Express preferences in **nats** (a utility gap of $\Delta u$ gives preference odds $e^{\Delta u} : 1$) and lower them onto ordinary graph factors:

```python
from cffg import Engine, compile_template, goals as g
from cffg.models import build_gridworld

world, points = build_gridworld(k=3, start=1, steps=1, acc=1.0, utility=0)
pos = g.var("position", labels={"left": 0, "middle": 1, "right": 2})
plan, arrays = g.lower(
    world, points,
    bindings={"position": "x1"},
    goals={"reach_right": pos.prefer_values({"right": 3.0}, otherwise=0.0)},
)
engine = Engine(compile_template(plan, arrays=arrays))
state = engine.run(engine.init_state(), 100, tol=1e-5).require_converged()
print(engine.marginals(state)["u1"])
```

The [runnable example](../../examples/observation_goal.py) uses edge names.
Here `"x1"` selects the unique `matrix_cat.out` facing a preference, equivalent to
`{"role": "predicted_observation", "edge": "x1", "generator": ("obs1", "out")}`.
Supported Gaussian mixture outputs follow the same rule. An ordinary prior on a
`GOAL` port stays a state goal. Use explicit records for alternative roles, label
maps, units and ambiguous wiring.

- **Hard & soft rules:** `.allow()` assigns uniform weight on selected labels (exact zero outside); `.penalize(nats=...)` and `.prefer(miss_cost=...)` apply finite log-odds penalties; `.prefer_bands(...)` bins ordered levels.
- **Objective choice:** Predicted observations default to `objective="gfe"` on `matrix_cat` outputs. Pass `objective="bfe"` for KL-control conditioning.

For a terminal learned sensor, bind `matrix_cat.out` as usual. Keep one
`LearnableSpec` with family `"dirichlet"`. Lowering excludes that prediction
from statistic sources and keeps the other tied readers.

| Window | Matrix input | Effect |
|---|---|---|
| BFE | Probability table, then `Learnables.write` | Scores with $E[\log A]$ |
| GFE | Positive concentration table, then `Learnables.write` | Uses $E[A]$ and expected column entropy for analytic novelty |
| Filter | Actual readings from `observe` | Only those readings supply counts. A missing direct sensor integrates to one. |

`RollingAgent(..., learn_a=True, learn_goal=True, initial_counts=alpha, initial_goal_counts=beta)`
installs both tables. The builder declares the Fig. 5 goal parameter edge.
A fresh plan replaces its prediction stage and `reset_episode()` promotes it once.
`goals.lower` authors fixed utilities and preserves the sensor owner.
It rejects replacing an existing learned preference with fixed weights.

---

## 3. Receding-Horizon `RollingAgent` & Temporal Monitors

`RollingAgent` pairs an immutable planning window with an immutable filtering window around a carried belief boundary, supporting `act()`, `observe(applied, readings)`, `step(env_fn)`, and `.npz` `checkpoint()` / `restore()`:

```python
from cffg import RollingAgent, goals as g

episode = g.episode()
docked = g.var("dock").one_of([1])
agent = RollingAgent.from_templates(
    plan=plan_pair, filter=filter_pair,
    bindings={"dock": {"role": "predicted_observation", "edges": ["dock1", "dock2"], "data": "dock_port"}},
    goals={"stay_docked": docked.prefer(miss_cost=3.0).each_step(over=episode)},
    monitors={"arrived": docked.allow().eventually(over=g.next_steps(4))},
    select="map", seed=7,
)
action = agent.act()
agent.observe(action, {"dock": 1})
```

| Temporal Operator | Scored Window Semantics |
|---|---|
| `.each_step(over=w)` / `.at_step(k, over=w)` | Scores every committed tick, or tick $k$ (`x.delta()` scores step-to-step change) |
| `.always(over=w)` / `.eventually(over=w)` | Single Boolean verdict across `g.next_steps(n)` or `g.episode()` |
| `.enter_and_hold(by_step=k, over=w)` | Reach target region by step $k$ and hold through window end |
| `.count(by="entry" \| "sample").at_least(m)` | Counts false-to-true entries or occupied ticks, preserving uncertainty across missing readings |

- **Coupled boundary factorization:** Carry correlated discrete state blocks in one `BoundaryFactorization.JOINT` variable, or declare explicit `MEAN_FIELD` constraints in both windows.
- **Live changing-transition rewind:** `agent.restore(payload)` rewinds hazard-discounted transitions (`change_hazard`) to a saved tick whenever the reset-prior digest and hazard match.

---

## 4. Two-Clock Hierarchies, Contingent Trees & RGB Scenes

| Workflow | Entry Point | When to Use |
|---|---|---|
| **Two-timescale filtering** | `cffg.agents.hierarchy.Hierarchy.from_tables(..., thickness=K)` | A slow discrete regime governs `K` fast state transitions (`step(reading)`, `preview(reading)`, `save_bundle` / `load_bundle`; [D16](../derivations/D16-two-timescale-filtering.md)). |
| **Branching policy trees (1–2 readings)** | `cffg.agents.contingent.ContingentPlanner` + `build_contingent_rollout` | Precommit conditional actions (*"buy cue, then go left if cue says left"*) on an exact native tree ([D17](../derivations/D17-contingent-policy-trees.md)). |
| **Deep causal policy search (up to 6 readings)** | `cffg.agents.contingent_search.ContingentSearch` | Pruned host branch-and-bound (`prune_prob_tol`, `max_nodes`, `replan_from` on unexpanded branches). |
| **Sampled sequences & RGB object tracking** | `cffg.agents.rollout_planning.sample_action_sequences` / [repository-only AXIOM client](../../tools/axiom/axiom_models/axiom_agent.py) | Object-centric slot tracking and sampled rollout search (`propose()`, `observe_applied()`, exact vs. compact checkpoints). |
