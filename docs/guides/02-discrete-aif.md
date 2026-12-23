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
| `build_gridworld` | Corridor navigation with tunable sensor accuracy (workspace simulator `cffg_domains.corridor.CorridorEnv`) | `past`, `steps`, `k`, `acc`, `utility` |
| `build_factored_rollout` | Multi-block hidden states (`StateBlockSpec`, `CouplingSpec`, `ObservationSpec`) | Avoids dense $\prod K_i$ transition tables; supports per-block `transition_learnable` & `transition_hazards` |

Runnable scripts: [examples/discrete_rollout.py](../../examples/discrete_rollout.py) · [examples/discrete_agent.py](../../examples/discrete_agent.py).

### Epistemic Channels at a Glance

| Switch | What the Agent Seeks | Mathematical Contract |
|---|---|---|
| `gfe=True` (fixed `A`) | Observations that disambiguate hidden states while matching goal prior `c` | Exact Part II Fig. 5 local GFE composite |
| `learned_a=True, mu3=False` | State disambiguation under expected Dirichlet sensor moments | Analytic Dirichlet-moment approximation |
| `learned_a=True, mu3=True` | Novelty about uncertain sensor columns (`A`) via `cffg.mu3_is.v1` | Fixed-particle importance sampling ([D6b](../derivations/D06b-functional-mu3.md)); pass explicit JAX keys & check ESS (`score_mu3_epochs` averages epochs) |
| `epistemic_b=True` | Transitions that resolve uncertain Dirichlet `B` columns | Exact next-step Dirichlet KL priced as if $z_{t+1}$ were observed ([D1](../derivations/D01-dynamics-curiosity.md), optimistic under sensor noise) |
| `transition_hazards={name: h}` | Continual adaptation under per-column reset hazard $h \in (0, 1)$ | Single-Beta reset-history projection ([D1a](../derivations/D01-dynamics-curiosity.md)); read `predicted_transition_counts(name)` |
| `noisy_max` / `additive_logit` | Multi-parent discrete causes without $\prod K_i$ CPTs | `FactorSpec(..., "noisy_max" \| "additive_logit", edges={"out": y, "x0": p0, ...})` ([D19](../derivations/D19-multiparent-categorical.md)) |

---

## 2. Authoring Goals in Nats (`cffg.goals`)

A P-substituted `matrix_cat` or Gaussian mixture can face an ordinary downstream factor.
The downstream message influences the input and selector updates. Its risk is counted
by the downstream ledger. To keep a fixed leaf explicit, set `goal_mode` to `explicit`
in the P-substitution detail.

`goals.lower` accepts Dirichlet-owned observation matrices. Use probabilities for BFE
and positive concentrations for GFE, then apply the current `Learnables` posterior.
With `learn_a=True, learn_goal=True`, observations update the sensor and planning
stages a single preference posterior until `reset_episode()`.

Express preferences in **nats** (a utility gap of $\Delta u$ gives preference odds $e^{\Delta u} : 1$) and lower them onto ordinary graph factors:

```python
from cffg import Engine, compile_template, goals as g
from cffg.models import build_gridworld

world, points = build_gridworld(k=3, start=1, steps=1, acc=1.0, utility=0)
pos = g.var("position", labels={"left": 0, "middle": 1, "right": 2})
plan, arrays = g.lower(
    world, points,
    bindings={"position": {"role": "predicted_observation", "edge": "x1", "generator": ("obs1", "out")}},
    goals={"reach_right": pos.prefer_values({"right": 3.0}, otherwise=0.0)},
)
engine = Engine(compile_template(plan, arrays=arrays))
state = engine.run(engine.init_state(), 100, tol=1e-5).require_converged()
print(engine.marginals(state)["u1"])
```

- **Hard & soft rules:** `.allow()` assigns uniform weight on selected labels (exact zero outside); `.penalize(nats=...)` and `.prefer(miss_cost=...)` apply finite log-odds penalties; `.prefer_bands(...)` bins ordered levels.
- **Objective choice:** Predicted observations default to `objective="gfe"` on fixed `matrix_cat` outputs; pass `objective="bfe"` for KL-control conditioning.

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

For controlled filtering, pass child transitions shaped
`[action, regime, next, old]` and a positive reading preference vector as
`preferences` to `Hierarchy.from_tables`. Use `act()` to plan and
`step(reading, action=executed)` to commit the actual event.

Optional `initial_child_counts` and `initial_parent_counts` match their
transition tables. Fast counts update per event and slow counts per completed
period. Use `child_learnables` and `parent_learnables` for posterior snapshots.

| Workflow | Entry Point | When to Use |
|---|---|---|
| **Two-timescale filtering** | `cffg.hierarchy.Hierarchy.from_tables(..., thickness=K)` | A slow discrete regime governs `K` fast state transitions (`step(reading)`, `preview(reading)`, `save_bundle` / `load_bundle`; [D16](../derivations/D16-two-timescale-filtering.md)). |
| **Branching policy trees (1–2 readings)** | `cffg.contingent.ContingentPlanner` + `build_contingent_rollout` | Precommit conditional actions (*"buy cue, then go left if cue says left"*) on an exact native tree ([D17](../derivations/D17-contingent-policy-trees.md)). |
| **Deep causal policy search (up to 6 readings)** | `cffg.contingent_search.ContingentSearch` | Pruned host branch-and-bound (`prune_prob_tol`, `max_nodes`, `replan_from` on unexpanded branches). |
| **Sampled sequences & RGB object tracking** | `cffg.rollout_planning.sample_action_sequences` / `cffg_domains.axiom_agent.AxiomAgent` | Object-centric slot tracking and sampled rollout search (`propose()`, `observe_applied()`, exact vs. compact checkpoints). |
