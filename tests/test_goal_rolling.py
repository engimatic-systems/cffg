"""Native planning and executed feedback on sparse, shared categorical sensors."""

import json

import numpy as np
import pytest

from cffg import goals as g
from cffg.agents.agent import RollingAgent
from cffg.core.ir import (
    AgentSpec,
    BeliefBinding,
    BlobRef,
    ConstraintKind,
    ConstraintSpec,
    FactorSpec,
    LearnableSpec,
    PortRole,
    PortSpec,
    Template,
    VariableSpec,
)


def _windows(n=2, *, learn=(), manual=False, dtype=np.float64):
    """One controlled binary state with n conditionally independent readings."""

    def builder(*, past, steps, **_):
        t = Template("multi-sensor")
        points = {
            "d": np.array([0.6, 0.4]),
            "E": np.array([0.5, 0.5]),
            "A": np.array([[0.8, 0.2], [0.2, 0.8]]),
            "B": np.array([[[0.9, 0.2], [0.1, 0.8]], [[0.2, 0.75], [0.8, 0.25]]]),
        }

        def var(name):
            t.variables[name] = VariableSpec(name, 2)
            return name

        def factor(name, kind, edges, params=None):
            t.factors[name] = FactorSpec(name, kind, edges, param_blobs=params or {})

        def port(name, edge, role):
            t.ports[name] = PortSpec(name, edge, role)

        var("u")
        var("z0")
        var("z")
        factor("initial", "categorical", {"out": "z0"}, {"statistic": "d"})
        factor(
            "motion",
            "transition_mixture",
            {"out": "z", "in": "z0", "selector": "u"},
            {"matrices": "B"},
        )
        if past:
            port("applied", "u", PortRole.DATA)
        else:
            factor("habit", "categorical", {"out": "u"}, {"statistic": "E"})
        leaves = ["z"]
        for i in range(n - 1):
            root = leaves.pop(0)
            a, b = var(f"a{i}"), var(f"b{i}")
            factor(f"fan{i}", "equality", {"a": root, "b": a, "c": b})
            leaves.extend((a, b))
        for i, parent in enumerate(leaves):
            y = var(f"y{i}")
            factor(
                f"sensor{i}", "matrix_cat", {"out": y, "in": parent}, {"matrix": "A"}
            )
            if past:
                port(f"actual{i}", y, PortRole.DATA)
            elif manual:
                # The two utilities on sensor 0 sum to [0,.5].
                c = np.array([0.0, 0.5 if i == 0 else 0.0])
                c = np.exp(c)
                c /= c.sum()
                points[f"C{i}"] = c
                factor(f"prior{i}", "categorical", {"out": y}, {"statistic": f"C{i}"})
                t.constraints.append(
                    ConstraintSpec(
                        ConstraintKind.P_SUBSTITUTION,
                        f"sensor{i}",
                        (("substituted_role", "out"),),
                    )
                )
            else:
                port(f"wish{i}", y, PortRole.GOAL)
        for blob in points:
            t.blobs[blob] = BlobRef(blob, f"{blob}.npy")
        for owner in learn:
            t.learnables[owner] = LearnableSpec(owner, "dirichlet", (owner,))
        t.agent = AgentSpec(
            "u",
            (BeliefBinding("state", ("state",), "initial", "z"),),
            "applied" if past else None,
            "actual0" if past else None,
        )
        return t, {k: v.astype(dtype) for k, v in points.items()}

    return builder


def _fields(n):
    return {
        "command": {"role": "action", "edges": ["u"], "data": "applied"},
        **{
            f"s{i}": {
                "role": "predicted_observation",
                "edges": [f"y{i}"],
                "data": f"actual{i}",
            }
            for i in range(n)
        },
    }


def test_optional_sensor_posteriors_and_atomic_feedback():
    fields = _fields(2)
    rules = {
        name: g.var(name).one_of([1]).penalize(nats=1).each_step(over=g.episode())
        for name in ("s0", "s1")
    }
    agent = RollingAgent(_windows(), 1, bindings=fields, goals=rules)
    _, arrays = _windows()(past=1, steps=1)
    q = arrays["d"].copy()
    for action, obs in [
        (1, {"s0": 1, "s1": 0}),
        (0, {"s1": 1}),
        (0, {"s0": 0, "s1": None}),
        (1, {}),
    ]:
        q = arrays["B"][action] @ q
        for y in obs.values():
            if y is not None:
                q *= arrays["A"][y]
        q /= q.sum()
        np.testing.assert_allclose(agent.observe(action, obs), q, atol=1e-10)
    before = agent._progress.state_dict()
    result = agent.last_filter_result
    for action, obs in [(0, {"s0": 0, "s1": 2}), (0, {"typo": 1}), (2, {}), (0, 1)]:
        with pytest.raises(ValueError):
            agent.observe(action, obs)
        assert agent._progress.state_dict() == before
        assert agent.last_filter_result is result and agent.tick == 4
        np.testing.assert_allclose(agent.belief, q, atol=1e-10)


def test_one_shared_dirichlet_counts_only_observed_emissions_and_all_transitions(
    tmp_path,
):
    priors = {"A": np.array([[8.0, 2.0], [2.0, 8.0]]), "B": np.full((2, 2, 2), 3.0)}
    agent = RollingAgent(
        _windows(learn=priors),
        1,
        bindings=_fields(2),
        learn=tuple(priors),
        priors=priors,
    )
    alpha = priors["A"].copy()
    for tick, obs in enumerate(({"s0": 0}, {"s1": 1}, {"s0": 1, "s1": 1}, {}), 1):
        q = agent.observe(tick % 2, obs)
        for y in obs.values():
            alpha[y] += q
        np.testing.assert_allclose(agent.counts, alpha, atol=1e-10)
        assert np.sum(agent.b_counts - priors["B"]) == pytest.approx(tick)
    checkpoint = tmp_path / "learn.npz"
    agent.checkpoint(checkpoint)
    with pytest.raises(ValueError):
        agent.observe(0, {"s0": 0, "s1": 2})
    compare = tmp_path / "after.npz"
    agent.checkpoint(compare)
    with np.load(checkpoint) as a, np.load(compare) as b:
        assert a.files == b.files
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])


def test_joint_goal_checkpoint_and_episode_boundary(tmp_path):
    baseline = g.var("s0").one_of([1])
    rules = {
        "action_cost": g.var("command")
        .one_of([1])
        .penalize(nats=2)
        .each_step(over=g.next_steps(4)),
        "spot": g.var("s1")
        .one_of([1])
        .prefer(miss_cost=0.7)
        .at_step(2, over=g.episode()),
    }
    monitors = {
        "visits": baseline.count(by="entry")
        .at_least(1)
        .allow()
        .per_window(over=g.next_steps(3))
    }

    def make():
        builder = _windows()
        return RollingAgent.from_templates(
            plan=builder(past=0, steps=1),
            filter=builder(past=1, steps=1),
            bindings=_fields(2),
            goals=rules,
            monitors=monitors,
        )

    a = make()
    a.observe(1, {"s0": 0})
    assert a.goal_records["action_cost"]["log_weight"] == -2
    assert dict(a.boundary().goals_due) == {"action_cost": 3, "spot": 1, "visits": 2}
    a.act()
    path = tmp_path / "continue.npz"
    a.checkpoint(path)
    b = make()
    b.restore(path)
    assert a.boundary() == b.boundary()
    assert a.goal_records == b.goal_records and a.act() == b.act()
    for action, obs in ((0, {}), (1, {"s0": 1, "s1": 1})):
        np.testing.assert_array_equal(a.observe(action, obs), b.observe(action, obs))
        assert a.goal_records == b.goal_records
    assert a.goal_records["spot"]["status"] == "unknown"
    assert a.goal_records["visits"]["status"] == "fulfilled"
    assert a.goal_records["action_cost"]["log_weight"] == -4
    a.reset_episode()
    assert a.last_episode_goal_records["action_cost"]["log_weight"] == -4
    assert a.goal_records["action_cost"]["ticks"] == 0
    b.checkpoint(path)
    with np.load(path) as saved:
        values = {k: saved[k] for k in saved.files}
    damaged = json.loads(values["rolling:program"].item())
    damaged["progress"]["ticks"] += 1
    np.savez(path, **{**values, "rolling:program": np.asarray(json.dumps(damaged))})
    before = a._progress.state_dict()
    with pytest.raises(ValueError, match="progress"):
        a.restore(path)
    assert a._progress.state_dict() == before


@pytest.mark.parametrize("n", [2, pytest.param(16, marks=pytest.mark.slow)])
def test_native_plan_matches_manual_joint_graph(n):
    rules = {
        f"sense{i}": g.var(f"s{i}").allow().each_step(over=g.episode())
        for i in range(n)
    }
    for name, value in (("bonus", 0.8), ("cost", -0.3)):
        rules[name] = (
            g.var("s0")
            .prefer_values({1: value}, otherwise=0)
            .each_step(over=g.episode())
        )
    agent = RollingAgent(
        _windows(n),
        1,
        bindings=dict(reversed(_fields(n).items())),
        goals=dict(reversed(rules.items())),
    )
    expected = RollingAgent(_windows(n, manual=True), 1)
    assert agent.act() == expected.act()
    assert len(agent.plan.arena.gfe_groups) >= 1
    native = agent.last_plan_result
    other = expected.last_plan_result
    np.testing.assert_allclose(
        native.free_energies[-1], other.free_energies[-1], atol=2e-9
    )
    actual = agent.plan.marginals(native.state)
    reference = expected.plan.marginals(other.state)
    for name in actual:
        np.testing.assert_allclose(actual[name], reference[name], atol=2e-9)
    full = {f"s{i}": i % 2 for i in range(n)}
    np.testing.assert_allclose(agent.observe(0, full), [0.62, 0.38], atol=1e-10)


def test_labeled_action_timing_closure_and_dynamic_plan():
    fields = _fields(2)
    action = g.var("command", labels={"left": 0, "right": 1})
    rule = action.one_of(["right"]).prefer(miss_cost=3).at_step(2, over=g.next_steps(3))
    agent = RollingAgent(_windows(), 1, bindings=fields, goals={"right_on_two": rule})

    def policy():
        agent.act()
        return np.asarray(agent.plan.marginals(agent.last_plan_result.state)["u"])

    np.testing.assert_allclose(policy(), [0.5, 0.5], atol=1e-8)
    agent.observe(0, observations={})
    np.testing.assert_allclose(
        policy(), np.exp([-3.0, 0.0]) / sum(np.exp([-3.0, 0.0])), atol=1e-8
    )
    agent.observe(1, {})
    assert agent.goal_records["right_on_two"]["log_weight"] == 0
    np.testing.assert_allclose(policy(), [0.5, 0.5], atol=1e-8)
    closed = agent.close_episode()
    for operation in (agent.act, lambda: agent.observe(0, {})):
        with pytest.raises(ValueError, match="closed"):
            operation()
    with pytest.raises(ValueError, match="unknown"):
        agent.reset_episode(baseline={"typo": 2})
    assert agent.goal_records == closed
    agent.reset_episode(baseline={"s0": 0})
    assert agent.last_episode_goal_records == closed
    assert agent.episode_tick == 0


def test_host_monitor_and_explicit_custom_boundary_and_binding_rejection(tmp_path):
    builder = _windows()
    plan, filt = builder(past=0, steps=1), builder(past=1, steps=1)
    p, f = plan[0].agent, filt[0].agent
    plan[0].agent = filt[0].agent = None
    fields = _fields(2)
    fields["flag"] = {"role": "monitor", "cardinality": 2}
    monitor = g.var("flag").one_of([1]).prefer(miss_cost=2).at_step(1, over=g.episode())
    a = RollingAgent.from_templates(
        plan=plan,
        filter=filt,
        plan_spec=p,
        filter_spec=f,
        bindings=fields,
        monitors={"boundary": monitor},
    )
    with pytest.raises(ValueError):
        a.observe(0, {"s0": 0, "flag": 4})
    assert a.tick == 0
    a.observe(0, {"flag": 0})
    assert a.goal_records["boundary"]["log_weight"] == -2
    assert not plan[0].agent and not filt[0].agent
    path = tmp_path / "model.npz"
    a.checkpoint(path)
    updated = {
        **fields,
        "s0": {**fields["s0"], "data": "actual1"},
        "s1": {**fields["s1"], "data": "actual0"},
    }
    b = RollingAgent.from_templates(
        plan=plan,
        filter=filt,
        plan_spec=p,
        filter_spec=f,
        bindings=updated,
        monitors={"boundary": monitor},
    )
    with pytest.raises(ValueError, match="identity"):
        b.restore(path)
    assert b.tick == 0
    with pytest.raises(ValueError, match="conflicting"):
        RollingAgent.from_templates(
            plan=plan,
            filter=filt,
            plan_spec=p,
            filter_spec=f,
            bindings={**fields, "s1": {**fields["s1"], "data": "actual0"}},
        )


def test_checkpoint_refuses_genuine_previous_episode_from_later_clock(tmp_path):
    a = RollingAgent(_windows(), 1, bindings=_fields(2))
    early = tmp_path / "early.npz"
    late = tmp_path / "late.npz"
    a.checkpoint(early)
    a.observe(1, {"s1": 1})
    a.reset_episode()
    a.checkpoint(late)
    with np.load(early) as src, np.load(late) as later:
        values = {k: src[k] for k in src.files}
        program = json.loads(values["rolling:program"].item())
        program["last_episode"] = json.loads(later["rolling:program"].item())[
            "last_episode"
        ]
    np.savez(early, **{**values, "rolling:program": np.asarray(json.dumps(program))})
    before = a.belief.copy()
    with pytest.raises(ValueError, match="committed clock"):
        a.restore(early)
    assert a.tick == 1 and a.episode_tick == 0
    np.testing.assert_array_equal(before, a.belief)


def test_empty_port_mapping_zero_support_float32():
    import jax

    builder = _windows(dtype=np.float32)
    plan, filt = builder(past=0, steps=1), builder(past=1, steps=1)
    for _, points in (plan, filt):
        points["d"] = np.array([1.0, 0.0], np.float32)
        points["B"] = np.stack([np.eye(2, dtype=np.float32)] * 2)
    with jax.enable_x64(False):
        a = RollingAgent.from_templates(plan=plan, filter=filt, bindings=_fields(2))
        np.testing.assert_array_equal(a.observe(0, {}), [1.0, 0.0])
        np.testing.assert_array_equal(a.observe(1, {"s0": None, "s1": 0}), [1.0, 0.0])
        a.act()
        assert np.isfinite(a.plan.bfe(a.last_plan_result.state))


def test_native_path_replans_from_committed_prefix_without_assuming_missing_state():
    rule = g.var("s0").one_of([1]).prefer(miss_cost=2).eventually(over=g.next_steps(2))

    def windows(*, past, steps):
        return _windows()(past=past, steps=steps)

    def bindings(plan, perception):
        assert plan.agent.action == "u" and perception.agent.action_port == "applied"
        return _fields(2)

    a = RollingAgent(windows, 1, bindings=bindings, goals={"visit": rule})
    assert a.forecast_cutoffs == {"visit": "window_exceeds_horizon"}
    a.act()
    assert a.goal_records["visit"]["ticks"] == 0
    a.observe(0, {})
    assert a.forecast_cutoffs == {}
    with pytest.raises(ValueError, match="forecast.joint"):
        a.act()
    assert a.tick == 1 and a.goal_records["visit"]["status"] == "pending"
    a.observe(0, {"s0": 1})
    assert a.goal_records["visit"]["status"] == "fulfilled"
    a.act()


def test_missing_field_keeps_joint_boolean_domain_and_validates_host_units():
    x = g.var("flag")
    all_labels = g.any_of(x.one_of(["off"]), x.one_of(["on"]))
    fields = _fields(2)
    fields["flag"] = {"role": "monitor", "labels": {"off": 0, "on": 1}}
    a = RollingAgent(
        _windows(),
        1,
        bindings=fields,
        monitors={"known": all_labels.allow().at_step(1, over=g.episode())},
    )
    a.observe(0, {})
    assert a.goal_records["known"]["status"] == "fulfilled"
    fields.update(
        {k: {"role": "monitor", "units": v} for k, v in (("a", "m"), ("b", "s"))}
    )
    rule = (g.var("a") - g.var("b")).near(0).allow().each_step(over=g.episode())
    with pytest.raises(ValueError, match="incompatible units"):
        RollingAgent(_windows(), 1, bindings=fields, monitors={"bad": rule})


def test_unreachable_at_activation_still_validated_at_construction():
    rule = g.var("command").one_of([1]).prefer(miss_cost=1, objective="gfe")
    with pytest.raises(ValueError, match="planning slice 1.*future.*GFE"):
        RollingAgent(
            _windows(),
            1,
            bindings=_fields(2),
            goals={"future": rule.at_step(10**18, over=g.episode())},
        )
    # Each declaration can be lowered alone. The conflict is their future
    # simultaneous assignment to the same generator, after the first real tick.
    conflicting = {
        "ordinary": g.var("s0").allow(objective="bfe").each_step(over=g.episode()),
        "epistemic": g.var("s0").allow(objective="gfe").at_step(2, over=g.episode()),
    }
    with pytest.raises(ValueError, match="conflicting roles or objectives"):
        RollingAgent(_windows(), 1, bindings=_fields(2), goals=conflicting)
