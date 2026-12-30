"""Exact application of a known control inside a learnable transition."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from cffg import Engine, RollingAgent, compile_template, goals as g, save_bundle
from cffg.kernels import conj
from cffg.agents.colony import Colony
from cffg.core import (FactorAxisMap, GaussianFilterSpec, GaussianPlanSpec, LearnableSpec,
                       PortRole, PortSpec, Template, VariableSpec, fan_out)
from cffg.core.serialize import structure_hash
from cffg.vm.learn import Learnables
from test_multiparent_gaussian import factor


def motor_window(plan, dim=2, controls=None):
    t = Template("forecast" if plan else "filter")
    a = {}
    if controls is None:
        controls = np.linspace(.6, .2, dim)[:, None]
    width = controls.shape[1]
    commands = ("drive",) if width == 1 else tuple(f"drive{i}" for i in range(width))
    for name, d in (("x", dim), ("u", width), ("next", dim), ("y", 1)):
        t.variables[name] = VariableSpec(name, dim=d)
    factor(t, a, "prior", "gaussian", {"out": "x"}, mean=np.zeros(dim), cov=np.eye(dim))
    matrix = np.column_stack((.8 * np.eye(dim), controls))
    factor(t, a, "motor", "gaussian_affine", {"out": "next", "x0": "x", "x1": "u"},
           matrix=matrix, offset=np.full(dim, .1), cov=.25 * np.eye(dim))
    factor(t, a, "sensor", "gaussian_linear", {"out": "y", "in": "next"},
           matrix=np.eye(1, dim), offset=[.1], cov=[[.2]])
    names = tuple(f"axis{i}" for i in range(dim))
    t.ports["reading"] = PortSpec("reading", "y", PortRole.DATA)
    if plan:
        factor(t, a, "action", "gaussian", {"out": "u"}, mean=np.zeros(width), cov=np.eye(width))
        t.agent = GaussianPlanSpec(names, "prior", commands, "u", tuple(range(width)), ("reading",))
    else:
        t.ports["applied"] = PortSpec("applied", "u", PortRole.DATA)
        t.agent = GaussianFilterSpec(names, "prior", commands, "next", "motor",
                                     None, "reading", control_port="applied")
    t.learnables["dynamics"] = LearnableSpec("dynamics", "mniw",
        ("motor/matrix", "motor/offset", "motor/cov"), () if plan else ("motor",))
    prior = conj.MNIW(np.column_stack((matrix, a["motor/offset"])), np.eye(dim + width + 1),
                       (dim + 3.) * a["motor/cov"], dim + 3.)
    return t, a, prior


def oracle(a, applied, reading):
    matrix = a["motor/matrix"]
    d = len(matrix)
    m = np.r_[a["motor/offset"] + matrix[:, -1] * applied, np.zeros(d), applied]
    cov = np.zeros((2*d + 1, 2*d + 1))
    cov[:d, :d] = a["motor/cov"] + matrix[:, :-1] @ matrix[:, :-1].T
    cov[:d, d:-1] = matrix[:, :-1]
    cov[d:-1, :d] = matrix[:, :-1].T
    cov[d:-1, d:-1] = np.eye(d)
    delta = reading - .1 - m[0]
    variance = cov[0, 0] + .2
    return (m + cov[0] * (delta / variance), cov - np.outer(cov[0], cov[0]) / variance,
            -multivariate_normal.logpdf(delta, cov=variance))


@pytest.mark.parametrize("dtype,schedule,dim", [
    (np.float64, "auto", 2), (np.float32, "flood", 2),
    pytest.param(np.float32, "auto", 20, marks=pytest.mark.slow),
])
def test_dense_joint_lag_correlation_and_exact_control(dtype, schedule, dim):
    with jax.enable_x64(dtype is np.float64):
        t, a, prior = motor_window(False, dim)
        e = Engine(compile_template(t, arrays=a), schedule=schedule)
        initial = e.init_state()
        result = e.run(e.bind_data(initial, {"reading": [.3], "applied": [-.7]}), 40, tol=1e-5)
        state = result.require_converged()
        for name in initial.params:
            np.testing.assert_array_equal(state.params[name], initial.params[name])
        mean, cov, energy = oracle(a, -.7, .3)
        stats = e.gaussian_node_stats(state, centered=True)["motor"]
        joint = np.block([[stats["cov_yy"], stats["cov_yx"]],
                          [stats["cov_yx"].T, stats["cov_xx"]]])
        assert np.all(joint[-1] == 0.)
        atol = 128 * dim * np.finfo(dtype).eps
        np.testing.assert_allclose(stats["mean"], mean, atol=atol)
        np.testing.assert_allclose(joint, cov, atol=atol)
        assert result.free_energies[-1] == pytest.approx(energy, abs=atol)
        raw = e.gaussian_node_stats(state)["motor"]
        np.testing.assert_allclose(raw["Syx"][:, -2], mean[:dim] * -.7, atol=atol)
        learning = Learnables(e, priors={"dynamics": prior})
        learning.accumulate(e, result)
        expected = prior.update_centered(mean[None], cov[None], np.ones(1))
        for key, value in learning.params["dynamics"].items():
            np.testing.assert_allclose(value, getattr(expected, key), atol=atol)


def test_motor_override_and_restart_write_both_windows(tmp_path):
    paths = [tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"]
    for path, plan in zip(paths, (True, False)):
        t, a, prior = motor_window(plan)
        learning = Learnables(Engine(compile_template(t, arrays=a)), priors={"dynamics": prior})
        save_bundle(path, t, a, learnables=learning)
    agent = RollingAgent.from_gaussian_bundles(*paths)
    preview = {"reading": [1.5]}
    first = agent.propose(preview)
    assert first.command[0] > 0.
    agent.observe([-.7], [.3], tick=0)
    mean, cov, _ = oracle(a, -.7, .3)
    expected = prior.update_centered(mean[None], cov[None], np.ones(1))
    np.testing.assert_allclose(agent.learnables.params["dynamics"]["m"], expected.m, atol=1e-10)
    agent.checkpoint(tmp_path / "motor.npz")
    revived = RollingAgent.from_gaussian_bundles(*paths)
    revived.restore(tmp_path / "motor.npz")
    np.testing.assert_allclose(agent.propose(preview).command, revived.propose(preview).command)
    for item in (agent, revived):
        for eng in (item.plan, item.filter):
            current = item.learnables.write(eng, eng.init_state().params)
            group = next(g for g in eng.arena.gauss_groups if "motor" in g.members)
            np.testing.assert_allclose(current[dict(group.parameter_paths)["A"]][0], expected.m[:, :-1], atol=1e-10)
        item.observe([.4], None, tick=1)
        assert item.learnables.params["dynamics"]["nu"] == expected.nu


@pytest.mark.parametrize("order", [(1, 0), (2, 0, 1)])
def test_motor_permutation_preserves_public_commands_and_learning(tmp_path, order):
    controls = np.array([[.6, -.4, .8], [.2, .7, -.1]])[:, :len(order)]
    paths = [tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"]
    moved = [path.with_name("moved-" + path.name) for path in paths]
    for i, plan in enumerate((True, False)):
        t, a, prior = motor_window(plan, controls=controls)
        learning = Learnables(Engine(compile_template(t, arrays=a)), priors={"dynamics": prior})
        save_bundle(paths[i], t, a, learnables=learning)
        edit = FactorAxisMap(t).permute("u", order, a, priors=learning.initial_params)
        restored = FactorAxisMap(edit.template).permute("u", np.argsort(order), edit.arrays)
        assert structure_hash(restored.template) == structure_hash(t)
        engine = Engine(compile_template(edit.template, arrays=edit.arrays))
        save_bundle(moved[i], edit.template, edit.arrays, learnables=Learnables(engine, edit.priors))

    original = RollingAgent.from_gaussian_bundles(*paths)
    permuted = RollingAgent.from_gaussian_bundles(*moved)
    preview = {"reading": [1.5]}
    np.testing.assert_allclose(permuted.propose(preview).command, original.propose(preview).command)
    for agent in (original, permuted):
        agent.observe([-.7, .2, .4][:len(order)], [.3], tick=0)
    for got, expected in zip(permuted.belief, original.belief, strict=True):
        np.testing.assert_allclose(got, expected, atol=1e-10)
    expected = FactorAxisMap(t).permute("u", order, a, posteriors=original.learnables.params)
    for key, value in expected.posteriors["dynamics"].items():
        np.testing.assert_allclose(permuted.learnables.params["dynamics"][key], value, atol=1e-10)
    np.testing.assert_allclose(permuted.propose(preview).command, original.propose(preview).command)


@pytest.mark.parametrize("move_plan", [False, True])
def test_shared_motor_rejects_different_column_orders_even_with_symmetric_prior(tmp_path, move_plan):
    paths = [tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"]
    for path, plan in zip(paths, (True, False), strict=True):
        t, a, _ = motor_window(plan, controls=np.eye(2))
        if plan and move_plan:
            t, _ = fan_out(t, "u", 1)
            assert t.factors["motor"].edges["x1"] != t.agent.action
        if plan == move_plan:
            edit = FactorAxisMap(t).permute("u", (1, 0), a)
            t, a = edit.template, edit.arrays
        engine = Engine(compile_template(t, arrays=a))
        learning = Learnables(engine, {"dynamics": conj.vague_mniw(2, 4)})
        save_bundle(path, t, a, learnables=learning)
    with pytest.raises(ValueError, match="dynamics.*command order"):
        RollingAgent.from_gaussian_bundles(*paths)


def test_filter_only_motor_can_use_its_own_command_order(tmp_path):
    paths = [tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"]
    t, a, _ = motor_window(True, controls=np.eye(2))
    t.learnables.clear()
    save_bundle(paths[0], t, a)
    t, a, prior = motor_window(False, controls=np.eye(2))
    original = Learnables(Engine(compile_template(t, arrays=a)), {"dynamics": prior})
    edit = FactorAxisMap(t).permute("u", (1, 0), a, priors=original.initial_params)
    engine = Engine(compile_template(edit.template, arrays=edit.arrays))
    learning = Learnables(engine, edit.priors)
    save_bundle(paths[1], edit.template, edit.arrays, learnables=learning)
    agent = RollingAgent.from_gaussian_bundles(*paths)
    agent.propose({"reading": [1.]})
    agent.observe([.7, -.3], None, tick=0)
    np.testing.assert_allclose(agent.belief[0], [.8, -.2], atol=1e-10)


@pytest.mark.parametrize("order,projected", [((1, 0), False), ((2, 0, 1), False), ((2, 0, 1), True)])
def test_action_goal_uses_public_coordinates_for_planning_and_feedback(tmp_path, order, projected):
    width = len(order)
    controls = np.array([[.6, -.4, .8], [.2, .7, -.1]])[:, :width]
    paths = [tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"]
    for path, plan in zip(paths, (True, False), strict=True):
        t, a, prior = motor_window(plan, controls=controls)
        learning = Learnables(Engine(compile_template(t, arrays=a)), {"dynamics": prior})
        edit = FactorAxisMap(t).permute("u", order, a, priors=learning.initial_params)
        engine = Engine(compile_template(edit.template, arrays=edit.arrays))
        save_bundle(path, edit.template, edit.arrays, learnables=Learnables(engine, edit.priors))

    action = g.var("act")
    if projected:
        h, target, cov = np.array([[2., 0., -1.]]), np.array([.6]), np.array([[.25]])
        rule = (2 * action[0] - action[2]).near(.6).prefer(sd=.5, objective="bfe")
    elif width == 2:
        h, target, cov = np.eye(2), np.array([.6, -.4]), .25 * np.eye(2)
        rule = action.near(target).prefer(sd=.5, objective="bfe")
    else:
        h = np.eye(width)
        target = np.array([.6, -.4, .2])
        cov = np.array([[.25, .08, .01], [.08, .5, .03], [.01, .03, .35]])
        rule = action.near(target).prefer(cov=cov, objective="bfe")
    bindings = {"act": {"role": "action", "edges": ("u",)},
                "sensor": {"role": "predicted_observation", "data": "reading"}}
    agent = RollingAgent.from_gaussian_bundles(*paths, bindings=bindings, goals={"trim": rule})
    decision = agent.propose({"reading": [.9]})

    # Independent joint Gaussian for the preview and the public command target.
    design = np.vstack((controls[0], h))
    noise = np.zeros((len(target) + 1, len(target) + 1))
    noise[0, 0] = .8**2 + .25 + .2
    noise[1:, 1:] = cov
    innovation = np.r_[.9 - .2, target]
    variance = noise + design @ design.T
    expected = design.T @ np.linalg.solve(variance, innovation)
    np.testing.assert_allclose(decision.command, expected, atol=1e-9)
    assert decision.free_energy == pytest.approx(-multivariate_normal.logpdf(innovation, cov=variance))
    applied = np.array([-.3, .2, .6])[:width]
    agent.observe(applied, {"sensor": [.1]}, tick=0)
    delta = h @ applied - target
    assert agent.goal_records["trim"]["log_weight"] == pytest.approx(-.5 * delta @ np.linalg.solve(cov, delta))


def test_motor_port_requires_the_same_command_names(tmp_path):
    paths = [tmp_path / "plan.cffgz", tmp_path / "filter.cffgz"]
    for path, plan in zip(paths, (True, False), strict=True):
        t, a, _ = motor_window(plan, controls=np.eye(2))
        t.learnables.clear()
        if not plan:
            t.agent = replace(t.agent, commands=("drive1", "unknown"))
        save_bundle(path, t, a)
    with pytest.raises(ValueError, match="command names"):
        RollingAgent.from_gaussian_bundles(*paths)


@pytest.mark.slow
def test_distinct_control_batch():
    t, a, _ = motor_window(False)
    colony = Colony()
    values = [.6, -.8, 0.]
    ids = [colony.spawn(t, a, observations={"applied": [v], "reading": [.4]}) for v in values]
    results = colony.run(30, tol=1e-7)
    engine = next(iter(colony.engines.values()))
    for i, value in zip(ids, values):
        mean = engine.gaussian_marginal(results[i].require_converged(), "next")[0]
        np.testing.assert_allclose(mean, oracle(a, value, .4)[0][:2], atol=1e-8)
