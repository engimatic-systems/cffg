"""Native Gaussian and known-selector feedback with named optional sensors."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from cffg import Engine, RollingAgent, goals as g, save_bundle
from cffg.kernels import conj
from cffg.compiler import compile_template
from cffg.core import (
    BlobRef, FactorSpec, LearnableSpec, ModelError, PortRole, PortSpec, VariableSpec,
    fan_out, observe_interior, validate,
)
from cffg.vm.learn import Learnables
from test_gaussian_agent import window as affine_window
from test_hybrid_rolling_agent import window as hybrid_window


def _windows(root, *, learning=False, hybrid=False):
    paths = root / "plan.cffgz", root / "filter.cffgz"
    templates, points = [], []
    for plan, path in zip((True, False), paths, strict=True):
        if hybrid:
            model, arrays = hybrid_window(plan, habit=(.8, .2), learning=False)
            state, first, offset = "x1", "readout", "offset"
        else:
            model, arrays = affine_window(plan)
            state = "next"
            first, offset = "sensor", "z"
        model, (branch,) = fan_out(model, state, 1)
        del model.ports[branch]
        model.variables["second_y"] = VariableSpec("second_y", dim=1)
        roles = {"matrix": "H", "offset": offset, "cov": "R"}
        if not learning:
            roles = {**roles, "matrix": "H_b"}
            arrays["H_b"] = np.roll(arrays["H"], 1, axis=1)
            model.blobs["H_b"] = BlobRef("H_b", "H_b.npy")
        model.factors["second_sensor"] = FactorSpec(
            "second_sensor", "gaussian_linear",
            {"in": branch, "out": "second_y"}, param_blobs=roles,
        )
        if plan:
            del model.ports[model.agent.preview_ports[0]]
            arrays["base_mean"] = np.zeros(1)
            arrays["base_cov"] = np.full((1, 1), 3.)
            for blob in ("base_mean", "base_cov"):
                model.blobs[blob] = BlobRef(blob, blob + ".npy")
            for edge in ("y", "second_y"):
                model.factors[f"base_{edge}"] = FactorSpec(
                    f"base_{edge}", "gaussian", {"out": edge},
                    param_blobs={"mean": "base_mean", "cov": "base_cov"},
                )
            model.agent = replace(model.agent, preview_ports=())
        else:
            model.ports["second"] = PortSpec("second", "second_y", PortRole.DATA)
        learner = None
        if learning and not plan:
            model.learnables["emission"] = LearnableSpec(
                "emission", "mniw", ("H", offset, "R"), (first, "second_sensor"),
            )
            dim = arrays["H"].shape[1] + 1
            prior = conj.MNIW(
                np.column_stack((arrays["H"], arrays[offset])),
                np.eye(dim), 4 * arrays["R"], 4.,
            )
            learner = Learnables(Engine(compile_template(model, arrays=arrays)),
                                 priors={"emission": prior})
        save_bundle(path, model, arrays, learnables=learner)
        templates.append(model)
        points.append(arrays)
    bindings = {
        "a": {"role": "predicted_observation", "edges": ["y"],
              "generators": [("readout" if hybrid else "sensor", "out")],
              "data": templates[1].agent.observation_port},
        "b": {"role": "predicted_observation", "edges": ["second_y"], "data": "second",
              "generators": [("second_sensor", "out")]},
    }
    return paths, bindings, points


def _preferences():
    return {
        "charge_a": g.var("a").near(.8).prefer(sd=.5, objective="bfe"),
        "charge_b": g.var("b").near(-.3).prefer(sd=.7, objective="bfe"),
    }


@pytest.mark.parametrize("use_x64", [False, True])
def test_two_goals_share_one_plan_and_partial_inputs_match_kalman(tmp_path, use_x64):
    with jax.enable_x64(use_x64):
        paths, bindings, (plan, filt) = _windows(tmp_path)
        preferences = _preferences()
        agent = RollingAgent.from_gaussian_bundles(*paths, bindings=bindings, goals=preferences)
        reversed_agent = RollingAgent.from_gaussian_bundles(
            *paths, bindings=dict(reversed(tuple(bindings.items()))),
            goals=dict(reversed(tuple(preferences.items()))),
        )
        decision = agent.propose({})
        expected_decision = reversed_agent.propose({})
        np.testing.assert_array_equal(decision.command, expected_decision.command)
        assert decision.free_energy == expected_decision.free_energy
        h = np.vstack((plan["H"], plan["H_b"]))
        hp = h @ plan["A"]
        requested_var = np.array([.5**2, .7**2])
        goal_var = 1. / (1. / requested_var + 1. / plan["base_cov"][0, 0])
        innovation = hp @ plan["P"] @ hp.T + h @ plan["Q"] @ h.T + np.diag(
            plan["R"][0, 0] + goal_var
        )
        delta = np.array([.8, -.3]) / requested_var * goal_var
        expected = (plan["P"] @ hp.T @ np.linalg.solve(innovation, delta))[2:]
        energy = .5 * (
            2 * np.log(2 * np.pi) + np.linalg.slogdet(innovation)[1]
            + delta @ np.linalg.solve(innovation, delta)
        )
        np.testing.assert_allclose(decision.command, expected, atol=3e-6)
        np.testing.assert_allclose(decision.free_energy, energy, atol=3e-6)

        mean, cov = filt["m"], filt["P"]
        for tick, readings in enumerate(({"a": [.5], "b": [-.2]}, {"b": [0.]}, {})):
            agent.propose({})
            applied = np.array([.1 - .2 * tick])
            mean = filt["A"] @ mean + filt["B"] @ applied
            cov = filt["A"] @ cov @ filt["A"].T + filt["Q"]
            if readings:
                h = np.vstack([filt["H"] if channel == "a" else filt["H_b"]
                               for channel in readings])
                innovation = h @ cov @ h.T + np.eye(len(h)) * filt["R"][0, 0]
                gain = np.linalg.solve(innovation, h @ cov).T
                mean = mean + gain @ (np.ravel(list(readings.values())) - h @ mean)
                cov = cov - gain @ h @ cov
            actual = agent.observe(applied, readings, tick=tick)
            np.testing.assert_allclose(actual[0], mean, atol=3e-6)
            np.testing.assert_allclose(actual[1], cov, atol=3e-6)
        assert agent.tick == agent.episode_tick == 3


def test_shared_mniw_pools_only_the_observed_sources(tmp_path, monkeypatch):
    paths, bindings, (_, filt) = _windows(tmp_path, learning=True)
    agent = RollingAgent.from_gaussian_bundles(*paths, bindings=bindings, goals=_preferences())
    selections = []
    accumulate = agent.learnables.accumulate

    def record_sources(engine, result, *, exclude_sources=()):
        selections.append(exclude_sources)
        accumulate(engine, result, exclude_sources=exclude_sources)

    monkeypatch.setattr(agent.learnables, "accumulate", record_sources)
    mean, cov = filt["m"], filt["P"]
    m = np.column_stack((filt["H"], filt["z"]))
    lam, psi, nu = np.eye(4), 4 * filt["R"], 4.
    restored = None
    for tick, readings in enumerate(({"a": [.2]}, {"b": [-.6]}, {"a": [.3], "b": [0.]}, {})):
        agent.propose({})
        applied = np.array([.1])
        mean = filt["A"] @ mean + filt["B"] @ applied
        cov = filt["A"] @ cov @ filt["A"].T + filt["Q"]
        if readings:
            y = np.ravel(list(readings.values()))
            h = np.repeat(m[:, :-1], len(y), axis=0)
            gain = np.linalg.solve(h @ cov @ h.T + np.eye(len(y)) * psi[0, 0] / nu, h @ cov).T
            mean = mean + gain @ (y - h @ mean - m[0, -1])
            cov = cov - gain @ h @ cov
            x = np.r_[mean, 1.]
            xx = np.outer(x, x)
            xx[:-1, :-1] += cov
            next_lam = lam + len(y) * xx
            next_m = np.linalg.solve(next_lam, (m @ lam + y.sum() * x).T).T
            psi = psi + y @ y + m @ lam @ m.T - next_m @ next_lam @ next_m.T
            m, lam, nu = next_m, next_lam, nu + len(y)
        actual = agent.observe(applied, readings, tick=tick)
        np.testing.assert_allclose(actual[0], mean, atol=3e-6)
        np.testing.assert_allclose(actual[1], cov, atol=3e-6)
        posterior = agent.learnables.params["emission"]
        for key, expected in {"m": m, "lam": lam, "psi": psi, "nu": nu}.items():
            np.testing.assert_allclose(posterior[key], expected, atol=3e-6)
        if tick == 2:
            path = tmp_path / "learned.npz"
            agent.checkpoint(path)
            restored = RollingAgent.from_gaussian_bundles(*paths, bindings=bindings, goals=_preferences())
            restored.restore(path)
        elif restored is not None:
            restored.propose({})
            replay = restored.observe(applied, readings, tick=tick)
            for lhs, rhs in zip(actual, replay, strict=True):
                np.testing.assert_array_equal(lhs, rhs)
            for key, expected in posterior.items():
                np.testing.assert_array_equal(restored.learnables.params["emission"][key], expected)
            assert restored.goal_records == agent.goal_records
    assert posterior["nu"] == 8.
    assert selections == [("second_sensor",), ("sensor",), ()]


def test_hybrid_retry_and_checkpoint_keep_actual_action_and_missing_masks(tmp_path, monkeypatch):
    paths, bindings, _ = _windows(tmp_path, hybrid=True)
    labels = {"left": 0, "right": 1}
    bindings["actual"] = {"role": "action", "data": "action"}
    bindings["alarm"] = {"role": "monitor", "dim": 1}
    window = g.next_steps(3)
    preferences = _preferences()
    preferences["charge_a"] = preferences["charge_a"].each_step(over=window)
    preferences["charge_b"] = preferences["charge_b"].at_step(2, over=window)
    right = g.var("actual", labels=labels).one_of({"right"})
    monitors = {
        "actual_right": right.allow().at_step(1, over=window),
        "alarm_seen": g.var("alarm").at_least(1).allow().eventually(over=window),
    }
    options = dict(bindings=bindings, goals=preferences, monitors=monitors, select="sample")
    agent = RollingAgent.from_gaussian_bundles(*paths, seed=23, **options)
    proposal = agent.propose({})
    first_layout = agent.plan
    applied = 1 - proposal.command
    initial = agent.belief
    records = agent.goal_records
    with pytest.raises(ValueError, match="invalid b"):
        agent.observe(applied, {"alarm": 1., "a": [0.], "b": [0., 2.]}, tick=0)
    assert agent._pending.feedback is None
    assert agent.goal_records == records and agent.tick == 0
    for after, before in zip(agent.belief, initial, strict=True):
        np.testing.assert_array_equal(after, before)

    def fail(*_args):
        raise ValueError("injected filter failure")

    with monkeypatch.context() as fault:
        fault.setattr(agent, "_run", fail)
        with pytest.raises(ValueError, match="injected filter"):
            agent.observe(applied, {"a": [0.], "alarm": 1.}, tick=0)
    assert agent.goal_records == records
    path = tmp_path / "pending.npz"
    agent.checkpoint(path)
    restored = RollingAgent.from_gaussian_bundles(*paths, seed=7, **options)
    restored.restore(path)
    assert restored.propose({}).command == proposal.command
    with pytest.raises(ValueError, match="feedback changed"):
        restored.observe(applied, {"a": [0.], "alarm": 0.}, tick=0)
    with pytest.raises(ValueError, match="feedback changed"):
        restored.observe(applied, {"a": [0.], "b": [0.], "alarm": 1.}, tick=0)
    for runtime in (agent, restored):
        runtime.observe(applied, {"b": None, "alarm": 1., "a": [0.]}, tick=0)
    assert restored.goal_records == agent.goal_records
    assert agent.goal_records["actual_right"]["status"] == ("fulfilled" if applied else "violated")
    assert agent.goal_records["alarm_seen"]["status"] == "fulfilled"
    assert agent.goal_records["charge_b"]["status"] == "pending"

    agent.checkpoint(path)
    restored.restore(path)
    changed = dict(bindings, a={**bindings["a"], "data": "second"},
                   b={**bindings["b"], "data": bindings["a"]["data"]})
    other = RollingAgent.from_gaussian_bundles(*paths, **dict(options, bindings=changed))
    with pytest.raises(ValueError, match="incompatible Gaussian agent checkpoint"):
        other.restore(path)
    next_decision, restored_decision = (runtime.propose({}) for runtime in (agent, restored))
    assert next_decision.command == restored_decision.command
    np.testing.assert_array_equal(next_decision.probabilities, restored_decision.probabilities)
    assert agent.plan is not first_layout
    for runtime in (agent, restored):
        runtime.observe(0, observations={"b": [0.], "a": [.8]}, tick=1)
    assert restored.goal_records == agent.goal_records
    assert agent.goal_records["charge_b"]["log_weight"] == pytest.approx(-.5 * (.3/.7)**2)
    assert agent.goal_records["charge_a"]["log_weight"] == pytest.approx(-.5 * (.8/.5)**2)
    for lhs, rhs in zip(agent.belief, restored.belief, strict=True):
        np.testing.assert_array_equal(lhs, rhs)

    assert agent._planning_engine(agent._progress) is first_layout
    agent.close_episode()
    with pytest.raises(ValueError, match="reset"):
        agent.propose({})
    closed = agent.goal_records
    agent.reset_episode(baseline={"alarm": 0.})
    agent.checkpoint(path)
    restored.restore(path)
    assert restored.last_episode_goal_records == closed
    assert restored.episode_tick == 0 and restored.tick == 2


def test_additional_sensor_cannot_clamp_the_carried_gaussian(tmp_path):
    paths, _, _ = _windows(tmp_path)
    with pytest.raises(ValueError, match="named bindings are required"):
        RollingAgent.from_gaussian_bundles(*paths)
    model, _ = affine_window(False)
    spec, model.agent = model.agent, None
    model, extra = observe_interior(model, "next")
    model.agent = spec
    with pytest.raises(ModelError, match=f"observation {extra!r} clamps posterior"):
        validate(model)


def test_out_of_horizon_goal_is_checked_before_a_real_tick(tmp_path):
    paths, bindings, _ = _windows(tmp_path)
    goal = g.var("a").between(-1., 1.).allow(objective="bfe").at_step(2, over=g.episode())
    with pytest.raises(ValueError, match="Gaussian BFE supports symmetric quadratic"):
        RollingAgent.from_gaussian_bundles(*paths, bindings=bindings, goals={"delayed_band": goal})
