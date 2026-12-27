"""Regime-conditioned histories, a switching reader and a known applied command."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.special import softmax
from scipy.stats import norm

from cffg import RollingAgent, save_bundle, neural_mean, set_params
from cffg.core import (BoundaryFactorization as Boundary, FunctionSpec, MomentProjection,
                       RegimeSpec, VariableSpec, moment_matching)
from cffg.vm.runtime_types import _replace
from test_controlled_affine import motor_window
from test_multiparent_gaussian import factor


def regime_window(plan, mode=Boundary.JOINT, *, transition=None, dim=1):
    t, a, _ = motor_window(plan, dim)
    t.learnables.clear()
    a["motor/offset"] *= 0
    t.variables["s"] = VariableSpec("s", cardinality=2)
    factor(t, a, "modes", "categorical", {"out": "s"}, statistic=[.5, .5])
    if plan:
        factor(t, a, "prior", "gaussian_mixture", {"out": "x", "selector": "s"},
               mean=np.array([[-1.5], [1.5]]) @ np.eye(1, dim), cov=[.2 * np.eye(dim)] * 2)
    else:
        t.variables["following"] = VariableSpec("following", cardinality=2)
        factor(t, a, "switch", "matrix_cat", {"in": "s", "out": "following"},
               matrix=[[.8, .3], [.2, .7]] if transition is None else transition)
        factor(t, a, "sensor", "gaussian_mixture_linear",
               {"in": "next", "out": "y", "selector": "following"},
               matrix=[np.eye(1, dim)] * 2, offset=[[-.5], [.5]], cov=[[[.2]]] * 2)
    t.agent = replace(t.agent, regime=RegimeSpec("modes", mode, None if plan else "switch"))
    return t, a


def setup_agent(tmp_path, *, mode=Boundary.JOINT, **options):
    paths = tmp_path / "plan", tmp_path / "filter"
    for path, plan in zip(paths, (True, False)):
        t, a = regime_window(plan, mode, **options)
        save_bundle(path, t, a)
    return RollingAgent.from_gaussian_bundles(*paths, tol=1e-6)


def histories(paths, command, reading):
    # Independent scalar Kalman updates, retaining the complete history.
    rows = []
    for i, p, m, v in paths:
        for j, offset in enumerate((-.5, .5)):
            mass = p * ((.8, .3), (.2, .7))[j][i]
            mean, variance = .8 * m + .6 * command, .64 * v + .25
            if reading is not None:
                error = reading - offset - mean
                mass *= norm.pdf(error, scale=np.sqrt(variance + .2))
                mean += variance * error / (variance + .2)
                variance *= .2 / (variance + .2)
            rows.append((j, mass, mean, variance))
    z = sum(row[1] for row in rows)
    return [(j, p / z, m, v) for j, p, m, v in rows], -np.log(z)


def merge(paths):
    merged = []
    for j in range(2):
        group = [r for r in paths if r[0] == j]
        mass = sum(r[1] for r in group)
        m = sum(r[1] * r[2] for r in group) / mass
        v = sum(r[1] * (r[3] + (r[2] - m)**2) for r in group) / mass
        merged.append((j, mass, m, v))
    return merged


def projected_action(rows):
    mean = sum(p * m for _, p, m, v in rows)
    variance = sum(p * (v + (m - mean)**2) for _, p, m, v in rows)
    return -.6 * .8 * mean / (.64 * variance + .25 + .2 + .36)


def exact_action(rows):
    terms, commands = [], []
    for _, p, m, v in rows:
        den = .64 * v + .25 + .2 + .36
        terms.append(np.log(p) + norm.logpdf(.8 * m, scale=np.sqrt(den)))
        commands.append(-.6 * .8 * m / den)
    return softmax(terms) @ commands


@pytest.mark.parametrize("x64", [True, False])
def test_hidden_opposites_restart_and_two_step_projection(tmp_path, x64):
    with jax.enable_x64(x64):
        agent = setup_agent(tmp_path)
        first = agent.propose({"reading": [.1]})
        assert first.approximation == "imm_one_step_history_merge"
        tol = 3e-5 if not x64 else 2e-8
        np.testing.assert_allclose(first.command, 0, atol=tol)
        initial = [(0, .5, -1.5, .2), (1, .5, 1.5, .2)]
        paths, evidence = histories(initial, -.2, 1.7)
        agent.observe([-.2], [1.7], tick=0)
        merged = merge(paths)
        np.testing.assert_allclose(agent.filter_energy, evidence, atol=tol)
        np.testing.assert_allclose(agent.regime_belief.probabilities, [r[1] for r in merged], atol=tol)
        np.testing.assert_allclose(agent.regime_belief.means[:, 0], [r[2] for r in merged], atol=tol)
        next_command = agent.propose({"reading": [.1]}).command
        assert next_command[0] < -.5
        checkpoint = tmp_path / "hidden.npz"
        agent.checkpoint(checkpoint)
        other = setup_agent(tmp_path)
        other.restore(checkpoint)
        for item in (agent, other):
            np.testing.assert_array_equal(item.propose({"reading": [.1]}).command, next_command)
            item.observe([.35], [-.9], tick=1)
        approx, _ = histories(merged, .35, -.9)
        exact, _ = histories(paths, .35, -.9)
        command = agent.propose({"reading": [.1]}).command
        np.testing.assert_array_equal(command, other.propose({"reading": [.1]}).command)
        np.testing.assert_allclose(command, projected_action(approx), atol=tol)
        assert abs(projected_action(approx) - projected_action(exact)) < .01
        assert abs(command[0] - exact_action(exact)) < .1
        agent.observe([0.], None, tick=2)
        agent.reset_episode()
        agent.propose({"reading": [.1]})
        agent.observe([-.2], [-1.7], tick=3)
        assert agent.propose({"reading": [.1]}).command[0] > .5


@pytest.mark.parametrize("mode", [Boundary.JOINT, Boundary.MEAN_FIELD])
def test_sparse_dropout_and_factorization(tmp_path, mode):
    agent = setup_agent(tmp_path, mode=mode, transition=[[1., 1.], [0., 0.]])
    initial = agent.regime_belief
    if mode is Boundary.MEAN_FIELD:
        np.testing.assert_array_equal(initial.means, 0.)
        np.testing.assert_allclose(initial.covariances, 2.45)
    agent.propose({"reading": [.1]})
    agent.observe([.3], None, tick=0)
    np.testing.assert_array_equal(agent.regime_belief.probabilities, [1., 0.])
    np.testing.assert_allclose(agent.belief[0], [.18], atol=1e-7)
    assert np.isfinite(agent.filter_energy)
    agent.checkpoint(tmp_path / "cut")
    other = setup_agent(tmp_path, mode=Boundary.MEAN_FIELD if mode == Boundary.JOINT else Boundary.JOINT,
                        transition=[[1., 1.], [0., 0.]])
    with pytest.raises(ValueError, match="incompatible"):
        other.restore(tmp_path / "cut")


def nonlinear_window(plan, method, neural, dim=1):
    t, a, _ = motor_window(plan, dim)
    t.learnables.clear()
    t.variables["latent"] = VariableSpec("latent", dim=dim)
    t.factors["motor"].edges["x0"] = "latent"
    if neural:
        spec = neural_mean((dim, dim, dim), method=method)
        params = np.tile(np.r_[np.eye(dim).ravel(), np.zeros(dim)], 2)
    else:
        spec = FunctionSpec("cffg.mean.cubic", "1.0.0", method=method)
        params = [.05]
    factor(t, a, "motion", "gaussian_nonlinear", {"in": "x", "out": "latent"},
           parameters=params, cov=.2 * np.eye(dim))
    t.factors["motion"] = replace(t.factors["motion"], function=spec)
    t.constraints.append(moment_matching("motion", "in", MomentProjection.GAUSSIAN))
    return t, a


@pytest.mark.slow
@pytest.mark.parametrize("x64,method,neural", [
    (False, "linearization", False), (True, "sigma_point", False),
    (True, "linearization", True), (False, "sigma_point", True),
])
def test_nonlinear_direct_override_and_checkpoint(tmp_path, x64, method, neural):
    with jax.enable_x64(x64):
        paths = [tmp_path / "plan", tmp_path / "filter"]
        for path, plan in zip(paths, (True, False)):
            save_bundle(path, *nonlinear_window(plan, method, neural))
        agent = RollingAgent.from_gaussian_bundles(*paths, tol=1e-6)
        for tick, u in enumerate((-.3, .2)):
            proposal = agent.propose({"reading": [.35]})
            assert np.isfinite(proposal.free_energy) and not np.isclose(proposal.command[0], u)
            if tick:
                agent.checkpoint(tmp_path / "state.npz")
                other = RollingAgent.from_gaussian_bundles(*paths, tol=1e-6)
                other.restore(tmp_path / "state.npz")
                np.testing.assert_array_equal(other.propose({"reading": [.35]}).command, proposal.command)
            engine = agent.filter
            m, c = agent.belief
            state = engine.init_state()
            params = set_params(engine, state.params, {"prior": {"mean": m, "cov": c}})
            data = {"reading": [.2], "applied": [u]}
            direct = engine.run(engine.bind_data(_replace(state, params=params), data), 100, tol=1e-6)
            expected = engine.gaussian_marginal(direct.require_converged(), "next")
            actual = agent.observe([u], [.2], tick=tick)
            assert np.isfinite(agent.filter_energy)
            np.testing.assert_allclose(agent.filter_energy, direct.free_energies[-1])
            for left, right in zip(actual, expected):
                np.testing.assert_allclose(left, right, atol=1e-6)
            if tick:
                for left, right in zip(actual, other.observe([u], [.2], tick=tick)):
                    np.testing.assert_allclose(left, right, atol=1e-6)


@pytest.mark.slow
def test_ten_dimensional_mode_conditionals(tmp_path):
    agent = setup_agent(tmp_path, dim=10)
    decision = agent.propose({"reading": [.1]})
    assert decision.approximation == "imm_one_step_history_merge"
    agent.observe([.1], [.2], tick=0)
    assert np.linalg.eigvalsh(agent.regime_belief.covariances).min() > 0
