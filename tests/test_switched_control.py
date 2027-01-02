"""Roll applied DATA through the shared regime boundary and a component MNIW owner."""

from math import fsum

import jax
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from cffg import RollingAgent
from cffg.vm.learn import Learnables
from cffg.vm.runtime_types import RunStatus
from switched_affine_fixture import bundles


def _posterior(u, reading, masses, gains):
    y = np.asarray(gains) * u
    delta = reading - y
    p = masses * norm.pdf(delta)
    means = np.stack((y + .5 * delta, .5 * delta, np.full(len(p), u)), axis=1)
    covariance = np.array([[.25, .25, 0.], [.25, .75, 0.], [0., 0., 0.]])
    return p / p.sum(), means, covariance, -np.log(p.sum())


def _proposal(weights, state, variance, models):
    # Conditional covariance of the action and next reading is the gain B.
    a, b, c = np.stack([m.m[0] for m in models]).T
    noise = np.array([m.psi[0, 0] / m.nu for m in models])
    residual = 1. - a * state - c
    var = variance * a**2 + b**2 + noise + .5
    joint = weights * norm.pdf(residual, scale=np.sqrt(var))
    return joint @ (residual * b / var) / joint.sum(), -np.log(joint.sum())


def _bounded_oracle(masses, gains):
    # x and the process and observation noises give a total variance of 1.
    def density(u):
        return norm.pdf(u) * (norm.pdf(1. - np.asarray(u)[..., None] * gains) @ masses)

    z = quad(density, -1., 1.)[0]
    command = quad(lambda u: u * density(u), -1., 1.)[0] / z
    grid = np.linspace(-1., 1., 1001)
    return command, -np.log(z), grid[density(grid).argmax()]


@pytest.mark.parametrize("x64", [True, pytest.param(False, marks=pytest.mark.slow)])
def test_bounded_action_reversal_matches_truncation_and_grid(tmp_path, x64):
    gains = np.array([1., -1., 0.])
    commands = []
    with jax.enable_x64(x64):
        tol = 3e-6 if x64 else 2e-4
        for masses in (np.array([.8, .1, .1]), np.array([.1, .8, .1])):
            paths, _ = bundles(tmp_path, masses=masses, bounded=True, gains=gains)
            agent = RollingAgent.from_bundles(*paths, tol=1e-7 if x64 else 1e-5)
            decision = agent.propose({"reading": [1.]})
            expected, energy, mode = _bounded_oracle(masses, gains)
            assert decision.status is RunStatus.CONVERGED and not decision.held
            assert decision.objective == "bfe" and decision.evidence_bound is None
            assert decision.solver_dispatch.approximation == "Gaussian interval EP"
            assert decision.command[0] == pytest.approx(expected, abs=tol)
            assert decision.free_energy == pytest.approx(energy, abs=tol)
            assert -1. < decision.command[0] < 1.
            assert decision.command[0] * mode > 0
            assert abs(mode) == pytest.approx(.432, abs=.002)
            commands.append(decision.command[0])
        assert commands[0] == pytest.approx(-commands[1], abs=tol)


@pytest.mark.parametrize("x64", [False, True])
def test_override_precise_credit_rollback_and_pending_restart(tmp_path, x64, monkeypatch):
    masses = np.array([.8, .1, .1])
    gains = np.array([1., -1., 0.])
    applied, reading = -.4, .6
    preview = {"reading": [1.]}
    with jax.enable_x64(x64):
        tol = 1e-8 if x64 else 6e-5
        paths, priors = bundles(tmp_path, masses=masses, gains=gains)
        agent, replay = [RollingAgent.from_bundles(*paths, tol=tol) for _ in range(2)]
        first = agent.propose(preview)
        start, fe = _proposal(masses, 0., 1., priors)
        assert first.command[0] == pytest.approx(start, abs=tol)
        assert first.free_energy == pytest.approx(fe, abs=tol)
        assert first.approximation == "imm_one_step_history_merge"
        checkpoint = tmp_path / "pending.npz"
        agent.checkpoint(checkpoint)
        replay.restore(checkpoint)
        pending = replay.propose(preview)
        np.testing.assert_array_equal(pending.command, first.command)
        assert pending.solver_dispatch == first.solver_dispatch
        assert first.solver_dispatch.approximation == "conditional BP"
        before = agent.learnables.state_dict()
        original = Learnables._fold

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise ValueError("injected fold failure")

        with monkeypatch.context() as patch:
            patch.setattr(Learnables, "_fold", fail)
            with pytest.raises(ValueError, match="injected"):
                agent.observe([applied], [reading], tick=0)
        assert agent.tick == 0 and agent.filter_energy is None
        np.testing.assert_allclose(agent.regime_belief.probabilities, masses, atol=tol)
        for key, value in before.items():
            np.testing.assert_array_equal(agent.learnables.state_dict()[key], value)

        weights, means, covariance, energy = _posterior(applied, reading, masses, gains)
        expected = [prior.update_centered(m[None], covariance[None], np.array([w]))
                    for prior, m, w in zip(priors, means, weights, strict=True)]
        for item in (agent, replay):
            item.observe([applied], [reading], tick=0)
            assert item.filter_energy == pytest.approx(energy, abs=tol)
            np.testing.assert_allclose(item.regime_belief.probabilities, weights, atol=tol)
            np.testing.assert_allclose(item.regime_belief.means[:, 0], means[:, 0], atol=tol)
            params = item.learnables.params["dynamics"]
            for key, value in params.items():
                np.testing.assert_allclose(value, np.stack([getattr(e, key) for e in expected]), atol=tol)
            assert fsum(params["nu"] - 4.) == pytest.approx(1., abs=tol)
        # The next proposal consumes the newly learned gain and live boundary in both windows.
        state = agent._prepared(agent.plan, agent._p, preview, {})
        key = next(g.name + ":A" for g in agent.plan.arena.mix_groups
                   if g.type == "gaussian_switched_affine")
        matrix = np.asarray(state.params[key])[0]
        np.testing.assert_allclose(matrix, np.stack([e.m[:, :-1] for e in expected]), atol=tol)
        assert not np.allclose(matrix[:, 0, 1], gains)
        agent.checkpoint(checkpoint)
        loaded = RollingAgent.from_bundles(*paths, tol=tol)
        loaded.restore(checkpoint)
        command = agent.propose(preview).command
        model_mean, model_energy = _proposal(weights, means[:, 0], .25, expected)
        for other in (replay, loaded):
            decision = other.propose(preview)
            np.testing.assert_allclose(decision.command, command, atol=tol)
            assert decision.free_energy == pytest.approx(model_energy, abs=tol)
        assert command[0] == pytest.approx(model_mean, abs=tol)
        frozen = agent.learnables.state_dict()
        agent.observe(command, None, tick=1)
        for key, value in frozen.items():
            np.testing.assert_array_equal(agent.learnables.state_dict()[key], value)
