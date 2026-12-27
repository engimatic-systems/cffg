"""Closed-loop cross-checks for the bounded two-step robot."""

from pathlib import Path
import runpy

import jax
import numpy as np
import pytest
from scipy.stats import norm

from cffg import Engine, RollingAgent, compile_template, load_bundle
from cffg.agents.colony import Colony

robot = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "adaptive_robot.py"))


def reference(tables, destination, available, n=80):
    """Gaussian propagation and tensor Gauss–Legendre over the two commands."""
    a = tables
    x, w = np.polynomial.legendre.leggauss(n)

    def actuator(lo, hi):
        grid = .5 * (lo + hi + (hi - lo) * x)
        weight = .5 * (hi - lo) * w * norm.pdf(grid, scale=np.sqrt(a["effort"].item()))
        return grid, weight

    lower, upper = a["limits"]
    u, wu = actuator(lower, upper)
    v, wv = actuator(max(lower, available[0]), min(upper, available[1]))
    F, B = a["plant"][:, :2], a["plant"][:, 2]
    F2 = F @ F
    b, Q = a["bias"], a["process"]
    forcing = (u[:, None, None] * (F @ B) + v[None, :, None] * B) + F @ b + b
    likelihood = np.zeros((n, n))
    for p, m, P in zip(a["modes"], a["start"], a["spread"]):
        mean = F2 @ m + forcing
        cov = F2 @ P @ F2.T + F @ Q @ F.T + Q
        for q, H, c, R in zip(a["calibration"], a["H"], a["correction"], a["target_noise"]):
            z = (mean @ H.T + c)[..., 0]
            std = np.sqrt((H @ cov @ H.T + R).item())
            likelihood += p * q * norm.pdf(destination, loc=z, scale=std)
    mass = np.outer(wu, wv) * likelihood
    return (u @ mass.sum(1)) / mass.sum(), -np.log(mass.sum())


def observed_snapshot(agent):
    q = agent.regime_belief
    return [*agent.belief, q.log_weights, q.means, q.covariances]


def assert_same(left, right):
    for a, b in zip(observed_snapshot(left), observed_snapshot(right), strict=True):
        np.testing.assert_array_equal(a, b)
    learned = left.learnables.hyperparameter_snapshot()
    restored = right.learnables.hyperparameter_snapshot()
    assert learned.keys() == restored.keys()
    for name in learned:
        np.testing.assert_array_equal(learned[name], restored[name])
    assert left._rng.bit_generator.state == right._rng.bit_generator.state
    assert left.tick == right.tick and left.filter_energy == right.filter_energy


@pytest.mark.slow
@pytest.mark.parametrize("x64", [False, True])
def test_bounded_robot_reference_restart_and_counterfactuals(tmp_path, x64, monkeypatch):
    with jax.enable_x64(x64):
        paths = robot["bundles"](tmp_path)
        options = dict(tol=1e-5, seed=42, outer_solver="compiled_trust_region",
                       fallback_solvers=("trust_region",))
        agent = RollingAgent.from_gaussian_bundles(*paths, **options)
        no_solver = RollingAgent.from_gaussian_bundles(
            *paths, outer_solver="compiled_trust_region", fallback_solvers=("picard",))
        preview = {"target": [2.], "available": [-.6, .35]}
        with pytest.raises(ValueError, match="preserves.*bounds"):
            no_solver.propose(preview)
        assert no_solver.tick == 0 and no_solver._pending is None

        a = load_bundle(paths[0]).arrays
        agent.checkpoint(tmp_path / "initial")
        trials = []
        for band in ((-.65, .65), (-.65, -.3), (-.6, .35)):
            agent.restore(tmp_path / "initial")
            preview["available"] = list(band)
            with pytest.warns(RuntimeWarning, match="switched"):
                decision = agent.propose(preview)
            u = decision.command.item()
            assert -.65 <= u <= .65
            expected = reference(a, 2., band)
            np.testing.assert_allclose(expected, reference(a, 2., band, 48), atol=1e-12)
            print("robot", x64, band, u, decision.free_energy, *expected, flush=True)
            assert abs(u - expected[0]) < .008
            assert abs(decision.free_energy - expected[1]) < .06
            trials.append(u)
        assert trials[1] - trials[0] > .015
        assert decision.approximation == "imm_one_step_history_merge"
        assert decision.solver_dispatch.effective_mode == "trust_region"
        agent.checkpoint(tmp_path / "before-reading")

        # Same proposal and applied input, opposite observations.
        with pytest.warns(RuntimeWarning):
            agent.observe([-.2], [-.9], tick=0)
            negative = agent.regime_belief.probabilities[1]
            left = agent.propose({"target": [0.], "available": None})
        agent.restore(tmp_path / "before-reading")
        agent.observe([-.2], [.9], tick=0)
        assert agent.regime_belief.probabilities[1] - negative > .65
        assert agent.learnables.params["motor"]["nu"] == pytest.approx(9.)
        agent.checkpoint(tmp_path / "after-reading")
        with pytest.warns(RuntimeWarning):
            right = agent.propose({"target": [0.], "available": None})
        assert left.command[0] - right.command[0] > .12

        # Change only the categorical weights. Keep the learned plant and
        # both conditional Gaussians from the positive reading.
        with pytest.warns(RuntimeWarning):
            swapped = agent._run(agent.plan, agent._p, {"target": [0.], "available": None},
                                 {"mode": {"statistic": np.array([1 - negative, negative])}})
        alternate = agent.plan.interval_command(swapped, "u0", (0,))
        assert abs(alternate[0] - right.command[0]) > .01
        agent.restore(tmp_path / "after-reading")
        prior_learning = agent.learnables.hyperparameter_snapshot()
        reverse = {"target": [-1.5], "available": [-.6, .35]}
        with pytest.warns(RuntimeWarning):
            reversed_decision = agent.propose(reverse)
        assert reversed_decision.command[0] < 0.
        agent.checkpoint(tmp_path / "pending")
        resumed = RollingAgent.from_gaussian_bundles(*paths, **{**options, "seed": 99})
        resumed.restore(tmp_path / "pending")
        retry = resumed.propose(reverse)
        np.testing.assert_array_equal(retry.command, reversed_decision.command)
        assert retry.free_energy == reversed_decision.free_energy and retry.solver_dispatch == decision.solver_dispatch
        assert_same(agent, resumed)
        proposals, action_laws = [], []
        original = Engine.interval_command

        def capture(engine, result, edge, indices):
            action_laws.append(engine.gaussian_marginal(result.state, edge))
            return original(engine, result, edge, indices)

        monkeypatch.setattr(Engine, "interval_command", capture)
        for item in (agent, resumed):
            item.observe([.3], None, tick=1)
            for k, value in item.learnables.hyperparameter_snapshot().items():
                np.testing.assert_array_equal(value, prior_learning[k])
            assert abs(item.belief[1][0, 1]) > .01
            with pytest.warns(RuntimeWarning):
                proposals.append(item.propose({"target": [-1.], "available": [-.6, .35]}))
            item.observe([.1], [-.4], tick=2)
        assert len(action_laws) == 2
        for a, b in zip(*action_laws):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(proposals[0].command, proposals[1].command)
        assert abs(proposals[0].command.item()) < .65
        assert proposals[0].free_energy == proposals[1].free_energy
        assert_same(agent, resumed)
        assert agent.learnables.params["motor"]["nu"] == pytest.approx(10.)


@pytest.mark.parametrize("x64", [True, False])
def test_three_sensor_streams_are_independent_under_permutation(tmp_path, x64):
    with jax.enable_x64(x64):
        _, path = robot["bundles"](tmp_path)
        bundle = load_bundle(path)
        inputs = [
            {"applied": [-.2], "reading": [.9]},
            {"applied": [.4], "reading": None},
            {"applied": [.25], "reading": [-.7]},
        ]
        direct = Engine(compile_template(bundle.template, arrays=bundle.arrays))
        expected = []
        for data in inputs:
            state = direct.bind_data(direct.init_state(), data)
            result = direct.run(state, 50, tol=1e-5)
            expected.append((direct.gaussian_marginal(result.require_converged(), "x1"),
                             result.free_energies[-1]))
        colony = Colony(schedule="flood")
        for order in ((0, 1, 2), (2, 0, 1)):
            ids = [colony.spawn_bundle(bundle, observations=inputs[i]) for i in order]
            assert len(colony.engines) == 1
            results = colony.run(50, tol=1e-5)
            for i, iid in zip(order, ids):
                moments, energy = expected[i]
                results[iid].require_converged()
                for value, reference_value in zip(colony.gaussian_marginals(iid)["x1"], moments):
                    np.testing.assert_allclose(value, reference_value, atol=1e-5)
                np.testing.assert_allclose(results[iid].free_energies[-1], energy, atol=1e-5)
                colony.kill(iid)
