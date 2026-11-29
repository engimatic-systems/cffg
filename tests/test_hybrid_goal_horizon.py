"""End-to-end paired planning when the number of live action paths is exponential."""

import jax
import numpy as np
import pytest

from cffg import Engine, compile_template
from cffg.core import BlobRef, FactorSpec, PortRole, PortSpec, Template, VariableSpec


def _position_chain(horizon, dtype):
    """Only the first action moves the measured position; every action moves the hidden state."""
    data = {
        "m": [0., 0.], "P": [[0.5, 0.], [0., 1.]],
        "A": np.tile(np.diag([1., 0.5]), (2, 1, 1)),
        "Q": np.tile(np.diag([2.**-12, 2.**-4]), (2, 1, 1)),
        "first_push": [[-1., -1.], [1., 1.]], "later_push": [[0., -1.], [0., 1.]],
        "habit": [0.25, 0.75],
        "C": [[1., 0.]], "offset": [0.], "R": [[0.5]],
    }
    arrays = {key: np.asarray(value, dtype=dtype) for key, value in data.items()}
    template = Template(name="terminal_position")
    template.blobs = {key: BlobRef(key, f"{key}.npy") for key in arrays}
    template.variables["x0"] = VariableSpec("x0", dim=2)
    template.factors["root"] = FactorSpec("root", "gaussian", {"out": "x0"},
                                          param_blobs={"mean": "m", "cov": "P"})
    for t in range(horizon):
        z, x = f"z{t}", f"x{t + 1}"
        prior, dynamics = f"prior{t}", f"move{t}"
        template.variables[z] = VariableSpec(z, cardinality=2)
        template.variables[x] = VariableSpec(x, dim=2)
        template.factors[prior] = FactorSpec(
            prior, "categorical", {"out": z}, param_blobs={"statistic": "habit"})
        template.factors[dynamics] = FactorSpec(
            dynamics, "gaussian_mixture_linear", {"in": f"x{t}", "out": x, "selector": z},
            param_blobs={"matrix": "A", "offset": "first_push" if t == 0 else "later_push",
                         "cov": "Q"})
    template.variables["reading"] = VariableSpec("reading", dim=1)
    template.factors["sensor"] = FactorSpec(
        "sensor", "gaussian_linear", {"in": f"x{horizon}", "out": "reading"},
        param_blobs={"matrix": "C", "offset": "offset", "cov": "R"})
    template.ports["destination"] = PortSpec("destination", "reading", PortRole.DATA)
    return template, arrays


def _terminal_reference(horizon, target):
    # The measured coordinate is a Gaussian random walk after the first push.
    variance = 0.5 + horizon * 2.**-12 + 0.5
    density = np.exp(-0.5 * (target - np.array([-1., 1.]))**2 / variance)
    density /= np.sqrt(2 * np.pi * variance)
    joint = np.array([0.25, 0.75]) * density
    return joint / joint.sum(), -np.log(joint.sum())


def _assert_terminal_plan(plan, horizon, target, tolerance):
    first, energy = _terminal_reference(horizon, target)
    habit = np.array([0.25, 0.75])
    assert plan.mode == "paired"
    assert plan.status.value == "converged" and plan.converged
    assert plan.sweeps > 0
    assert plan.log_evidence is None
    assert plan.free_energy == pytest.approx(energy, abs=tolerance, rel=0)

    names = [f"z{t}" for t in range(horizon)]
    assert set(plan.action_probabilities) == set(names)
    marginals = np.stack([plan.action_probabilities[name] for name in names])
    expected = np.broadcast_to(habit, (horizon, 2)).copy()
    expected[0] = first
    np.testing.assert_allclose(marginals, expected, atol=tolerance, rtol=0)
    edges = list(zip(names[:-1], names[1:], strict=True))
    assert set(plan.pair_probabilities) == set(edges)
    pairs = np.stack([plan.pair_probabilities[edge] for edge in edges])
    np.testing.assert_allclose(pairs, expected[:-1, :, None] * expected[1:, None, :],
                               atol=tolerance, rtol=0)


@pytest.mark.parametrize(("dtype", "schedule"), [(np.float32, "flood"), (np.float64, "auto")])
def test_terminal_goal_changes_first_action_beyond_exact_path_budget(dtype, schedule):
    horizon = 13  # Two supported actions at every stage give 8,192 paths.
    with jax.enable_x64(dtype is np.float64):
        template, data = _position_chain(horizon, dtype)
        engine = Engine(compile_template(template, arrays=data), schedule=schedule)
        state = engine.bind_data(engine.init_state(), {"destination": np.array([-2.], dtype=dtype)})
        assert state.g_eta.dtype == dtype
        with pytest.raises(ValueError, match="max_paths"):
            engine.plan_hybrid(state, max_paths=4096)

        # Zero updates leave the prior before the terminal observation can steer the first move.
        zero = engine.plan_hybrid(state, mode="paired", max_sweeps=0)
        assert zero.sweeps == 0 and not zero.converged and zero.status.value == "budget_exhausted"
        np.testing.assert_allclose(zero.action_probabilities["z0"], data["habit"], atol=1e-7, rtol=0)

        tolerance = 3e-6 if dtype is np.float32 else 1e-10
        left = engine.plan_hybrid(state)
        _assert_terminal_plan(left, horizon, -2., tolerance)
        rebound = engine.bind_data(state, {"destination": np.array([2.], dtype=dtype)})
        right = engine.plan_hybrid(rebound, mode="paired")
        _assert_terminal_plan(right, horizon, 2., tolerance)
        assert (np.argmax(left.action_probabilities["z0"]),
                np.argmax(right.action_probabilities["z0"])) == (0, 1)


@pytest.mark.slow
def test_terminal_position_goal_through_4097_paired_steps():
    horizon = 4097
    with jax.enable_x64(True):
        template, data = _position_chain(horizon, np.float64)
        engine = Engine(compile_template(template, arrays=data))
        state = engine.bind_data(engine.init_state(), {"destination": np.array([-2.])})
        result = engine.plan_hybrid(state, mode="paired", max_sweeps=8)
        _assert_terminal_plan(result, horizon, -2., 1e-9)
        assert result.sweeps <= 8


@pytest.mark.parametrize(("horizon", "default"), [(15, "exact"), (16, "paired")])
def test_default_horizon_boundary_with_only_four_supported_paths(horizon, default):
    template, data = _position_chain(horizon, np.float64)
    data["fixed"] = np.array([1., 0.])
    template.blobs["fixed"] = BlobRef("fixed", "fixed.npy")
    for t in range(1, horizon - 1):
        template.factors[f"prior{t}"].param_blobs["statistic"] = "fixed"

    with jax.enable_x64(True):
        engine = Engine(compile_template(template, arrays=data))
        state = engine.bind_data(engine.init_state(), {"destination": np.array([-2.])})
        result = engine.plan_hybrid(state)
        assert result.mode == default
        first, energy = _terminal_reference(horizon, -2.)
        np.testing.assert_allclose(result.action_probabilities["z0"], first, atol=1e-10, rtol=0)
        assert result.free_energy == pytest.approx(energy, abs=1e-10, rel=0)
        if default == "exact":
            assert result.path_count == 4
        else:
            assert result.converged and len(result.pair_probabilities) == horizon - 1
            for options in ({"mode": "exact"}, {"max_paths": 4}):
                exact = engine.plan_hybrid(state, **options)
                assert exact.mode == "exact" and exact.path_count == 4
                assert exact.free_energy == pytest.approx(energy, abs=1e-10, rel=0)

            # Even four live paths need an explicit exact request above 15 steps.
            # Changing only the hidden dynamics keeps the position reference valid.
            matrices = data["A"].copy()
            matrices[1, 1, 1] = 0.75
            nonshared = Engine(compile_template(template, arrays={**data, "A": matrices}))
            nonshared_state = nonshared.bind_data(nonshared.init_state(), {"destination": np.array([-2.])})
            with pytest.raises(ValueError, match="shared"):
                nonshared.plan_hybrid(nonshared_state)
            exact = nonshared.plan_hybrid(nonshared_state, mode="exact")
            assert exact.mode == "exact" and exact.path_count == 4
            np.testing.assert_allclose(exact.action_probabilities["z0"], first, atol=1e-10, rtol=0)
            assert exact.free_energy == pytest.approx(energy, abs=1e-10, rel=0)
