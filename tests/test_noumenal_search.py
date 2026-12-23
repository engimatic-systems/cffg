import sys
from pathlib import Path
import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.noumenal.search import marginal, response, search
from experiments.noumenal.boat import forecast

sys.path.pop(0)


@pytest.mark.parametrize("x64", [False, True])
def test_real_command_competes_across_discrete_routes(x64):
    with jax.enable_x64(x64):
        curve = response(
            0.4,
            steps=1,
            f=np.array([[0.75]]),
            q=np.array([[0.2]]),
            p=np.array([[0.3]]),
            h=np.ones((1, 1)),
        )
        var = 0.4 + 0.2 + 0.75**2 * 0.3
        np.testing.assert_allclose(
            curve(4.0), 0.5 * (np.log(2 * np.pi * var) + 16 / var), rtol=2e-5
        )

        def cost(routes, u):
            return curve(routes[:, None] + u[..., 0] - 1.37)

        choice = search([0, 1], [[-0.6, 0.6]], cost, refinements=4)
        assert choice.route == 1
        assert choice.command[0] == pytest.approx(0.37, abs=0.002)
        assert choice.calls == 70
        assert marginal([1.0, 100.0], [1.0, 0.0]) == pytest.approx(1.0)
        # A deterministic dual command bound is an intentional restriction.
        fixed = search([0, 1], [[0, 0]], cost)
        assert fixed.score > choice.score


def test_reject_invalid_costs_and_bounds():
    with pytest.raises(ArithmeticError):
        search([1], [[0.0, 1.0]], lambda a, u: u[..., 0] * np.nan)
    with pytest.raises(ValueError):
        search([1], [[1.0, 0.0]], None)
    with pytest.raises(ValueError):
        marginal([1.0, 2.0], [1.0, -0.5])


def test_anchor_risk_is_exact_gaussian_kl():
    curve = response(0.55**2)
    routes = np.zeros((1, 3), int)
    f = forecast(routes, ([0.5, 0.5], [0.0, 0.0], [0.25, 0.25]), 0.0, False, curve)
    v, cost = 0.25, 0.0
    for _ in range(3):
        v = v / 16 + 0.2**2
        r = v / 0.55**2
        cost += 0.5 * (r - 1 - np.log(r))
    assert f(routes, np.zeros((1, 1, 1))).item() == pytest.approx(cost, abs=1e-6)
