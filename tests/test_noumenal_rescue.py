import sys
from pathlib import Path
import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy.stats import norm
from experiments.noumenal.rescue import GATES, SPREAD, RANGE_SD, WIDTH, infer, plan
from experiments.noumenal.search import Curve

sys.path.pop(0)


def test_late_fix_reverses_preferred_gate_and_matches_conditional_reference():
    with jax.enable_x64(True):
        p = np.array([0.08, 0.08])
        y = np.array([-3.0, 3.0])
        w, m, v = infer(p, y, 4)
        mass = np.array([0.92, 0.08]) * norm.pdf(
            y[:, None], GATES, np.hypot(SPREAD, RANGE_SD)
        )
        np.testing.assert_allclose(
            w[:, :2] + w[:, 2:], mass / mass.sum(1, keepdims=True)
        )
        curve = Curve(np.log(2 * np.pi) / 2, 0.5, {}, 0.0)
        for i in range(2):
            worlds = w[i], m[i], v[i]
            choice = plan(worlds, curve)
            assert choice.route == i
            best = plan(worlds, curve, hit=True)
            aim = GATES[best.route] + best.command[0]
            cdf = lambda edge: w[i] @ norm.cdf(edge, m[i], np.sqrt(v[i]))
            assert -best.score == pytest.approx(cdf(aim + WIDTH) - cdf(aim - WIDTH))
        # Removing a history changes the update even with identical prior moments.
        w2, m2, _ = infer(p, y, 2)
        assert (w[1] @ m[1]) - (w2[1] @ m2[1]) > 1
