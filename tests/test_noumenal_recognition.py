"""Independent one-observation posterior and absolute scale checks."""

import jax
import numpy as np
import pytest
from scipy.stats import multivariate_normal

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.noumenal.recognition import (
    gaussian_site,
    log_site,
    observe_class,
    observe_position,
)

sys.path.pop(0)


@pytest.mark.parametrize("x64", [False, True])
def test_one_prior_and_scale(x64):
    with jax.enable_x64(x64):
        ell = log_site(np.log([0.1, 0.9]), [0.1, 0.9])
        prior = [0.9, 0.1]
        u = observe_class(prior, ell)
        np.testing.assert_allclose(u.belief, prior, atol=1e-6)
        assert abs(u.log_ratio) < 1e-6
        sparse = observe_class([0.4, 0.6], log_site([-np.inf, 0], [0.9, 0.1]))
        np.testing.assert_array_equal(sparse.belief, [0.0, 1.0])
        assert sparse.log_ratio == pytest.approx(np.log(6), abs=2e-6)
        # A correlated two-dimensional sensor with an unrelated live prior.
        train = np.array([0.0, 1.0]), np.eye(2)
        live = np.array([1.0, -1.0]), np.array([[2.0, 0.2], [0.2, 0.7]])
        y, r = np.array([0.3, -0.4]), np.array([[0.8, -0.3], [-0.3, 0.6]])

        def update(p):
            m, v = p
            k = v @ np.linalg.inv(v + r)
            return m + k @ (y - m), v - k @ v

        site = gaussian_site(update(train), train)
        ans = observe_position(live, site)
        m, v = update(live)
        np.testing.assert_allclose(ans.belief, m, atol=2e-6)
        np.testing.assert_allclose(ans.covariance, v, atol=2e-6)
        score = lambda p: multivariate_normal.logpdf(y, p[0], p[1] + r)
        assert ans.log_ratio == pytest.approx(score(live) - score(train), abs=4e-6)


def test_unsupported_training_impossible_missing_and_weak_sites():
    with pytest.raises(ValueError):
        log_site([1, 2], [1, 0])
    with pytest.raises(ValueError):
        observe_class([0, 1], [0, -np.inf])
    np.testing.assert_allclose(
        observe_class([0.35, 0.65], None).belief, [0.35, 0.65], atol=1e-6
    )
    np.testing.assert_allclose(
        observe_class([1.0, 0], [-1000.0, 1000.0]).belief, [1, 0]
    )
    p = ([1.0], [[1.0]])
    assert observe_position(p, None).log_ratio == 0.0
    assert observe_position(p, gaussian_site(p, p)).log_ratio == 0.0
    with pytest.raises(np.linalg.LinAlgError):
        observe_position(p, gaussian_site(([1.0], [[3.0]]), p))
