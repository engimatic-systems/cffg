"""D15a interval kernels and serialized affine inference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from cffg.gaussian_interval import IntervalStatus, interval_moments
from test_gaussian_interval_derivation import integrate_tilt


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_conditional_moments_and_statuses(dtype):
    with jax.enable_x64(dtype == np.float64):
        lo = np.array([40., -41., 1., -1., 0., -2., -1., -10., 2.], dtype=dtype)
        hi = np.array([41., -40., np.nextafter(dtype(1), dtype(2)), 1., 3., -.5, -.9, 1., 9.], dtype=dtype)
        reference = integrate_tilt(np.zeros(len(lo)), np.ones(len(lo)), np.stack((lo, hi), 1).astype(float), 128)
        computed = jax.jit(interval_moments)(0., 1., lo, hi)
        np.testing.assert_array_equal(computed.status, IntervalStatus.OK)
        tol = 512 * np.finfo(dtype).eps
        assert np.all(computed.variance > 0)
        for index, (actual, expected) in enumerate(zip(computed[:4], reference, strict=True)):
            assert_allclose(actual, expected, rtol=tol, atol=0. if index == 1 else tol)
        for n in (15, 50, 500):
            bounds = jnp.resize(jnp.stack((lo, hi), 1), (n, 2))
            mapped = jax.jit(jax.vmap(lambda b: interval_moments(0., 1., *b)))(bounds)
            for actual, expected in zip(mapped, computed, strict=True):
                assert_allclose(actual, np.resize(expected, n), rtol=tol, atol=tol)
        invalid = interval_moments(0., jnp.array([1., 1., jnp.inf, -1.]),
                                   jnp.array([2., 1., -1., -1.]), 1.)
        np.testing.assert_array_equal(invalid.status, [3, 1, 2, 3])
        assert np.isneginf(invalid.log_mass[1])
        assert_allclose(invalid.variance[2], 1 / 3)
        free = interval_moments(1., 2., -jnp.inf, jnp.inf)
        assert_allclose(free[:3], [1., 2., 0.])
