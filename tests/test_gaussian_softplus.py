"""Independent integration and cancellation checks for Gaussian log ratios."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import expit

from cffg.kernels.gaussian_softplus import gaussian_softplus


def quadrature(mu, variance):
    sigma = np.sqrt(variance)

    def integrand(z):
        t = mu + sigma * z
        return (np.exp(-.5*z*z) / np.sqrt(2*np.pi)
                * np.array([np.logaddexp(0., t), expit(t), expit(t)*expit(-t)]))

    points = [] if sigma == 0 else (np.arange(-40, 41, 10)-mu) / sigma
    return quad_vec(integrand, -15., 15., points=points, epsabs=1e-14, epsrel=1e-13)[0]


@pytest.mark.parametrize("x64", [False, True])
def test_integrated_sigmoid_and_derivatives_enclose_quadrature(x64):
    with jax.enable_x64(x64):
        dtype = np.float64 if x64 else np.float32
        points = np.array([(0., 0.), (-9., 0.), (35., 0.), (0., 1e-22), (-2., .01),
                           (2., 4.), (0., 10.), (-8., 16.), (24., 32.), (-100., 2.),
                           (0., 1e6), (-5e3, 1e6), (5e3, 1e6)], dtype=dtype)
        m, v = points.T
        expected = np.array([quadrature(*pair) for pair in points.astype(float)])
        computed = jax.jit(gaussian_softplus)(m, v)
        for main, radius, truth in zip(computed[:3], computed[3:], expected.T, strict=True):
            assert main.dtype == radius.dtype == dtype
            assert np.isfinite(radius).all()
            assert np.all(abs(np.asarray(main, float)-truth) <= np.asarray(radius) + 2e-14)
        assert computed.error[7] < (1e-9 if x64 else 6e-5)
        assert computed.curvature_error[3] < (4e-8 if x64 else 5e-6)
        value = lambda a, b: gaussian_softplus(a, b).value
        dm, dv = jax.vmap(jax.grad(value, argnums=(0, 1)))(m, v)
        np.testing.assert_allclose(dm, computed.slope, atol=3*np.finfo(dtype).eps)
        np.testing.assert_allclose(2*dv, computed.curvature, atol=3*np.finfo(dtype).eps)
        np.testing.assert_allclose(jax.vmap(jax.grad(jax.grad(value)))(m, v),
                                   computed.curvature, atol=3*np.finfo(dtype).eps)


def test_float32_tail_arithmetic_on_a_wide_grid():
    # Independent double evaluation isolates f32 storage and arithmetic error.
    scales = np.geomspace(.0001, 1e6, 100, dtype=np.float32)[:, None]
    variance = scales**2
    means = scales*np.linspace(-18., 18., 201, dtype=np.float32)
    values = jax.jit(gaussian_softplus)(means, variance)
    precise = gaussian_softplus(means.astype(float), variance.astype(float))
    for actual, ref, radius in zip(values[:3], precise[:3], values[3:], strict=True):
        assert np.all(np.abs(np.asarray(ref) - np.asarray(actual)) <= np.asarray(radius))
    assert float(gaussian_softplus(jnp.float32(-1000), jnp.float32(0)).value) == 0.


def test_softplus_rejects_invalid_inputs_under_jit():
    for pair in ((1, 1.), (np.float64(0.), np.float32(0.))):
        with pytest.raises(TypeError):
            gaussian_softplus(*pair)
    invalid = jax.jit(gaussian_softplus)(jnp.array([1., np.inf, np.nan]), jnp.array([-1., 0., 1.]))
    assert np.isnan(invalid.value).all() and np.isinf(invalid.error).all()
