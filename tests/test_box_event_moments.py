"""Independent moments and mass controls for binary Gaussian box membership."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import log_ndtr

from cffg.kernels.box_event import statistics
from cffg.kernels.ef import NEG
from cffg.kernels.gaussian_interval_kernels import _bounds


solve = jax.jit(statistics)


def inputs(bounds, weights, dtype, rho=0.):
    n = len(bounds)
    p = np.linalg.inv((1 - rho) * np.eye(n) + rho)
    b = np.stack([_bounds(pair, dtype) for pair in bounds])
    return tuple(jnp.asarray(a, dtype) for a in (np.zeros(n), p, b, weights))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_binary_and_continuous_messages_from_one_tilt(dtype):
    lo, hi = -.41, 1.7
    weights = np.array([.87, .13])
    log_weights = np.log(weights)

    def integral(k, a, b):
        return quad(lambda x: x**k * np.exp(-x*x/2), a, b, epsabs=1e-13)[0] / np.sqrt(2*np.pi)

    moments = np.array([[integral(k, -np.inf, lo) + integral(k, hi, np.inf), integral(k, lo, hi)]
                        for k in range(3)])
    z, first, second = moments @ weights
    mean = first / z
    variance = second / z - mean**2
    selector = weights * moments[0] / z
    energy = -.5 * (np.log(2*np.pi) + second/z) + selector @ log_weights - np.log(z)
    tol = max(1e-12, 32 * np.finfo(dtype).eps)
    with jax.enable_x64(dtype == np.float64):
        for gauge in (0., 17.):
            result = solve(*inputs([(lo, hi)], log_weights + gauge, dtype))
            assert result["proper"] and result["feasible"]
            assert_allclose(result["log_mass"], np.log(moments[0]), atol=tol)
            assert_allclose(result["selector"], selector, atol=tol)
            assert_allclose(result["tilted_mean"], mean, atol=tol)
            assert_allclose(result["tilted_covariance"], variance, atol=tol)
            assert_allclose(result["site_precision"], 1/variance - 1, atol=tol)
            assert_allclose(result["site_eta"], mean/variance, atol=tol)
            assert_allclose(result["energy"], energy, atol=tol)
        neutral = solve(*inputs([(lo, hi)], [0., 0.], dtype))
        assert_array_equal(neutral["site_eta"], 0.)
        assert_array_equal(neutral["site_precision"], 0.)
        assert_allclose(neutral["selector"], moments[0], atol=tol)
        impossible = solve(*inputs([(lo, hi)], [NEG, NEG], dtype))
        assert not impossible["feasible"] and not impossible["proper"] and np.isposinf(impossible["energy"])
        remote = solve(*inputs([(-40., 40.)], [0., NEG], dtype))
        second = 1 + 40*np.exp(-800 - .5*np.log(2*np.pi) - log_ndtr(-40.))
        expected = -np.log(2.) - log_ndtr(-40.) - .5*(np.log(2*np.pi) + second)
        assert_allclose(remote["tilted_covariance"], second, rtol=tol)
        assert_allclose(remote["energy"], expected, atol=max(tol, 1e-9))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_orthant_and_both_sides_against_bivariate_integrals(dtype):
    with jax.enable_x64(dtype == np.float64):
        for rho in (-.999, -.8, 0., .8, .999):
            scale = np.sqrt(1 - rho**2) / (2*np.pi)
            z = .25 + np.arcsin(rho) / (2*np.pi)
            first = (1 + rho) / (2*np.sqrt(2*np.pi))
            prior = np.array([[1., rho], [rho, 1.]])
            second = prior*z + scale*np.array([[rho, 1.], [1., rho]])
            tol = max(1e-11, 32*np.finfo(dtype).eps / (1-abs(rho))**.5)
            for inside in (True, False):
                labels = [NEG, 0.] if inside else [0., NEG]
                tilted = solve(*inputs([(0., np.inf)]*2, labels, dtype, rho))
                mass = z if inside else 1-z
                mean = (first if inside else -first)/mass
                covariance = (second if inside else prior-second)/mass - mean**2
                assert tilted["proper"]
                assert_allclose(tilted["log_mass"], np.log([1-z, z]), atol=tol)
                assert_allclose(tilted["tilted_mean"], mean, atol=tol)
                assert_allclose(tilted["tilted_covariance"], covariance, atol=tol)
        # A single cut lifts through the other coordinate with its signed covariance.
        t = solve(*inputs([(-np.inf, np.inf), (0., 1.)], [NEG, 0.], dtype, -.8))
        assert_allclose(t["tilted_mean"], [-.8*.4598622292864266, .4598622292864266],
                        atol=max(1e-11, 64*np.finfo(dtype).eps))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_first_exit_law_in_ten_dimensions_and_correlated_approximation(dtype):
    with jax.enable_x64(dtype == np.float64):
        d = 10
        t = solve(*inputs([(-9., 9.)]*d, [0., NEG], dtype))
        two_tails = 2*np.exp(log_ndtr(-9.))
        mass = -np.expm1(d*np.log1p(-two_tails))
        second = 1 + 18*np.exp(-40.5)/np.sqrt(2*np.pi) * (1-two_tails)**(d-1) / mass
        tol = max(1e-11, 256*np.finfo(dtype).eps)
        assert t["proper"] and t["feasible"]
        assert_allclose(t["log_mass"][0], np.log(mass), atol=tol)
        assert_allclose(t["tilted_mean"], 0., atol=tol)
        assert_allclose(t["tilted_covariance"], second*np.eye(d), atol=tol)
        for rho in (-.3, .5, .8):
            t = solve(*inputs([(0., np.inf)]*3, [NEG, 0.], dtype, rho))
            # Quantify order-dependent projection error on an equicorrelated trivariate orthant.
            exact = .125 + 3*np.arcsin(rho)/(4*np.pi)
            assert t["proper"]
            assert_allclose(np.exp(t["log_mass"][1]), exact, atol=.005)
            assert np.linalg.eigvalsh(t["tilted_covariance"]).min() > 0


def test_open_bivariate_cuts_keep_derivatives_finite():
    h, p, b, q = inputs([(0., np.inf)]*2, [-1., 0.], np.float64, .3)

    def energy(h, p, q):
        return statistics(h, p, b, q)["energy"]

    grad = jax.jit(jax.grad(energy, (0, 1, 2)))(h, p, q)
    assert all(np.isfinite(g).all() for g in grad)
    assert_allclose(grad[-1].sum(), 0., atol=1e-11)
    step = 1e-5
    for x, derivative in enumerate(grad):
        plus, minus = [h, p, q], [h, p, q]
        plus[x] += step
        minus[x] -= step
        finite = (solve(plus[0], plus[1], b, plus[2])["energy"]
                  - solve(minus[0], minus[1], b, minus[2])["energy"]) / (2*step)
        assert_allclose(derivative.sum(), finite, atol=2e-8)
