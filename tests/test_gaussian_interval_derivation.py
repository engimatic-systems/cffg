"""D15a. Independent finite-box integration and a dense host EP reference."""

from typing import NamedTuple

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp, roots_legendre
from scipy.stats import norm

from test_bounded_action_derivation import BOX, COV, MEAN, box_quadrature


class Moments(NamedTuple):
    mean: np.ndarray
    covariance: np.ndarray
    cost: float


def integrate_chain(n, rho, order):
    """Markov integration on [0,1]^n with centered insertions for every pair."""
    x, w = roots_legendre(order)
    x, w = (1 + x) / 2, w / 2
    kernel = norm.pdf(x[None, :], rho * x[:, None], np.sqrt(1 - rho**2)) * w
    forward = [norm.pdf(x) * w]
    backward = [np.ones_like(x)]
    for _ in range(1, n):
        forward.append(forward[-1] @ kernel)
        backward.append(kernel @ backward[-1])
    backward.reverse()
    mass = forward[-1].sum()
    mean = (np.array(forward) * backward) @ x / mass
    cov = np.empty((n, n))
    for i in range(n):
        insertion = forward[i] * (x - mean[i])
        for j in range(i, n):
            cov[i, j] = cov[j, i] = insertion @ (backward[j] * (x - mean[j])) / mass
            insertion = insertion @ kernel
    return Moments(mean, cov, -np.log(mass))


def integrate_tilt(mean, variance, bounds, order=64):
    """Centered, log-weighted quadrature, independent of Gaussian CDF differences."""
    x, w = roots_legendre(order)
    lower, upper = bounds.T
    radius = (upper - lower) / 2
    shift = lower + radius
    offsets = radius[:, None] * x
    log_density = norm.logpdf(shift[:, None] + offsets, mean[:, None], np.sqrt(variance[:, None]))
    log_weight = log_density + np.log(w * radius[:, None])
    log_mass = logsumexp(log_weight, axis=1)
    prob = np.exp(log_weight - log_mass[:, None])
    centered = (prob * offsets).sum(axis=1)
    var = (prob * (offsets - centered[:, None])**2).sum(axis=1)
    # Integrate the normalized log density directly. Subtracting expectations
    # of two values near -800 amplifies tiny weight normalization errors.
    prob /= prob.sum(axis=1, keepdims=True)
    entropy = -(prob * (log_density - log_mass[:, None])).sum(axis=1)
    return shift + centered, var, log_mass, entropy


def site_map(prior, precision, sites, bounds):
    """Remove sites in marginal canonical coordinates and project in parallel."""
    tau, eta = sites
    joint = precision + np.diag(tau)
    np.linalg.cholesky(joint)
    cov = np.linalg.inv(joint)
    mean = cov @ (precision @ prior + eta)
    marginal = np.diag(cov)
    cavity_precision = 1 / marginal - tau
    if not np.all(cavity_precision > 0):
        raise ValueError("improper cavity")
    cavity_var = 1 / cavity_precision
    cavity_mean = cavity_var * (mean / marginal - eta)
    center, var, log_mass, entropy = integrate_tilt(cavity_mean, cavity_var, bounds)
    replacement = np.stack((1 / var - cavity_precision, center / var - cavity_mean / cavity_var))
    diff = mean - prior
    kl = (np.trace(precision @ cov) + diff @ precision @ diff - len(mean)
          + np.linalg.slogdet(joint)[1] - np.linalg.slogdet(precision)[1]) / 2
    cost = kl + np.sum(np.log(2 * np.pi * np.e * marginal) / 2 - entropy)
    log_site = (np.log(marginal / cavity_var) + mean**2 / marginal - cavity_mean**2 / cavity_var) / 2
    log_joint = (np.linalg.slogdet(precision)[1] - np.linalg.slogdet(joint)[1]
                 + mean @ joint @ mean - prior @ precision @ prior) / 2
    site_cost = -log_joint + np.sum(log_site - log_mass)
    return replacement, Moments(mean, cov, cost), center, var, site_cost


def project(prior, covariance, bounds, dtype):
    precision = np.linalg.inv(covariance).astype(dtype)
    prior = prior.astype(dtype)
    sites = np.zeros((2, len(prior)), dtype=dtype)
    previous = None
    eps = np.finfo(dtype).eps
    for _ in range(256):
        proposal, result, center, var, site_cost = site_map(prior, precision, sites, bounds)
        residual = np.max(np.abs(proposal - sites) / (1 + np.abs(sites)))
        if not np.isfinite([residual, result.cost, site_cost]).all():
            raise ArithmeticError("divergent projection")
        if (residual <= 64 * eps and previous is not None
                and abs(result.cost - previous) <= 64 * eps * (1 + abs(result.cost))):
            for actual, target in ((result.mean, center), (np.diag(result.covariance), var),
                                   (result.cost, site_cost)):
                assert_allclose(actual, target, rtol=256 * eps, atol=256 * eps)
            return result
        previous = result.cost
        sites = ((proposal + sites) / 2).astype(dtype)
    raise RuntimeError("projection exhausted its budget")


def correlation(cov):
    std = np.sqrt(np.diag(cov))
    return cov / np.outer(std, std)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_one_bound_propagates_and_costs_its_mass_once(dtype):
    mean, var, log_mass, entropy = integrate_tilt(np.zeros(1), np.ones(1), np.array([[0., 1.]]))
    rho = -0.8
    prior = np.array([[1., rho], [rho, 1.]])
    gain = prior[:, 1]
    lifted = prior + np.outer(gain, gain) * (var[0] - 1)
    assert_allclose(gain[0] * mean[0], -0.36788978, atol=1e-8)
    np.linalg.cholesky(lifted)
    result = project(np.zeros(1), np.ones((1, 1)), np.array([[0., 1.]]), dtype)
    eps = np.finfo(dtype).eps
    assert_allclose(result.cost, -np.log(norm.cdf(1) - 0.5), atol=256*eps, rtol=0)
    assert_allclose(result.cost, -log_mass[0], rtol=256*eps)
    assert_allclose(lifted[0, 1], rho * result.covariance[0, 0], rtol=256*eps)
    assert entropy[0] < np.log(2 * np.pi * np.e * var[0]) / 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [2, 12])
def test_decision_and_correlations_against_independent_integration(dtype, n):
    if n == 2:
        mean, cov, bounds = MEAN, COV, BOX
        exact = box_quadrature(mean, cov, bounds)
        reference = Moments(exact.mean, exact.covariance, -np.log(exact.mass))
    else:
        mean, bounds = np.zeros(n), np.tile([0., 1.], (n, 1))
        cov = (-0.5) ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        reference = integrate_chain(n, -0.5, 128)
        for check, value in zip(integrate_chain(n, -0.5, 64), reference, strict=True):
            assert_allclose(check, value, rtol=0, atol=256*np.finfo(float).eps)
    estimate = project(mean, cov, bounds, dtype)
    radius = (bounds[:, 1] - bounds[:, 0]) / 2
    assert np.max(np.abs(estimate.mean - reference.mean) / radius) < 0.01
    assert np.max(np.abs(estimate.covariance - reference.covariance) / np.outer(radius, radius)) < 0.01
    error = np.max(np.abs(correlation(estimate.covariance) - correlation(reference.covariance)))
    assert 0.0001 < error < 0.01
    assert abs(estimate.cost - reference.cost) < 0.01 * n


def test_signed_site_and_damping_counterexamples():
    # Two symmetric tail bins leave the mean fixed and increase variance.
    variance = 1 + norm.pdf(1) / norm.sf(1)
    assert -1 < 1 / variance - 1 < 0
    initial = np.zeros((2, 2))
    proposal, *_ = site_map(MEAN, np.linalg.inv(COV), initial, BOX)
    residual = np.max(np.abs(proposal - initial))
    assert (1 - np.nextafter(1., 0.)) * residual < 1e-6 < residual


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaled_tilt_oracle_keeps_tail_and_narrow_support(dtype):
    # Half-width is resolvable in the input dtype, even near a nonzero endpoint.
    lower = np.array([40, -41, 1], dtype=dtype)
    upper = np.array([41, -40, np.nextafter(dtype(1), dtype(2))], dtype=dtype)
    bounds = np.tile(np.stack((lower, upper), axis=1).astype(float), (100, 1))
    mean, variance, log_mass, entropy = integrate_tilt(np.zeros(300), np.ones(300), bounds)
    assert np.isfinite([mean, variance, log_mass, entropy]).all()
    assert (variance > 0).all() and log_mass[0] < np.log(np.finfo(dtype).tiny)
    assert_allclose(mean[0], -mean[1], rtol=256*np.finfo(float).eps)
    assert_allclose(log_mass[0], norm.logsf(40), rtol=256*np.finfo(float).eps)
