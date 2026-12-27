"""Fixed points and evidence for a four-destination balanced recurrence."""

from dataclasses import replace
from typing import NamedTuple

import jax
import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit

from cffg.compiler import compile_template
from cffg.core.recurrence_tree import RecurrenceTree
from cffg.vm.engine import Engine, RunStatus
from test_recurrence_link import _template
from tree_recurrence_oracle import categorical_messages, jj_bound, leaf_paths, statistics


class Posterior(NamedTuple):
    pair: np.ndarray
    mean: float
    variance: float
    energy: float


def _model(*, constant):
    slopes = np.array([
        [0.95, -0.6, 0.75], [-0.65, 0.35, -0.8],
        [0.35, 0.9, 0.5], [-0.85, -0.45, 1.05],
    ])
    offsets = np.array([
        [0.4, -0.2, 0.8], [-0.35, 0.55, -0.5],
        [0.25, -0.7, -0.45], [-0.3, 0.65, 0.35],
    ])
    template, arrays = _template(
        weights=(np.zeros_like(slopes) if constant else slopes)[:, :, None],
        offsets=offsets,
        p_in=[0.47, 0.13, 0.30, 0.10],
        p_out=[0.21, 0.48, 0.08, 0.23],
        mean=[0.27],
        covariance=[[0.73]],
    )
    template.factors["recurrence"] = replace(
        template.factors["recurrence"], recurrence_tree=RecurrenceTree.balanced(4)
    )
    return template, arrays


def _fixed_point(template, arrays, dtype):
    with jax.enable_x64(dtype == np.float64):
        engine = Engine(compile_template(template, arrays=arrays))
        solver_tolerance = max(64 * np.finfo(dtype).eps, 1e-12)
        result = engine.run(engine.init_state(), 80, tol=solver_tolerance)
        assert result.status is result.inner_status is RunStatus.CONVERGED
        assert result.failure is None
        readout = engine.recurrence_pair_beliefs(result.state)["recurrence"]
        assert readout["proper"]
        assert readout["pair_probability"].dtype == readout["drive_mean"].dtype == dtype
        pair = readout["pair_probability"]
        marginals = engine.marginals(result.state)
        np.testing.assert_allclose(pair.sum(axis=1), marginals["z_in"], atol=solver_tolerance, rtol=0)
        np.testing.assert_allclose(pair.sum(axis=0), marginals["z_out"], atol=solver_tolerance, rtol=0)
        mean, covariance = engine.gaussian_marginals(result.state)["drive"]
        np.testing.assert_allclose(mean, readout["drive_mean"], atol=solver_tolerance, rtol=0)
        np.testing.assert_allclose(covariance, readout["drive_covariance"], atol=solver_tolerance, rtol=0)
        return Posterior(
            pair, mean.item(), covariance.item(), float(engine.bfe(result.state))
        )


def _transition(arrays, points):
    """Enumerate the four leaf paths at each scalar drive and source."""
    psi = points[:, None, None] * arrays["weights"][:, :, 0] + arrays["offsets"]
    left, right = expit(psi), expit(-psi)
    return np.stack([
        left[..., 0] * left[..., 1], left[..., 0] * right[..., 1],
        right[..., 0] * left[..., 2], right[..., 0] * right[..., 2],
    ], axis=-1)


def _measure(arrays, points):
    return arrays["p_in"][:, None] * arrays["p_out"] * _transition(arrays, points)


def _normal_quadrature(mean, variance):
    nodes, weights = hermgauss(80)
    return mean + np.sqrt(2 * variance) * nodes, weights / np.sqrt(np.pi)


def _exact_posterior(arrays):
    points, weights = _normal_quadrature(
        arrays["mean"].item(), arrays["covariance"].item()
    )
    joint = weights[:, None, None] * _measure(arrays, points)
    evidence = joint.sum()
    pair = joint.sum(axis=0) / evidence
    drive_mass = joint.sum(axis=(1, 2)) / evidence
    mean = drive_mass @ points
    return Posterior(pair, mean, drive_mass @ ((points - mean) ** 2), -np.log(evidence))


def _energy(arrays, pair, mean, variance, expected_log_transition):
    """Objective of q(pair) q(drive), with a supplied exact or JJ transition term."""
    prior_mean, prior_variance = arrays["mean"].item(), arrays["covariance"].item()
    gaussian_kl = 0.5 * (
        np.log(prior_variance / variance)
        + (variance + (mean - prior_mean) ** 2) / prior_variance - 1
    )
    log_prior = np.log(arrays["p_in"])[:, None] + np.log(arrays["p_out"])
    return gaussian_kl + np.sum(pair * (np.log(pair) - log_prior - expected_log_transition))


def _coordinate_optimum(arrays):
    paths = leaf_paths(((0, 1), (2, 3)))
    weights, offsets = arrays["weights"], arrays["offsets"]
    mean, covariance = arrays["mean"], arrays["covariance"]
    prior_precision = 1 / covariance.item()
    prior_eta = mean.item() * prior_precision
    for _ in range(80):
        potential = jj_bound(paths, weights, offsets, mean, covariance).log_potential
        pair = categorical_messages(potential, arrays["p_in"], arrays["p_out"]).pair
        stats = statistics(paths, pair, weights, offsets, mean, covariance)
        next_covariance = 1 / (prior_precision + stats.drive_precision)
        next_mean = next_covariance @ (prior_eta + stats.drive_eta)
        residual = max(
            abs((next_mean - mean).item()), abs((next_covariance - covariance).item())
        )
        if residual < 1e-13:
            energy = _energy(arrays, pair, mean.item(), covariance.item(), potential)
            return Posterior(pair, mean.item(), covariance.item(), energy)
        mean, covariance = next_mean, next_covariance
    pytest.fail("The independent Gaussian and pair coordinates did not reach a fixed point")


def _assert_fixed_point(actual, expected, dtype):
    atol = 4e-5 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(actual.pair, expected.pair, atol=atol, rtol=0)
    np.testing.assert_allclose(actual[1:], expected[1:], atol=atol, rtol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_logits_match_exact_balanced_posterior(dtype):
    template, arrays = _model(constant=True)
    joint = _measure(arrays, np.zeros(1))[0]
    evidence = joint.sum()
    exact = Posterior(
        joint / evidence, arrays["mean"].item(), arrays["covariance"].item(),
        -np.log(evidence),
    )
    _assert_fixed_point(_fixed_point(template, arrays, dtype), exact, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_uncertain_drive_balanced_posterior_and_variational_gaps(dtype):
    template, arrays = _model(constant=False)
    actual = _fixed_point(template, arrays, dtype)
    expected = _coordinate_optimum(arrays)
    _assert_fixed_point(actual, expected, dtype)

    exact = _exact_posterior(arrays)
    np.testing.assert_allclose(actual.pair, exact.pair, atol=0.025, rtol=0)
    assert abs(actual.mean - exact.mean) < 0.04
    assert abs(actual.variance - exact.variance) < 0.16

    # Evaluate the exact transition at the same q(pair) q(drive) as the engine.
    points, weights = _normal_quadrature(actual.mean, actual.variance)
    expected_log = np.einsum("n,nij->ij", weights, np.log(_transition(arrays, points)))
    exact_energy_at_q = _energy(arrays, actual.pair, actual.mean, actual.variance, expected_log)
    # The first gap comes from bounding log sigmoid, the second from restricting q.
    assert 1e-5 < actual.energy - exact_energy_at_q < 0.01
    assert 0.01 < exact_energy_at_q - exact.energy < 0.15
