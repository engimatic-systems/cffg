"""Scalar quadrature oracles for the Gaussian log-ratio reduction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit

from cffg import gaussian_softplus as binary, hybrid_gfe, mixg
from cffg.compiled import NEG


def integral(mu, variance):
    return quad(lambda z: np.exp(-z*z/2) * np.logaddexp(0, mu + np.sqrt(variance)*z),
                -14, 14, epsabs=1e-13, epsrel=1e-13)[0] / np.sqrt(2*np.pi)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_interval_and_location_derivatives(dtype):
    mu = jnp.array([-90, -8, -.1, 0, 1, 2, 30], dtype)
    v = jnp.array([1, 16, .5, 4, 0, 1e-8, 225], dtype)
    result = jax.jit(binary.gaussian_softplus)(mu, v)
    for i, (x, s) in enumerate(zip(mu.tolist(), v.tolist())):
        assert abs(float(result.value[i]) - integral(x, s)) <= float(result.error[i])
    np.testing.assert_allclose(result.slope[4], expit(1))
    np.testing.assert_allclose(result.curvature[4], expit(1)*expit(-1))
    assert result.value.dtype == dtype
    grad = jax.grad(lambda m, v: binary.gaussian_softplus(m, v).value.sum(), (0, 1))
    first, variance_derivative = grad(mu, v)
    np.testing.assert_allclose(first, result.slope, rtol=8*np.finfo(dtype).eps)
    np.testing.assert_allclose(2*variance_derivative, result.curvature, rtol=8*np.finfo(dtype).eps)
    assert np.isnan(binary.gaussian_softplus(dtype(0), dtype(-1)).value)
    with pytest.raises(TypeError):
        binary.gaussian_softplus(jnp.int32(1), dtype(1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_probe_preference_and_stationarity(dtype):
    info = binary.information(dtype(0), dtype(16))
    expected = np.log(2) - integral(-8, 16)
    assert float(info.lower) <= expected <= float(info.upper)
    assert info.preference(.66) == -1
    assert info.preference(info.value) == 0
    assert info.preference(.60) == 1
    assert float(.66 - info.value) == pytest.approx(.02728, abs=1e-6)

    def residual(x):
        return 2*x + 1.2 + integral(-x-8, 16) - integral(x-8, 16)

    optimum = expit(brentq(residual, -1.2, -.6, xtol=1e-14))
    assert optimum == pytest.approx(.3494165353, abs=1e-10)
    solved = jax.jit(binary.selector)(dtype(1.2), dtype(16))
    assert solved.status == 0
    assert abs(expit(float(solved.logit)) - optimum) <= float(solved.probability_error)
    if dtype == np.float64:
        assert abs(float(info.value) - expected) < 1e-9
        assert solved.probability_error < 1e-9


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_retained_components_and_extrinsic_selector(dtype):
    x = jnp.array([0., -2., 2.], dtype)[:, None]
    w = jnp.ones((3, 1, 1), dtype)
    incoming = jnp.array([[NEG, .4, -.8], [-jnp.inf, 0, -80], [NEG, NEG, 0]], dtype)
    m, precision = (jnp.stack([a]*3) for a in (x, w))
    diagnostics = jax.jit(hybrid_gfe.prior_diagnostics)(
        incoming, m, precision, jnp.zeros((3, 1), dtype), jnp.ones((3, 1, 1), dtype))
    np.testing.assert_array_equal(diagnostics.status, 0)
    np.testing.assert_array_equal(diagnostics.rho[:, 0], 0)
    assert diagnostics.mi_regime[-1] == 0
    np.testing.assert_allclose(diagnostics.rho[0, 2], .3494165353, atol=2e-6)
    outgoing, *_ = hybrid_gfe.prior_update(
        incoming, m, precision, jnp.zeros((3, 1), dtype), jnp.ones((3, 1, 1), dtype))
    np.testing.assert_allclose(jax.nn.softmax(outgoing + incoming), diagnostics.rho,
                               atol=8*np.finfo(dtype).eps)
    equal = incoming.at[0, 1:].set(0)
    pred = mixg.mix_predictive(equal, m, precision)
    entropy = mixg.predictive_entropy(equal, pred)
    expected = .5 * np.log(2*np.pi*np.e) + np.log(2) - integral(-8, 16)
    assert entropy[0, 1] <= expected <= entropy[0, 2]


def test_shared_covariance_is_relative_and_support_sensitive():
    mean = jnp.zeros((3, 100)).at[1, 52].set(4.)
    covariance = jnp.stack([jnp.eye(100)]*3).at[2, 1, 1].set(1.01)
    live = jnp.array([True, True, False])
    pair = jax.jit(binary.shared_pair)(live, mean, covariance)
    assert pair.eligible and pair.distance2 == 16
    assert not binary.shared_pair(~jnp.array([False, True, False]), mean, covariance).eligible
    assert not binary.shared_pair(jnp.ones(3, bool), mean, covariance).eligible
    assert binary.information(jnp.asarray(0.), jnp.asarray(1e-16)).lower == 0


@pytest.mark.parametrize("schedule", ["auto", "flood"])
def test_colony_prefers_idle_when_probe_cost_exceeds_information(schedule):
    from cffg.colony import Colony
    from test_hybrid_gfe import _prior_template

    colony = Colony(schedule=schedule)
    ids = {}
    for label, distance in (("probe", 4.), ("idle", 0.), ("weak", .01)):
        template, arrays = _prior_template()
        arrays.update(mean=np.array([[-distance/2], [distance/2]]),
                      noise=np.ones((2, 1, 1)), goal_cov=np.array([[2/.66]]))
        ids[label] = colony.spawn(template, arrays)
    results = colony.run(30, tol=1e-9)
    scores = {}
    for name, iid in ids.items():
        state = results[iid].require_converged()
        engine = colony.engines[colony.instances[iid].key]
        scores[name] = float(engine.bfe(state))
    assert scores["probe"] - scores["idle"] == pytest.approx(.66 - np.log(2) + integral(-8, 16), abs=1e-9)
