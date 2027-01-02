"""Gaussian expectation of softplus, its first two mean derivatives and errors.

Integrate the normal-CDF mixture in Li (arXiv:2611.32270v3, Table 1)
from zero. The approximation and backend arithmetic allowances are separate
in D05.2. The last axis here is only the fixed quadrature axis.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


# (weight, slope), rounded from the 100-digit minimax table.
_TERMS = (
    (0.00025358469668804797, 1.5587482825587955),
    (0.007225155388706801, 1.2621476876609041),
    (0.048851796633967215, 1.035822028926067),
    (0.14293718384466342, 0.8521776088493049),
    (0.23613962586157647, 0.700421168448107),
    (0.2536923067848467, 0.5746037487438543),
    (0.18782900497533278, 0.4707454420589837),
    (0.09286236304131064, 0.38560564309780565),
    (0.02671498206193812, 0.31588228048617706),
    (0.0033914176391894777, 0.25805716996553474),
    (0.00010257907178033463, 0.20798028806246652),
)
_DELTA = 1.26e-11  # Uniform error of the real CDF approximation.
_ANCHOR = 3.70979266672626465e-11  # log(2) - phi(0) sum_i weight_i / slope_i


class GaussianSoftplus(NamedTuple):
    value: jax.Array
    slope: jax.Array
    curvature: jax.Array
    error: jax.Array
    slope_error: jax.Array
    curvature_error: jax.Array


def _moments(mu, variance):
    weights, slopes = jnp.asarray(_TERMS, dtype=mu.dtype).T
    radius = jnp.sqrt(variance[..., None] + jnp.square(1 / slopes))
    magnitude = jnp.abs(mu)[..., None]
    scaled = magnitude / radius
    density = jnp.exp(-.5 * jnp.square(scaled)) / jnp.sqrt(2 * jnp.pi)
    tail = .5 * jax.lax.erfc(scaled / jnp.sqrt(2.))
    # Use the negative tail also at large positive means. This avoids
    # subtracting an almost-unit CDF from 1.
    h = jnp.sum(weights * (radius * density - magnitude * tail), axis=-1)
    value = jnp.maximum(mu, 0) + (h + _ANCHOR)
    slope = jnp.sum(weights * tail, axis=-1)
    curvature = jnp.sum(weights * (density / radius), axis=-1)
    slope = jnp.where(mu < 0, slope, 1 - slope)
    direct = variance == 0
    sigmoid = jax.nn.sigmoid(mu)
    return (jnp.where(direct, jax.nn.softplus(mu), value),
            jnp.where(direct, sigmoid, slope),
            jnp.where(direct, sigmoid * jax.nn.sigmoid(-mu), curvature))


@jax.custom_jvp
def _analytic(mu, variance, value, slope, curvature):
    return value


@_analytic.defjvp
def _derivative(primals, tangents):
    _, _, value, slope, curvature = primals
    dm, dv, *_ = tangents
    return value, slope * dm + .5 * curvature * dv


def gaussian_softplus(mu, variance):
    """Return E[softplus(N(mu, variance))] and absolute error radii.

    Inputs broadcast in a common f32 or f64 dtype. Invalid domains return
    nonfinite diagnostics, including inside jit. The variance derivative is
    half the curvature, including the one-sided limit at zero variance.
    """
    mu, variance = map(jnp.asarray, (mu, variance))
    if mu.dtype not in (jnp.float32, jnp.float64) or variance.dtype != mu.dtype:
        raise TypeError("use a common float32 or float64 dtype for mean and variance")
    mu, variance = jnp.broadcast_arrays(mu, variance)
    valid = jnp.isfinite(mu) & jnp.isfinite(variance) & (variance >= 0)
    m, v = jnp.where(valid, mu, 0), jnp.where(valid, variance, 0)
    value, slope, curvature = _moments(m, v)
    value = _analytic(m, v, value, slope, curvature)

    # CDF approximation, cancellation in the integrated tails, and storage
    # and arithmetic of the eleven terms. See the allowances in D05.2.
    eps = jnp.finfo(mu.dtype).eps
    positive = v > 0
    sigma = jnp.sqrt(jnp.where(positive, v, 1.))
    radius = _DELTA * jnp.hypot(m, sigma) + 64 * eps * (1 + sigma)
    errors = (
        jnp.where(positive, radius, 0.) + 8 * eps * (1 + jnp.maximum(m, 0)),
        jnp.where(positive, _DELTA, 0.) + 32 * eps,
        jnp.where(positive, jnp.minimum(3.55e-8, _DELTA * jnp.sqrt(2 / jnp.pi) / sigma), 0.) + 32 * eps,
    )
    return GaussianSoftplus(
        *(jnp.where(valid, x, jnp.nan) for x in (value, slope, curvature)),
        *(jax.lax.stop_gradient(jnp.where(valid, r, jnp.inf)) for r in errors),
    )
