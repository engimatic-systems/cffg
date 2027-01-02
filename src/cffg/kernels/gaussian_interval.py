"""D15a scalar Gaussian interval tilts, independent of graph layout."""

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr


class IntervalStatus(IntEnum):
    OK = 0
    EMPTY = 1
    IMPROPER = 2
    INVALID = 3
    NUMERICAL = 4


class IntervalMoments(NamedTuple):
    mean: jax.Array
    variance: jax.Array
    log_mass: jax.Array
    entropy: jax.Array
    status: jax.Array


_LOG_2PI = np.log(2 * np.pi)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)


def _centered(start, width, sigma):
    """Integrate in distance from the nearer bound, retaining local curvature.

    The density ratio at distance t is exp(-start*t - t²/2). Truncate only
    beyond a drop of eps³, well below roundoff for all three moments.
    """
    cutoff = -3 * jnp.log(jnp.asarray(jnp.finfo(start.dtype).eps, start.dtype))
    positive = jnp.maximum(start, 0.)
    span = jnp.minimum(width, 2 * cutoff / (jnp.hypot(positive, jnp.sqrt(2 * cutoff)) + positive))
    offsets = span[..., None] * jnp.asarray((_NODES + 1.) / 2, start.dtype)
    drop = offsets * (start[..., None] + .5 * offsets)
    weights = jnp.asarray(_WEIGHTS / 2, start.dtype) * jnp.exp(-drop)
    scale = weights.sum(-1)
    prob = weights / scale[..., None]
    delta = (prob * offsets).sum(-1)
    variance = (prob * (offsets - delta[..., None])**2).sum(-1)
    log_area = jnp.log(span) + jnp.log(scale)
    log_mass = log_area - .5 * (_LOG_2PI + start**2)
    entropy = log_area + jnp.log(sigma) + (prob * drop).sum(-1)
    return delta * sigma, variance * sigma**2, log_mass, entropy


def _ordinary(a, b, sigma):
    """CDF difference on the reflected side, with infinite boundary terms zero."""
    # The derivative of an absent boundary is zero. Substitute finite
    # operands before log_ndtr and squaring, including for reverse-mode AD.
    left, right = jnp.isfinite(a), jnp.isfinite(b)
    a, b = jnp.where(left, a, 0.), jnp.where(right, b, 0.)
    log_hi = jnp.where(left, log_ndtr(-a), 0.)
    log_lo = jnp.where(right, log_ndtr(-b), -jnp.inf)
    log_mass = log_hi + jnp.log(-jnp.expm1(log_lo - log_hi))
    fa = jnp.where(left, jnp.exp(-.5 * (a**2 + _LOG_2PI) - log_mass), 0.)
    fb = jnp.where(right, jnp.exp(-.5 * (b**2 + _LOG_2PI) - log_mass), 0.)
    delta = fa - fb
    second = 1 + a * fa - b * fb
    variance = (second - delta**2) * sigma**2
    entropy = jnp.log(sigma) + log_mass + .5 * (_LOG_2PI + second)
    return sigma * delta, variance, log_mass, entropy


def interval_moments(mean, variance, lower, upper):
    """Tilt a normalized Gaussian by a unit-height interval, elementwise.

    A flat incoming message (infinite variance) has a uniform local shape on
    a finite interval, but no normalized evidence. A singleton has zero mass.
    Neither a failed integral nor an invalid cavity is evidence of empty support.
    """
    dtype = jnp.result_type(mean, variance, lower, upper, 0.)
    mean, variance, lower, upper = jnp.broadcast_arrays(
        *(jnp.asarray(x, dtype) for x in (mean, variance, lower, upper))
    )
    invalid = (~jnp.isfinite(mean) | jnp.isnan(variance) | (variance <= 0)
               | jnp.isnan(lower) | jnp.isnan(upper) | (upper < lower))
    flat = jnp.isposinf(variance)
    empty = lower == upper
    sigma = jnp.sqrt(jnp.where(invalid | flat, 1., variance))
    valid = ~(invalid | flat | empty)
    lo = jnp.where(valid, lower, -1.)
    hi = jnp.where(valid, upper, 1.)
    # Keep infinite limits out of differentiated affine arithmetic.
    a = jnp.where(jnp.isneginf(lo), -jnp.inf, (jnp.where(jnp.isfinite(lo), lo, mean) - mean) / sigma)
    b = jnp.where(jnp.isposinf(hi), jnp.inf, (jnp.where(jnp.isfinite(hi), hi, mean) - mean) / sigma)
    reflect = -b > a
    start, end = jnp.where(reflect, -b, a), jnp.where(reflect, -a, b)
    direction = jnp.where(reflect, -1., 1.).astype(dtype)
    finite_width = jnp.isfinite(hi - lo)
    width = jnp.where(finite_width, jnp.where(finite_width, hi - lo, 1.) / sigma, jnp.inf)
    # In remote tails the second raw moment loses the variance to cancellation.
    # A short interval needs its original width before standardization.
    local = (start >= 2.) | (width < 1.)
    dc, vc, zc, hc = _centered(jnp.where(local, start, 0.), jnp.where(local, width, 1.), sigma)
    do, vo, zo, ho = _ordinary(jnp.where(local, 0., start), jnp.where(local, 1., end), sigma)
    anchor = jnp.where(reflect, hi, lo)
    tilted = jnp.where(local, anchor + direction * dc, mean + direction * do)
    var, mass, entropy = (jnp.where(local, x, y) for x, y in ((vc, vo), (zc, zo), (hc, ho)))
    ok = ((var > 0.) & jnp.isfinite(var) & jnp.isfinite(tilted) & jnp.isfinite(mass)
          & jnp.isfinite(entropy) & (tilted >= lo) & (tilted <= hi))
    status = jnp.select((invalid, empty, flat, ~ok),
                        (IntervalStatus.INVALID, IntervalStatus.EMPTY, IntervalStatus.IMPROPER,
                         IntervalStatus.NUMERICAL), default=IntervalStatus.OK).astype(jnp.int32)
    uniform = (status == IntervalStatus.IMPROPER) & jnp.isfinite(upper - lower)
    # Keep absent limits out of the unused uniform branch in reverse mode.
    width = jnp.where(uniform, upper - lower, 1.)
    midpoint = jnp.where(uniform, lower, 0.) + width / 2
    ready = status == IntervalStatus.OK
    return IntervalMoments(
        jnp.where(ready, tilted, jnp.where(uniform, midpoint, jnp.nan)),
        jnp.where(ready, var, jnp.where(uniform, width**2 / 12, jnp.nan)),
        jnp.where(ready, mass, jnp.where(status == IntervalStatus.EMPTY, -jnp.inf, jnp.nan)),
        jnp.where(ready, entropy, jnp.where(uniform, jnp.log(width), jnp.nan)),
        status,
    )
