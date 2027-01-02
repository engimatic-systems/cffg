"""Two Gaussian components with one covariance. See D03.2 and D05.2."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from cffg.kernels import gauss, mixg
from cffg.kernels.gaussian_softplus import gaussian_softplus


class Channel(NamedTuple):
    first: jax.Array
    second: jax.Array
    single: jax.Array
    shared: jax.Array
    squared_distance: jax.Array


class Information(NamedTuple):
    value: jax.Array
    lower: jax.Array
    upper: jax.Array
    contrast: jax.Array


class Selector(NamedTuple):
    log_odds: jax.Array
    information: Information
    residual: jax.Array
    probability_error: jax.Array
    iterations: jax.Array
    status: jax.Array


def channel(incoming, means, covariances):
    """Classify by the supplied log support, before exponentiation can lose a mode."""
    live = mixg._selector_support(incoming)
    first = jnp.argmax(live)
    last = live.size - 1 - jnp.argmax(live[::-1])
    count = live.sum()
    single = count == 1
    shared = single | ((count == 2) & jnp.all(covariances[first] == covariances[last]))
    diff = jnp.where(shared, means[first]-means[last], 0.)
    distance = diff @ gauss._pd_solve(covariances[first], diff)
    return Channel(first, last, single, shared, distance)


def _tails(t, v):
    """Remove the linear part before differencing two softpluses at extreme odds."""
    half = v / 2
    mu = jnp.stack((-t-half, t-half))
    tail = gaussian_softplus(-jnp.abs(mu), v)
    slope = jnp.where(mu >= 0, 1-tail.slope, tail.slope)
    linear = jnp.where(t >= half, half, jnp.where(t <= -half, -half, t))
    contrast = -linear + (tail.value[1]-tail.value[0])
    return mu, tail, slope, contrast


def information(t, v):
    """Mutual information at log odds t and squared Mahalanobis distance v."""
    t, v = map(jnp.asarray, (t, v))
    mu, tail, _, contrast = _tails(t, v)
    logits = jnp.stack((t, -t))
    p = jax.nn.sigmoid(logits)
    entropy = p @ jax.nn.softplus(-logits)
    conditional = p @ (jnp.where(mu >= 0, mu, 0.) + tail.value)
    raw = entropy - conditional
    # Both discrete entropy and moment-matched entropy are analytic caps.
    capacity = .5 * jnp.log1p(p[0] * p[1] * v)
    cap = jnp.minimum(entropy, capacity)
    # Nonnegative component KLs also imply I >= max(p D, -q D)
    # for D = D1-D2. This recovers rare-mode information after cancellation.
    floor = jnp.maximum(p[0]*contrast, -p[1]*contrast)
    estimate = jnp.clip(raw, floor, cap)
    # Absolute error when the two entropies almost cancel. Keep an allowance
    # for the small mode even when the working dtype rounds its weight to zero.
    eps = jnp.finfo(t.dtype).eps
    rounding = 32 * eps * (1 + entropy + conditional)
    error = p @ tail.error + rounding
    # Evaluate the cap relatively. Entropy lost to a flushed mode is at
    # most tiny times one plus the log odds magnitude.
    cap_error = 32*eps*cap + 4*jnp.finfo(t.dtype).tiny*(1+jnp.abs(t))
    lower = jnp.maximum(0., raw-error)
    upper = jnp.minimum(cap + cap_error, raw+error)
    lo, hi = (jnp.where(v == 0, 0., value) for value in (lower, upper))
    # Only differentiate the estimate. Rounding budgets are not a utility.
    return Information(estimate, estimate + jax.lax.stop_gradient(lo-estimate),
                       estimate + jax.lax.stop_gradient(hi-estimate), contrast)


def _residual(t, delta, v):
    _, tail, slopes, contrast = _tails(t, v)
    residual = (t + delta) - contrast
    slope = 2 - slopes.sum()
    scale = 1 + jnp.abs(delta) + jnp.abs(t)
    tolerance = 8 * jnp.finfo(t.dtype).eps * scale
    return residual, slope, tail.error.sum() + tolerance, tolerance


@jax.custom_jvp
def _implicit(delta, v, t):
    return t


@_implicit.defjvp
def _implicit_jvp(primals, tangents):
    _, v, t = primals
    d_delta, dv, _ = tangents
    _, tail, slopes, _ = _tails(t, v)
    partials = (tail.curvature - slopes) / 2
    dt = -(d_delta + (partials[0]-partials[1])*dv) / (2-slopes.sum())
    return t, dt


def solve(delta, squared_distance, *, max_iterations=32):
    """Minimize for fixed component moments. Delta includes negative incoming odds.

    The scalar residual has slope between one and two in log odds. Its
    probability derivative is at least four. Newton stays inside a bracket
    and the residual interval certifies the returned probability.
    """
    delta, v = map(jnp.asarray, (delta, squared_distance))
    if delta.shape or v.shape or delta.dtype not in (jnp.float32, jnp.float64) or delta.dtype != v.dtype:
        raise TypeError("selector requires scalar cost and squared distance of one floating dtype")
    if max_iterations < 0:
        raise ValueError("negative iteration budget")
    lo, hi = jnp.minimum(-delta, -delta/2), jnp.maximum(-delta, -delta/2)
    t = lo/2 + hi/2

    def pending(carry):
        _, _, _, k, (r, _, _, tol) = carry
        return (k < max_iterations) & (jnp.abs(r) > tol)

    def step(carry):
        lower, upper, x, k, (r, slope, error, _) = carry
        lower = jnp.where(r + error < 0, x, lower)
        upper = jnp.where(r - error > 0, x, upper)
        proposal = x - r / slope
        # If the sign is unresolved, one bracket end may be the true
        # root. Midpoint fallback alone would repeat the same iterate.
        safe = jnp.where(jnp.abs(r) <= error, jnp.clip(proposal, lower, upper),
                         lower/2 + upper/2)
        x = jnp.where((proposal >= lower) & (proposal <= upper), proposal, safe)
        return lower, upper, x, k+1, _residual(x, delta, v)

    initial = lo, hi, t, jnp.asarray(0), _residual(t, delta, v)
    _, _, t, k, (r, _, error, tol) = jax.lax.while_loop(pending, step, initial)
    t = _implicit(delta, v, jax.lax.stop_gradient(t))
    bound = jax.lax.stop_gradient(jnp.abs(r)+error)
    finite = (v >= 0) & jnp.isfinite(t) & jnp.isfinite(bound)
    status = jnp.where(finite, jnp.where(jnp.abs(r) <= tol, 0, 1), 2)
    probability_error = jnp.minimum(1., bound/4 + 2*jnp.finfo(t.dtype).eps)
    return Selector(t, information(t, v), jnp.where(finite, bound, jnp.inf),
                    jnp.where(finite, probability_error, jnp.inf), k, status)


def predictive_entropy(incoming, means, covariances, proper):
    """D3 bounds for the current factor predictive, before Gaussian projection."""
    ch = channel(incoming, means, covariances)
    t = incoming[ch.first]-incoming[ch.second]
    info = information(t, ch.squared_distance)
    covariance = covariances[ch.first]
    base = .5 * (gauss._pd_logdet(covariance) + covariance.shape[-1]*(1 + jnp.log(2*jnp.pi)))
    valid = proper & ch.shared & jnp.isfinite(base) & jnp.isfinite(info.upper)
    return (valid, jnp.where(valid, base + info.lower, jnp.nan),
            jnp.where(valid, base + info.upper, jnp.nan))


def resolved_order(first, second):
    """Return the ordering of two closed intervals, or None if they intersect."""
    a, b = first
    c, d = second
    if not (a <= b and c <= d and all(map(math.isfinite, (a, b, c, d)))):
        raise ValueError("invalid interval")
    return -1 if b < c else 1 if d < a else None
