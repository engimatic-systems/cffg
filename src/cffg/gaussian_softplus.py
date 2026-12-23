"""Gaussian softplus and two-component information intervals (D05)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr

from cffg.compiled import NEG


# Li, arXiv:2611.32270v3, LogisNormIntegral v0.3.3 inst/certs/minimax_k11.csv.
# Each row is (weight, slope) for Phi(slope * x).
_COEFFICIENTS = (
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
_ANCHOR = 3.709792666726265e-11  # log(2) - sum_i w_i phi(0)/s_i
_DELTA = 1.26e-11  # Uniform sigmoid error, including float64 coefficient rounding.


class Softplus(NamedTuple):
    value: jax.Array
    slope: jax.Array
    curvature: jax.Array
    error: jax.Array


@jax.custom_jvp
def _value(mu, variance, value, slope, curvature):
    return value


@_value.defjvp
def _value_jvp(primals, tangents):
    _, _, value, slope, curvature = primals
    dmu, dv, *_ = tangents
    return value, slope * dmu + 0.5 * curvature * dv


def gaussian_softplus(mu, variance):
    """E softplus(T), its first two location derivatives and absolute error.

    The variance derivative is half the curvature. Invalid domains yield NaN.
    """
    mu, variance = jnp.broadcast_arrays(jnp.asarray(mu), jnp.asarray(variance))
    if mu.dtype != variance.dtype or mu.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("expected matching float32 or float64 arguments")
    w, s = jnp.asarray(_COEFFICIENTS, dtype=mu.dtype).T
    sd = jnp.sqrt(variance)
    r = jnp.sqrt(variance[..., None] + 1 / (s * s))
    z = jnp.abs(mu)[..., None] / r
    phi = jnp.exp(-0.5 * z * z) * 0.3989422804014327
    tail = ndtr(-z)
    # Reflection avoids subtracting a large positive location in the left tail.
    excess = jnp.maximum(phi - z * tail, 0)
    estimate = jax.nn.relu(mu) + (w * r * excess).sum(-1) + _ANCHOR
    slope = (w * tail).sum(-1)
    slope = jnp.where(mu > 0, 1 - slope, slope)
    curvature = (w * phi / r).sum(-1)
    # Absolute accumulation and CPU CDF error, including tiny-tail cancellation.
    rounding = 16 * jnp.finfo(mu.dtype).eps * (2 + sd + jax.nn.relu(mu))
    error = _DELTA * jnp.hypot(mu, sd) + rounding
    exact = variance == 0
    logistic = jax.nn.sigmoid(mu)
    result = Softplus(
        jnp.where(exact, jax.nn.softplus(mu), estimate),
        jnp.where(exact, logistic, slope),
        jnp.where(exact, logistic * jax.nn.sigmoid(-mu), curvature),
        jnp.where(exact, rounding, error),
    )
    valid = (variance >= 0) & jnp.isfinite(variance) & jnp.isfinite(mu)
    value, slope, curvature, error = (jnp.where(valid, field, jnp.nan) for field in result)
    return Softplus(_value(mu, variance, value, slope, curvature), slope, curvature, error)


class Pair(NamedTuple):
    indices: jax.Array
    eligible: jax.Array
    single: jax.Array
    distance2: jax.Array


def shared_pair(live, means, covariances):
    """Select a support face before computing log ratios or whitening."""
    count = live.sum()
    indices = jnp.nonzero(live, size=2, fill_value=jnp.argmax(live))[0]
    a, b = covariances[indices]
    # Relative agreement in whitened coordinates protects small eigenvalues.
    root = jnp.linalg.cholesky(a)
    solve = jax.scipy.linalg.solve_triangular
    delta = solve(root, means[indices[0]] - means[indices[1]], lower=True)
    residual = solve(root, solve(root, b - a, lower=True).T, lower=True)
    eps = jnp.finfo(a.dtype).eps
    shared = jnp.max(jnp.sum(jnp.abs(residual), axis=-1)) <= 8 * eps
    return Pair(indices, (count > 0) & (count <= 2) & shared, count == 1, delta @ delta)


class Information(NamedTuple):
    value: jax.Array
    lower: jax.Array
    upper: jax.Array

    def preference(self, cost):
        """Signed net information. Zero denotes an unresolved preference."""
        return jnp.where(self.lower > cost, 1, jnp.where(self.upper < cost, -1, 0))


def information(logit, distance2):
    """Binary selector information at fixed Gaussian components."""
    signs = jnp.array([1, -1], dtype=logit.dtype)
    log_p = jax.nn.log_sigmoid(signs * logit)
    p = jnp.exp(log_p)
    b = gaussian_softplus(-signs * logit - distance2 / 2, distance2)
    h = -(p @ log_p)
    mi = jnp.clip(h - p @ b.value, 0, h)
    # Cover the final probability products, entropy and subtraction.
    eps = jnp.finfo(mi.dtype).eps
    error = p @ b.error + 16 * eps * (1 + h)
    upper = jnp.minimum(mi + error, h + 8 * eps)
    return Information(mi, jnp.maximum(mi - error, 0), upper)


class Selector(NamedTuple):
    logit: jax.Array
    residual: jax.Array
    probability_error: jax.Array
    status: jax.Array


def selector(delta_cost, distance2):
    """Bracket the root in log odds. Its slope is between one and two."""
    eps = jnp.finfo(delta_cost.dtype).eps
    offsets = jnp.array([-1, 1], dtype=delta_cost.dtype)

    def evaluate(x):
        b = gaussian_softplus(offsets * x - distance2 / 2, distance2)
        residual = 2 * x + delta_cost + b.value[0] - b.value[1]
        slope = 2 - b.slope.sum()
        # Includes rounding the arguments and final linear combination.
        error = b.error.sum() + 8 * eps * (1 + jnp.abs(x) + distance2)
        return residual, slope, error

    def step(carry):
        lo, hi, x, n = carry
        f, derivative, _ = evaluate(x)
        lo = jnp.where(f < 0, x, lo)
        hi = jnp.where(f > 0, x, hi)
        proposal = x - f / derivative
        x = jnp.where((proposal > lo) & (proposal < hi), proposal, (lo + hi) / 2)
        return lo, hi, x, n + 1

    def running(carry):
        _, _, x, n = carry
        f, _, error = evaluate(x)
        return (n < 64) & (jnp.abs(f) > error)

    a, b = -delta_cost, -delta_cost / 2
    _, _, root, _ = jax.lax.while_loop(
        running, step, (jnp.minimum(a, b), jnp.maximum(a, b), (a + b) / 2, 0)
    )
    # Implicit derivative of R = 0, independent of the accepted Newton steps.
    x = jax.lax.stop_gradient(root)
    f, derivative, error = evaluate(x)
    logit = x - (f - jax.lax.stop_gradient(f)) / jax.lax.stop_gradient(derivative)
    bound = jnp.abs(f) + error
    status = jnp.where(jnp.isfinite(bound), jnp.where(jnp.abs(f) <= error, 0, 1), 2)
    return Selector(logit, jnp.abs(f), bound / 4, status)


def solve_pair(pair, incoming, costs):
    """Held-component optimum and extrinsic message on the selected face."""
    i, j = pair.indices
    prior = incoming[i] - incoming[j]
    solved = selector(costs[i] - costs[j] - prior, pair.distance2)
    logits = jnp.stack((solved.logit, jnp.zeros_like(solved.logit)))
    weights = jax.nn.softmax(logits)
    rho = jnp.zeros_like(incoming).at[pair.indices].add(weights)
    outgoing = jnp.full_like(incoming, -jnp.inf).at[pair.indices].set(
        jnp.stack((solved.logit - prior, jnp.zeros_like(prior)))
    )
    outgoing = jax.nn.log_softmax(outgoing)
    outgoing = jnp.where(jnp.isneginf(outgoing), jnp.asarray(NEG, outgoing.dtype), outgoing)
    info = information(solved.logit, pair.distance2)
    info = Information(*(jnp.where(pair.single, 0., x) for x in info))
    return rho, outgoing, solved.residual, solved.status, info, jnp.where(
        pair.single, 0., solved.probability_error
    )
