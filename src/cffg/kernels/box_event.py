"""Moment projection for a deterministic Gaussian box indicator (D15a).

Split the complement at the first coordinate that leaves the box. The cells
are disjoint, including the two tails of each axis. One dimension uses exact
truncation, two use conditional quadrature. Above two dimensions the inside
prefix is projected before cutting the next coordinate.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.kernels import gauss
from cffg.kernels.ef import NEG, log_support
from cffg.kernels.gaussian_interval_kernels import selector_support
from cffg.kernels.gaussian_interval import IntervalStatus, interval_moments


class Cells(NamedTuple):
    log_mass: jax.Array
    offset: jax.Array
    covariance: jax.Array


def _sym(matrix):
    return .5 * (matrix + matrix.T)


def _split(offset, covariance, axis, lo, hi):
    """Lift two tails and the retained interval by Gaussian regression."""
    lower = jnp.stack((-jnp.inf, hi, lo))
    upper = jnp.stack((lo, jnp.inf, hi))
    column = covariance[:, axis]
    variance = column[axis]
    tilt = interval_moments(offset[axis], variance, lower, upper)
    empty = tilt.status == IntervalStatus.EMPTY
    gain = column / variance
    shift = jnp.where(empty, 0., tilt.mean-offset[axis])
    means = offset + shift[:, None]*gain
    conditional = covariance - jnp.outer(gain, column)
    conditional = conditional.at[axis, :].set(0.).at[:, axis].set(0.)
    spread = jnp.where(empty, variance, tilt.variance)
    covs = _sym(conditional) + spread[:, None, None]*jnp.outer(gain, gain)
    return Cells(tilt.log_mass, means, covs), jnp.where(empty, 0., tilt.entropy)


def _successive(covariance, lower, upper):
    """Keep a Gaussian residual for each inside prefix. Independent axes are exact."""
    def cut(state, i):
        mass, offset, cov = state
        branches, _ = _split(offset, cov, i, lower[i], upper[i])
        branches = branches._replace(log_mass=branches.log_mass + mass)
        return jax.tree.map(lambda a: a[-1], branches), jax.tree.map(lambda a: a[:2], branches)

    initial = Cells(jnp.zeros((), covariance.dtype), jnp.zeros_like(lower), covariance)
    inside, outside = jax.lax.scan(cut, initial, jnp.arange(len(lower)))
    return jax.tree.map(
        lambda a, b: jnp.concatenate((a.reshape((-1, *b.shape)), b[None]), axis=0),
        outside, inside,
    )


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)


def _rectangle(covariance, lower, upper):
    """Integrate the outer standardized coordinate about the nearest point.

    On each side of the constrained joint mode the normal log density drops
    at least quadratically. Also split at the two conditional transitions so
    steep edges of an almost singular pair are resolved at their own scale.
    """
    empty = jnp.any(lower == upper)
    lower, upper = jnp.where(empty, -1., lower), jnp.where(empty, 1., upper)
    scale = jnp.sqrt(covariance[0, 0])
    slope = covariance[1, 0] / scale
    variance = covariance[1, 1] - slope**2
    sigma = jnp.sqrt(variance)
    y0 = jnp.clip(0., lower[1], upper[1])
    x0 = jnp.clip(scale*slope*y0/covariance[1, 1], lower[0], upper[0])
    origin = x0/scale
    center = slope*origin
    normal = origin + slope*(center-jnp.clip(center, lower[1], upper[1])) / variance
    # Retain the density down to eps^3 relative to the nearest point.
    extent = jnp.sqrt(-6*jnp.log(jnp.asarray(jnp.finfo(scale.dtype).eps, scale.dtype)))

    def span(rate):
        positive = jnp.maximum(rate, 0.)
        return extent**2/(jnp.hypot(positive, extent) + positive)

    # Infinite endpoints are constants. Keep them out of scale and slope
    # derivatives even for cuts discarded below.
    left = jnp.maximum(jnp.where(jnp.isfinite(lower[0]), lower[0]-x0, -extent*scale)/scale,
                       -span(-normal))
    right = jnp.minimum(jnp.where(jnp.isfinite(upper[0]), upper[0]-x0, extent*scale)/scale,
                        span(normal))
    transitions = jnp.stack((lower[1], upper[1]))[:, None] - center
    offsets = jnp.array([-1., 0., 1.], dtype=scale.dtype)*sigma*extent
    near = jnp.isfinite(transitions) & (slope != 0)
    distances = jnp.where(near, transitions + offsets, 0.)
    near = near & (jnp.abs(distances) <= extent*jnp.abs(slope))
    cross = jnp.where(near, distances, 0.) / jnp.where(near, slope, 1.)
    # Each interior partition is arbitrary. Its two Leibniz terms cancel.
    # Coincident cuts must follow the same moving endpoint, since a discarded
    # zero-width panel contributes no derivative to its neighbour.
    partitions = jax.lax.stop_gradient(jnp.r_[0., cross.ravel()])
    cuts = jnp.where(partitions <= left, left, jnp.where(partitions >= right, right, partitions))
    cuts = jnp.sort(jnp.r_[left, cuts, right])
    width = jnp.diff(cuts)[:, None]
    t = cuts[:-1, None] + width*jnp.asarray((_NODES+1)/2, scale.dtype)
    q = interval_moments(center + slope*t, variance, lower[1], upper[1])
    log_w = (jnp.log(jnp.where(width > 0, width, 1.)) + jnp.log(jnp.asarray(_WEIGHTS/2, scale.dtype))
             - .5*(jnp.log(2*jnp.pi) + (origin+t)**2) + q.log_mass)
    log_w = jnp.where(width > 0, log_w, -jnp.inf)
    mass = logsumexp(log_w)
    w = jax.nn.softmax(log_w, axis=None)
    x = (w*t).sum()
    anchor = jnp.clip(center, lower[1], upper[1])
    local = q.mean - anchor
    y = (w*local).sum()
    dx, dy = (t-x)*scale, local-y
    cov = (w*dx*dy).sum()
    spread = jnp.array([[(w*dx**2).sum(), cov], [cov, (w*(dy**2 + q.variance)).sum()]])
    return Cells(jnp.where(empty, -jnp.inf, mass), jnp.stack((x0 + x*scale, anchor + y)), spread)


def _pair(covariance, lower, upper):
    first, _ = _split(jnp.zeros_like(lower), covariance, 0, lower[0], upper[0])
    lo = jnp.stack((lower.at[1].set(-jnp.inf), lower.at[1].set(upper[1]), lower))
    hi = jnp.stack((upper.at[1].set(lower[1]), upper.at[1].set(jnp.inf), upper))
    rest = jax.vmap(_rectangle, in_axes=(None, 0, 0))(covariance, lo, hi)
    return jax.tree.map(lambda a, b: jnp.concatenate((a[:2], b)), first, rest)


def _neutral(value, correct, neutral):
    # The primal is exact when both labels have equal weight. Preserve the
    # derivative of the mixture with respect to a likelihood-ratio perturbation.
    return value + jax.lax.stop_gradient(jnp.where(neutral, correct-value, 0.))


def statistics(eta, precision, bounds, log_selector):
    """Tilt a proper Gaussian and a binary log cavity by exact membership.

    The negative joint entropy is E log cavity + E log selector - log Z.
    Use the selected mixture covariance, including between-cell dispersion.
    Signed Gaussian sites are valid when the resulting belief is proper.
    """
    proper = gauss._pd_ok(precision) & jnp.isfinite(eta).all()
    p = jnp.where(proper, precision, jnp.eye(len(eta), dtype=eta.dtype))
    covariance = gauss._pd_inverse(p)
    mean = covariance @ jnp.where(proper, eta, 0.)
    support = selector_support(dict(bounds=bounds), jnp)
    limit = jnp.finfo(eta.dtype).max
    # A collapsed axis rules out the entire interior. Avoid conditioning
    # subsequent cuts on an impossible prefix.
    lo = jnp.where((bounds[:, 0] == -limit) | ~support[1], -jnp.inf, bounds[:, 0]-mean)
    hi = jnp.where((bounds[:, 1] == limit) | ~support[1], jnp.inf, bounds[:, 1]-mean)
    d = len(eta)
    if d == 1:
        cells, entropies = _split(jnp.zeros_like(mean), covariance, 0, lo[0], hi[0])
    elif d == 2:
        cells = _pair(covariance, lo, hi)
    else:
        cells = _successive(covariance, lo, hi)
    # A full or empty box leaves the continuous law unchanged.
    deterministic = ~support.all()
    normal = jax.nn.log_softmax(cells.log_mass)
    outer = logsumexp(jnp.where(deterministic, 0., normal[:-1]))
    to_selector = jnp.stack((outer, normal[-1]))
    to_selector = jnp.where(support, jnp.where(deterministic, 0., to_selector), NEG)
    allowed = support & log_support(log_selector) & ~jnp.isneginf(log_selector)
    feasible = allowed.any()
    safe = jnp.where(feasible, log_selector, 0.)
    active = jnp.where(feasible, allowed, support)
    safe = jnp.where(active, safe - jnp.max(jnp.where(active, safe, -jnp.inf)), -jnp.inf)
    # Last cell is the interior. In a deterministic box use the unchanged
    # Gaussian as a single cell and route it to the only feasible label.
    labels = jnp.arange(len(normal)) == len(normal)-1
    labels = jnp.where(deterministic, support[1], labels).astype(jnp.int32)
    log_weight = normal + safe[labels]
    log_z = logsumexp(log_weight)
    # Center before normalization. Subtracting a large rounded log Z from
    # two nearly equal remote tails can otherwise lose the unit total mass.
    weights = jax.nn.softmax(log_weight)
    shift = weights @ cells.offset
    centered = cells.offset - shift
    spread = jnp.tensordot(weights, cells.covariance, axes=1) + (centered.T * weights) @ centered
    neutral = deterministic | (safe[0] == safe[1])
    shift = _neutral(shift, 0., neutral)
    spread = _neutral(_sym(spread), covariance, neutral)
    matched = gauss._pd_inverse(spread)
    site_p = _neutral(_sym(matched-p), 0., neutral)
    site_eta = matched @ shift + site_p @ mean
    posterior = jax.nn.softmax(to_selector + safe)
    base = gauss._neg_entropy(p)
    if d == 1:
        energy = weights @ (jnp.where(weights > 0, jax.nn.log_softmax(log_weight), 0.) - entropies)
    else:
        correction = .5*(d - (p*spread).sum() - shift @ p @ shift)
        energy = base + correction + posterior @ jnp.where(active, safe, 0.) - log_z
    energy = _neutral(energy, base, neutral)
    valid = (proper & gauss._pd_ok(spread) & gauss._pd_ok(p+site_p)
             & jnp.isfinite(site_eta).all() & jnp.isfinite(energy)
             & (jnp.isfinite(log_selector) | jnp.isneginf(log_selector)).all()
             & jnp.isfinite(to_selector).all() & (log_support(to_selector) == support).all())
    live = feasible & valid
    return dict(tilted_mean=jnp.where(live, mean+shift, jnp.nan),
                tilted_covariance=jnp.where(live, spread, jnp.nan),
                selector=jnp.where(live, posterior, jnp.nan),
                log_mass=jnp.where(valid, to_selector, jnp.nan),
                site_eta=jnp.where(live, site_eta, 0.), site_precision=jnp.where(live, site_p, 0.),
                energy=jnp.where(live, energy, jnp.inf),
                proper=live, feasible=feasible, cavity_proper=proper)
