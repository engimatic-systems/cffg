"""D3.8 switched regression with D20 elimination on each ordered input."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cffg.kernels import gauss, mixg, multiparent_gaussian as affine, observed_mixture
from cffg.kernels.gaussian_projection import rank_evidence
from cffg.kernels.mixture_subspace import common_subspace


def _indices(dims):
    return np.repeat(np.arange(len(dims)), dims), np.concatenate([np.arange(d) for d in dims])


def _pack(dims, eta, precision, data):
    """Pack a block diagonal cavity without materializing any off-block products."""
    roles, axes = _indices(dims)
    h = eta[:, roles, axes]
    block = roles[:, None] == roles
    p = jnp.where(block, precision[:, roles[:, None], axes[:, None], axes], 0.)
    fixed = jnp.zeros_like(h, dtype=bool)
    point = jnp.zeros_like(h)
    for r, (value, present) in data.items():
        start = sum(dims[:r])
        cols = slice(start, start + dims[r])
        fixed = fixed.at[:, cols].set(present[:, None])
        point = point.at[:, cols].set(jnp.where(present[:, None], value, 0.))
    if data:
        h = jnp.where(fixed, 0., h)
        p = jnp.where(fixed[:, :, None] | fixed[:, None, :], jnp.eye(h.shape[-1], dtype=p.dtype), p)
    return h, p, fixed, point


def _condition(dims, eta, precision, params, data):
    parents = {r-1: v for r, v in data.items() if r}
    h, p, fixed, point = _pack(dims[1:], eta[:, 1:], precision[:, 1:], parents)
    if parents:
        # Unit padding has zero log determinant. Remove its entropy and
        # restore the actual point before publishing sufficient statistics.
        shift = jnp.einsum("mkij,mj->mki", params.matrix, point)
        params = params._replace(matrix=jnp.where(fixed[:, None, None], 0., params.matrix),
                                 offset=params.offset + shift)
    return h, p, params, fixed, point


def inputs(dims, observed, eta, precision, params, value, mask):
    data = affine.observations(dims, observed, value, mask)
    return _condition(dims, eta, precision, params, data)[:3]


def _live(selector, params):
    # Zero mass does not license an improper component to poison a live one.
    _, (a, b, w) = jax.vmap(mixg._active_components)(selector, params.matrix, params.offset, params.precision)
    return params._replace(matrix=a, offset=b, precision=w)


def _components(dims, observed, eta, precision, params, value, mask):
    """All recipients of all modes in one exclusive prefix/suffix sweep."""
    m, k = params.matrix.shape[:2]
    def flat(v):
        return v.reshape(m*k, *v.shape[2:])

    def copies(x):
        return None if x is None else jnp.repeat(x, k, axis=0)

    def by_role(x):
        return x.reshape(m, k, *x.shape[1:]).swapaxes(1, 2)

    channels = dict(A=flat(params.matrix), b=flat(params.offset), W=flat(params.precision))
    parts = affine.exclusive(copies(eta), copies(precision), channels, dims,
                             observed, copies(value), copies(mask))
    return tuple(map(by_role, parts))


class _Admission(NamedTuple):
    valid: jax.Array
    common: jax.Array
    resolved: jax.Array
    constant: jax.Array
    extra: jax.Array


def _chart(logs, h, p, generators, residual, linear, volume, proper):
    """Collapse on the recipient's shared range, retaining each eliminated volume."""
    live = mixg._selector_support(logs)
    finite = jnp.isfinite(h).all(-1) & jnp.isfinite(p).all((-2, -1)) & jnp.isfinite(volume)
    evidence = jax.vmap(rank_evidence)(generators, finite)
    space = common_subspace(evidence, live)
    augmented = jax.vmap(rank_evidence)(jnp.concatenate((generators, linear[:, None]), axis=1), finite)
    extra = (live & (augmented.rank > evidence.rank)).any()
    constant = ~(live & (evidence.rank > 0)).any()
    valid = (~live | (evidence.valid & augmented.valid)).all()
    # A flat initial direction may become anchored on the next sweep.
    # Persistent failure is diagnosed from the final cavity and node energy.
    active = space.common & space.resolved & ~constant & (proper | ~live).all()
    e, j = space.restrict(h, p)
    safe = jnp.where(active, j, jnp.eye(j.shape[-1], dtype=j.dtype))
    center = gauss._pd_solve(safe, e[..., None])[..., 0] @ space.embedding.T
    error = residual - (generators @ center[..., None])[..., 0]
    # A full-row-rank map fits every residual exactly. Discard only solve
    # roundoff here, before it is squared and mistaken for mode evidence.
    fits = (evidence.rank == generators.shape[-2]) & (linear == 0).all(-1)
    quadratic = jnp.where(fits, 0., (error * error).sum(-1)) + 2 * (linear * center).sum(-1)
    admission = _Admission(valid, space.common, space.resolved, constant, extra)
    return volume + quadratic, (center, (fits | ~live).all()), space, admission, active


def _collapse(logs, h, p, cost, space, admission, active):
    live = mixg._selector_support(logs)
    e, j = space.restrict(h, p)
    safe = jnp.where(active, j, jnp.eye(j.shape[-1], dtype=j.dtype))
    log_mass = -.5 * (cost + gauss._pd_logdet(safe))
    result = mixg._collapse(logs + log_mass, e, safe, support=live)
    pair = space.lift(result.eta, result.precision)
    # A single branch is already a Gaussian potential. Its natural parameters
    # need no change of basis, normalization or inverse moment conversion.
    sole = (live.sum() == 1) & active
    pair = tuple(jnp.where(sole, direct[jnp.argmax(live)], jnp.where(active, x, 0.))
                 for direct, x in zip((h, p), pair, strict=True))
    return tuple(mixg._nan_unless(admission.valid, x) for x in pair)


def _joint_at(dims, observed, anchors, eta, precision, params, value, mask):
    """Schur derivatives on a fixed support, including the log volume.

    One joint inverse gives every marginal. Divide out its incoming potential
    and evaluate at the stationary point in the shared chart. No derivative
    of an arbitrary singular-vector basis enters this identity.
    """
    data = affine.observations(dims, observed, value, mask)
    h, p, fixed, point = _pack(dims, eta, precision, data)
    center, fits = anchors
    w = params.precision
    identity = jnp.broadcast_to(jnp.eye(dims[0], dtype=w.dtype), w.shape)
    design = jnp.concatenate((identity, -params.matrix), axis=-1)
    offset = params.offset - jnp.einsum("mkij,mj->mki", design, point)
    design = jnp.where(fixed[:, None, None], 0., design)
    weighted = design.swapaxes(-1, -2) @ w
    joint = p[:, None] + weighted @ design
    rhs = h[:, None] + (weighted @ offset[..., None])[..., 0]
    # A transient improper joint has no normalized derivative. Do not let
    # the branch-safe inverse certify a gradient at such a point.
    cov = jnp.where(gauss._pd_ok(joint)[..., None, None], gauss._pd_inverse(joint), jnp.nan)
    mean = (cov @ rhs[..., None])[..., 0]
    volume = gauss._pd_logdet(joint) - gauss._pd_logdet(w)

    col = np.arange(max(dims))
    keep = col < np.asarray(dims)[:, None]
    index = np.where(keep, np.cumsum((0, *dims[:-1]))[:, None] + col, 0)
    marginal = cov[:, :, index[..., None], index[:, None, :]]
    padding = jnp.eye(max(dims), dtype=w.dtype) * ~keep[:, None]
    j = gauss._pd_inverse(jnp.where(keep[..., None] & keep[:, None, :], marginal, padding))
    mu = jnp.where(keep, mean[:, :, index], 0.)
    natural = (j @ mu[..., None])[..., 0]
    e = natural.swapaxes(1, 2) - eta[:, :, None]
    l = (j - padding).swapaxes(1, 2) - precision[:, :, None]
    # Evaluate the minimized square in residual coordinates. The envelope
    # theorem holds the other legs fixed at their conditional means.
    shift = (j @ (center.swapaxes(1, 2) - mu)[..., None])[..., 0]
    conditional = mean[:, :, None] + jnp.einsum("mknrd,mkrd->mkrn", cov[..., index], shift)
    roles, axes = _indices(dims)
    own = np.arange(len(dims))[:, None] == roles
    point = center.swapaxes(1, 2)[..., axes]
    anchor = jax.lax.stop_gradient(jnp.where(own, point, conditional))
    others = jnp.where(own, 0., anchor)
    residual = offset[:, :, None] - anchor @ design.swapaxes(-1, -2)
    square = (residual * (residual @ w)).sum(-1)
    square += (others * (others @ p[:, None] - 2 * h[:, None, None])).sum(-1)
    # When every target fits the residual, its minimum is common to all
    # components. Only the determinant terms affect relative weights.
    cost = volume[..., None] - gauss._pd_logdet(j) + jnp.where(fits[:, None], 0., square)
    return e, l, cost.swapaxes(1, 2)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def _potentials(dims, observed, selector, eta, precision, params, value, mask):
    parts = _components(dims, observed, eta, precision, params, value, mask)
    chart = jax.vmap(jax.vmap(_chart, (None,) + (0,) * len(parts)))
    cost, anchors, space, admission, active = chart(selector, *parts)
    return (*parts[:2], cost), (anchors, space, admission, active)


@_potentials.defjvp
def _potentials_jvp(dims, observed, primals, tangents):
    selector, *inputs = primals
    result, geometry = _potentials(dims, observed, selector, *inputs)
    # The center is stationary within the chart. Hold it, pivoting and rank
    # choices fixed while differentiating the Gaussian integrals.
    _, tangent = jax.jvp(partial(_joint_at, dims, observed, geometry[0]),
                         tuple(inputs), tangents[1:])

    def zero(x):
        return jnp.zeros_like(x, dtype=jax.dtypes.float0 if x.dtype == bool else x.dtype)

    fixed = jax.tree.map(zero, geometry)
    return (result, geometry), (tangent, fixed)


@partial(jax.jit, static_argnums=(0, 1))
def project(dims, observed, selector, eta, precision, params, value, mask):
    parts, (_, space, admission, active) = _potentials(
        dims, observed, selector, eta, precision, _live(selector, params), value, mask
    )
    collapse = jax.vmap(jax.vmap(_collapse, (None,) + (0,) * 6))
    e, j = collapse(selector, *parts, space, admission, active)
    data = affine.observations(dims, observed, value, mask)
    enabled = jnp.ones(eta.shape[:2], dtype=bool)
    for r, (_, present) in data.items():
        enabled = enabled.at[:, r].set(~present)
    if 0 in data:
        informative = data[0][1]
    else:
        informative = (eta[:, 0] != 0).any(-1) | (precision[:, 0] != 0).any((-2, -1))
    enabled = enabled.at[:, 1:].set(enabled[:, 1:] & informative[:, None])
    return (jnp.where(enabled[..., None], e, 0.), jnp.where(enabled[..., None, None], j, 0.),
            admission, enabled)


def messages(dims, observed, selector, eta, precision, params, value, mask):
    data = affine.observations(dims, observed, value, mask)
    h, p, joint, *_ = _condition(dims, eta, precision, params, data)
    if 0 in data:
        y, active = data[0]
        measurements = jnp.where(active[:, None], y, 0.)
        evidence = jax.vmap(observed_mixture._condition)(selector, h, p, measurements, active, joint)[0]
        label = evidence - evidence.max(-1, keepdims=True)
    else:
        label = mixg.mixlin_to_selector(eta[:, 0, :dims[0]], precision[:, 0, :dims[0], :dims[0]],
                                       h, p, joint.matrix, joint.offset, joint.precision, selector=selector)
    e, j, _, _ = project(dims, observed, selector, eta, precision, params, value, mask)
    return label, tuple((e[:, r, :d], j[:, r, :d, :d]) for r, d in enumerate(dims))


def _sensor_args(selector, h, p, params, value, mask):
    return (selector, jnp.stack((jnp.zeros_like(h), h), axis=1),
            jnp.stack((jnp.zeros_like(p), p), axis=1), params, value, mask)


def energy(dims, observed, selector, eta, precision, params, value, mask):
    data = affine.observations(dims, observed, value, mask)
    h, p, joint, fixed, _ = _condition(dims, eta, precision, _live(selector, params), data)
    if 0 in data:
        cost = observed_mixture.energy(*_sensor_args(selector, h, p, joint, *data[0]))
        return cost + .5 * fixed.sum(-1) * (1 + gauss._LOG2PI)
    d = dims[0]
    return mixg.mixlin_energy(eta[:, 0, :d], precision[:, 0, :d, :d], h, p, selector,
                              joint.matrix, joint.offset, joint.precision, fixed_dimensions=fixed.sum(-1))


def statistics(dims, observed, selector, eta, precision, params, value, mask, *, centered):
    data = affine.observations(dims, observed, value, mask)
    h, p, joint, fixed, point = _condition(dims, eta, precision, _live(selector, params), data)
    d = dims[0]
    extra = {}
    if 0 in data:
        fields = observed_mixture.statistics(*_sensor_args(selector, h, p, joint, *data[0]), centered=True)
        extra = {"log_evidence": fields.pop("log_evidence")}
        stats = mixg.CenteredLinearStats(**fields)
    else:
        stats = mixg.mixlin_centered_stats(eta[:, 0, :d], precision[:, 0, :d, :d], h, p, selector,
                                            joint.matrix, joint.offset, joint.precision)
    if any(r > 0 for r in data):
        free = ~fixed[:, None, None, :]
        x = jnp.where(fixed[:, None], point[:, None], stats.mean[..., d:])
        stats = stats._replace(mean=stats.mean.at[..., d:].set(x),
                               cov_yx=jnp.where(free, stats.cov_yx, 0.),
                               cov_xx=jnp.where(free & free.swapaxes(-1, -2), stats.cov_xx, 0.))
    if centered:
        return {**stats._asdict(), **extra}
    sums = jax.vmap(mixg.weighted_regression)(stats)
    return dict(responsibility=sums.responsibility, Syy=sums.syy, Syx=sums.syx,
                Sxx=sums.sxx, proper=sums.proper, **extra)
