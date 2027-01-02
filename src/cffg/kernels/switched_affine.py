"""D3.8 switched regression with D20 elimination on each ordered input."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cffg.kernels import gauss, mixg, multiparent_gaussian as affine, observed_mixture
from cffg.kernels.gaussian_projection import rank_evidence
from cffg.kernels.mixture_subspace import common_subspace


def _parents(dims, eta, precision, data):
    """Pack a block diagonal cavity without materializing any off-block products."""
    roles = np.repeat(np.arange(1, len(dims)), dims[1:])
    axes = np.concatenate([np.arange(d) for d in dims[1:]])
    h = eta[:, roles, axes]
    block = roles[:, None] == roles
    p = jnp.where(block, precision[:, roles[:, None], axes[:, None], axes], 0.)
    fixed = jnp.zeros_like(h, dtype=bool)
    point = jnp.zeros_like(h)
    for r, (value, present) in data.items():
        if r:
            start = sum(dims[1:r])
            cols = slice(start, start + dims[r])
            fixed = fixed.at[:, cols].set(present[:, None])
            point = point.at[:, cols].set(jnp.where(present[:, None], value, 0.))
    return h, p, fixed, point


def _condition(dims, eta, precision, params, data):
    h, p, fixed, point = _parents(dims, eta, precision, data)
    if any(r > 0 for r in data):
        # Unit padding has zero log determinant. Remove its entropy and
        # restore the actual point before publishing sufficient statistics.
        h = jnp.where(fixed, 0., h)
        p = jnp.where(fixed[:, :, None] | fixed[:, None, :], jnp.eye(h.shape[-1], dtype=p.dtype), p)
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


def _project(logs, h, p, generators, residual, linear, volume, proper):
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
    log_mass = -.5 * (volume + gauss._pd_logdet(safe) + quadratic)
    result = mixg._collapse(logs + log_mass, e, safe, support=live)
    pair = space.lift(result.eta, result.precision)
    return (tuple(mixg._nan_unless(valid, jnp.where(active, x, 0.)) for x in pair),
            _Admission(valid, space.common, space.resolved, constant, extra))


@partial(jax.jit, static_argnums=(0, 1))
def project(dims, observed, selector, eta, precision, params, value, mask):
    parts = _components(dims, observed, eta, precision, _live(selector, params), value, mask)
    (e, j), admission = jax.vmap(jax.vmap(_project, (None,) + (0,) * len(parts)))(selector, *parts)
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
