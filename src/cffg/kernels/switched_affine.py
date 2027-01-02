"""D3 with two independent input cavities and a single switching label.

For messages to the output, selector, and for joint statistics, concatenate
the free parents. For a message to one parent, integrate the other first.
Their informative subspaces need not agree in the concatenated coordinates.
"""

import jax
import jax.numpy as jnp

from cffg.kernels import gauss, mixg, observed_mixture
from cffg.kernels.gaussian_components import forward_component


def _role(dims, i, eta, precision):
    d = dims[i]
    return eta[:, i, :d], precision[:, i, :d, :d]


def _columns(dims, i):
    return slice(None, dims[1]) if i == 1 else slice(dims[1], None)


def inputs(dims, observed, eta, precision, params, value, mask):
    """Substitute measured inputs before inference, without a delta entropy."""
    if observed in (1, 2):
        # A known input contributes only its affine shift. Identity padding
        # preserves the determinant. A missing input remains a free variable.
        cols, d = _columns(dims, observed), dims[observed]
        bound = mask != 0
        point = jnp.where(bound[:, None], value, 0.)
        block = params.matrix[..., cols]
        shift = jnp.einsum("mkij,mj->mki", block, point)
        matrix = params.matrix.at[..., cols].set(jnp.where(bound[:, None, None, None], 0., block))
        params = params._replace(matrix=matrix, offset=params.offset + shift)
        eta = eta.at[:, observed, :d].set(0.)
        precision = precision.at[:, observed, :d, :d].set(
            jnp.where(bound[:, None, None], jnp.eye(d, dtype=eta.dtype), 0.))
    x, px = _role(dims, 1, eta, precision)
    u, pu = _role(dims, 2, eta, precision)
    return jnp.concatenate((x, u), -1), jax.vmap(jax.scipy.linalg.block_diag)(px, pu), params


def _reduce(h, p, matrix, offset, noise):
    projected = jax.vmap(forward_component, (None, None, 0, 0, 0))(h, p, matrix, offset, noise)
    # A vacuous cavity can precede the first arrival of the other parent.
    # The finite placeholder is discarded until the image is normalizable.
    safe = jnp.where(projected.normalizable[:, None, None], projected.precision,
                     jnp.eye(matrix.shape[-2], dtype=h.dtype))
    shifted = gauss._pd_solve(safe, projected.eta[..., None])[..., 0]
    constant = (projected.precision == 0).all((-1, -2)) & (projected.eta == 0).all(-1)
    return shifted, safe, projected.normalizable, constant, projected.valid


_reduce_rows = jax.jit(jax.vmap(_reduce))


def to_parent(dims, target, eta, precision, selector, params):
    """Return the Gaussian channel to one free parent and its admission flags."""
    other = _columns(dims, 3 - target)
    matrix = params.matrix[..., other]
    b, w, proper, constant, valid = _reduce_rows(
        eta[..., other], precision[..., other, other], matrix, params.offset, params.precision
    )
    live = mixg._selector_support(selector)
    # If every projected likelihood is constant, its scale cancels from the
    # message to this parent. A mixture of flat and informative rows cannot.
    flat = (constant | ~live).all(-1)
    a = jnp.where(flat[:, None, None, None], 0., params.matrix[..., _columns(dims, target)])
    return a, b, w, (proper | ~live).all(-1) | flat, (valid | ~live).all(-1)


def _sensor_args(selector, h, p, params, value, mask):
    # The observed-output kernel reads the input at logical role one.
    return (selector, jnp.stack((jnp.zeros_like(h), h), axis=1),
            jnp.stack((jnp.zeros_like(p), p), axis=1), params, value, mask)


def _admit(value, ready, valid):
    shape = (-1,) + (1,) * (value.ndim - 1)
    return mixg._nan_unless(valid.reshape(shape), jnp.where(ready.reshape(shape), value, 0.))


def messages(dims, observed, selector, eta, precision, params, value, mask):
    h, p, joint = inputs(dims, observed, eta, precision, params, value, mask)
    y, py = _role(dims, 0, eta, precision)
    args = joint.matrix, joint.offset, joint.precision
    if observed == 0:
        active = mask != 0
        measurements = jnp.where(active[:, None], value, 0.)
        evidence = jax.vmap(observed_mixture._condition)(selector, h, p, measurements, active, joint)[0]
        label = evidence - evidence.max(-1, keepdims=True)
    else:
        label = mixg.mixlin_to_selector(y, py, h, p, *args)
    out = mixg.mixlin_forward(h, p, selector, *args)
    if observed == 0:
        out = tuple(jnp.where(active.reshape((-1,) + (1,) * (v.ndim - 1)), 0., v) for v in out)
    rows = [out]
    for target in (1, 2):
        a, b, w, ready, valid = to_parent(dims, target, h, p, selector, joint)
        if observed == 0:
            pair = jax.vmap(observed_mixture._backward)(selector, measurements, active, a, b, w)
        else:
            pair = mixg.mixlin_backward(y, py, selector, a, b, w)
        rows.append(tuple(_admit(v, ready, valid) for v in pair))
    return label, tuple(rows)


def energy(dims, observed, selector, eta, precision, params, value, mask):
    h, p, joint = inputs(dims, observed, eta, precision, params, value, mask)
    if observed == 0:
        return observed_mixture.energy(*_sensor_args(selector, h, p, joint, value, mask))
    fixed = None if observed is None else mask * dims[observed]
    return mixg.mixlin_energy(*_role(dims, 0, eta, precision), h, p, selector,
                              joint.matrix, joint.offset, joint.precision, fixed_dimensions=fixed)


def statistics(dims, observed, selector, eta, precision, params, value, mask, *, centered):
    h, p, joint = inputs(dims, observed, eta, precision, params, value, mask)
    if observed == 0:
        return observed_mixture.statistics(*_sensor_args(selector, h, p, joint, value, mask),
                                           centered=centered)
    stats = mixg.mixlin_centered_stats(*_role(dims, 0, eta, precision), h, p, selector,
                                        joint.matrix, joint.offset, joint.precision)
    if observed in (1, 2):
        # Remove the unit padding before publishing moments or accumulating counts.
        end = dims[0] + dims[1]
        span = slice(dims[0], end) if observed == 1 else slice(end, None)
        point = jnp.where(mask[:, None, None] != 0, value[:, None], stats.mean[..., span])
        free = jnp.ones_like(h, dtype=bool).at[:, _columns(dims, observed)].set(mask[:, None] == 0)
        x = free[:, None, None, :]
        stats = stats._replace(mean=stats.mean.at[..., span].set(point),
                               cov_yx=jnp.where(x, stats.cov_yx, 0.),
                               cov_xx=jnp.where(x & x.swapaxes(-1, -2), stats.cov_xx, 0.))
    if centered:
        return stats._asdict()
    sums = jax.vmap(mixg.weighted_regression)(stats)
    return dict(responsibility=sums.responsibility, Syy=sums.syy, Syx=sums.syx,
                Sxx=sums.sxx, proper=sums.proper)
