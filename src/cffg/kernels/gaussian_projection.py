"""Source rank, forward images and their derivatives for affine Gaussian rules."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from cffg.kernels.arithmetic import subtract_product
from cffg.kernels.efrules import _pd_solve


class GaussianComponent(NamedTuple):
    eta: jax.Array
    precision: jax.Array
    normalizable: jax.Array
    valid: jax.Array


class RankEvidence(NamedTuple):
    rank: jax.Array
    generator: jax.Array
    resolved: jax.Array
    valid: jax.Array


def rank_evidence(factor, finite):
    scaled = jnp.where(jnp.isfinite(factor), factor, 0.0)
    for axis in (0, 1):
        scale = jnp.max(jnp.abs(scaled), axis=axis, keepdims=True)
        # A zero row/column stays zero; the dummy divisor adds no information.
        scaled = scaled / jnp.where(scale > 0, scale, 1.0)
    singular = jnp.linalg.svd(scaled, compute_uv=False, full_matrices=False)
    # Only numerically independent directions may define a normalized density.
    tolerance = 16 * max(factor.shape) * jnp.finfo(factor.dtype).eps * singular[0]
    rank = jnp.sum(singular > tolerance)
    # A value above roundoff but below the independence threshold is ambiguous.
    ambiguous = (singular > tolerance / 8) & (singular <= tolerance)
    return RankEvidence(rank, factor, ~ambiguous.any(), finite & jnp.isfinite(singular).all())


def likelihood_axes(eta, precision):
    """In x = diag(1/scale) U v the incoming precision is diagonal."""
    scale = jnp.sqrt(jnp.where(jnp.diag(precision) > 0, jnp.diag(precision), 1.))
    corr = (precision / scale[:, None]) / scale[None, :]
    values, axes = jnp.linalg.eigh(corr)
    roots = jnp.sqrt(jnp.maximum(values, 0.))
    scaled_eta = eta / scale
    natural = axes.T @ scaled_eta
    # A resolvable null-space linear tilt survives. Rounding the dot product
    # for a strong observation in its supported direction can mimic a tilt.
    error = len(eta) * jnp.finfo(eta.dtype).eps * (abs(axes.T) @ abs(scaled_eta))
    natural = jnp.where((roots == 0) & (abs(natural) <= error), 0., natural)
    return roots, axes, scale, natural


class _ImageChannels(NamedTuple):
    basis: jax.Array
    finite: jax.Array
    unscaled_free: jax.Array
    norms: jax.Array
    target: jax.Array
    tilt: jax.Array
    active: jax.Array
    logdet: jax.Array

    @property
    def free(self):
        return self.unscaled_free / self.norms


def image_channels(eta, precision, design):
    """Whiten informed coordinates and normalize each mapped free column."""
    roots, axes, scale, natural = likelihood_axes(eta, precision)
    image = (design / scale) @ axes
    cutoff = len(eta) * jnp.finfo(eta.dtype).eps * (roots.max() ** 2)
    active = roots**2 > cutoff
    # The eigensolve and dot product can leave cancellation noise on a
    # numerically flat axis even when the corresponding root is positive.
    error = 8 * len(eta) * jnp.finfo(eta.dtype).eps * (abs(axes.T) @ abs(eta / scale))
    natural = jnp.where(~active & (abs(natural) <= error), 0, natural)
    reciprocal = jnp.where(active, 1 / jnp.where(active, roots, 1), 0)
    finite = image * reciprocal
    # Suppress dot-product cancellation before normalizing a null direction.
    error = 8 * len(eta) * jnp.finfo(eta.dtype).eps * (abs(design / scale) @ abs(axes))
    flat = jnp.where(active | (abs(image) <= error), 0, image)
    # Only the span of each free direction matters. Normalization prevents
    # a large transform column from masking an independent small one.
    norms = abs(flat).max(axis=0)
    norms = jnp.where(norms > 0, norms, 1.)
    rhs = jnp.where(active, 0, natural) / norms
    logdet = 2 * (
        jnp.log(scale).sum()
        + jnp.log(jnp.where(active, roots, 1)).sum()
        + jnp.log(jnp.where((~active) & (norms > 0), norms, 1)).sum()
    )
    divisor = jnp.where(active, roots, norms)
    basis = axes / scale[:, None] / divisor
    return _ImageChannels(basis, finite, flat, norms, reciprocal * natural, rhs, active, logdet)


def _free_image(free, tilt):
    """Certify rank in local units, but keep the residual basis orthogonal."""
    rank = rank_evidence(free, jnp.isfinite(free).all())
    left, singular, right = jnp.linalg.svd(free, full_matrices=True)
    active = jnp.arange(len(singular)) < rank.rank
    reciprocal = jnp.where(active, 1. / jnp.where(active, singular, 1.), 0.)
    pinv = (right[:len(singular)].T * reciprocal) @ left[:, :len(singular)].T
    # An invisible tilt in the free input has no finite integral.
    null = jnp.arange(len(tilt)) >= rank.rank
    error = 16 * len(tilt) * jnp.finfo(tilt.dtype).eps * (abs(right) @ abs(tilt))
    visible = (~null | (abs(right @ tilt) <= error)).all()
    valid = visible & rank.valid & rank.resolved & jnp.isfinite(reciprocal).all()
    projected = jnp.arange(len(free)) >= rank.rank
    return jnp.where(projected[:, None], left.T, 0.), pinv, projected, valid


def _forward_projection(eta, precision, matrix, noise):
    """Remove the free image before any finite gain sets a numerical scale."""
    image = image_channels(eta, precision, matrix)
    rows, pinv, projected, valid = _free_image(image.free, image.tilt)
    pinv = jnp.where(image.active[:, None], 0., pinv)
    tilt = pinv.T @ image.tilt
    # Project both noise roots first. Unit padding on eliminated rows adds
    # no information because their design and right-hand side are zero.
    chol = jnp.linalg.cholesky(noise)
    rhs = jnp.column_stack((rows.T, tilt))
    solved = jax.lax.linalg.triangular_solve(chol, rhs, left_side=True, lower=True)
    process, shift = solved[:, :-1], solved[:, -1]
    residual = image.finite
    if min(matrix.shape) > 1:
        # Subtract a multiple of the free image before applying the rounded
        # annihilator. Its last-bit error can otherwise multiply a huge gain.
        fit = (pinv @ matrix) / image.norms[:, None]
        adjusted = subtract_product(matrix, image.unscaled_free, fit)
        residual = adjusted @ jnp.where(image.active, image.basis, 0.)
    source = rows @ residual
    pad = jnp.diag((~projected).astype(eta.dtype))
    root = jnp.linalg.qr(jnp.vstack((process, source.T, pad)), mode="r")
    center = image.target - image.finite.T @ tilt
    target = source @ center - process.T @ shift
    whitened = jax.lax.linalg.triangular_solve(
        root, jnp.column_stack((rows, target)), left_side=True, transpose_a=True,
    )
    design = whitened[:, :-1]
    correction = design.T @ whitened[:, -1]
    linear = tilt + correction
    valid &= jnp.isfinite(root).all() & jnp.isfinite(image.free).all()
    component = GaussianComponent(linear, design.T @ design, projected.all(), valid)
    return component, image, pinv, residual, center, correction


@jax.custom_jvp
def partial_forward(eta, precision, matrix, offset, noise):
    component, *_ = _forward_projection(eta, precision, matrix, noise)
    return component._replace(eta=component.eta + component.precision @ offset)


@partial_forward.defjvp
def _partial_forward_jvp(primals, tangents):
    # Differentiate the integral at the conditional mode m+B(y-offset).
    # Its free part solves the residual equation in the same output units.
    eta, precision, matrix, offset, noise = primals
    de, dp, da, db, dw = tangents
    component, image, pinv, residual, center, correction = _forward_projection(eta, precision, matrix, noise)
    h, p = component.eta, component.precision
    solution = _pd_solve(noise, jnp.column_stack((h, p)))
    v, c = solution[:, 0], solution[:, 1:]
    m = center - residual.T @ correction
    gain = residual.T @ p
    m = image.basis @ (m + pinv @ (v - image.finite @ m))
    gain = image.basis @ (gain + pinv @ (jnp.eye(len(h), dtype=h.dtype) - c - image.finite @ gain))
    cross = p @ da @ gain
    dg = c.T @ dw @ c + gain.T @ dp @ gain - cross - cross.T
    dh = c.T @ dw @ v + p @ da @ m + gain.T @ (de - dp @ m - da.T @ h)
    zero = jnp.zeros((), dtype=jax.dtypes.float0)
    tangent = GaussianComponent(dh + dg @ offset + p @ db, dg, zero, zero)
    return component._replace(eta=h + p @ offset), tangent
