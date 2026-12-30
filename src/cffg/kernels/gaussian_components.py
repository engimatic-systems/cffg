"""Rank and arithmetic certificates for normalized linear-mixture components."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from cffg.kernels import gauss
from cffg.kernels.arithmetic import subtract_product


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


def _column_evidence(generator, matrix, spectral_error):
    """Certify rank before rounding a Gram matrix, independently of coordinate units."""
    generator, matrix, spectral_error = jax.lax.stop_gradient((generator, matrix, spectral_error))
    factor = generator @ matrix
    product_scale = jnp.abs(generator) @ jnp.abs(matrix)
    finite = jnp.all(jnp.isfinite(factor)) & jnp.all(jnp.isfinite(product_scale))
    # Equilibration must not amplify cancellation in a nullspace projection.
    error = 16 * matrix.shape[0] * jnp.finfo(factor.dtype).eps * product_scale + spectral_error
    factor = jnp.where(jnp.abs(factor) > error, factor, 0.0)
    return _rank_evidence(factor, finite)


def _rank_evidence(factor, finite):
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


def _full_column_rank(generator, matrix, spectral_error):
    evidence = _column_evidence(generator, matrix, spectral_error)
    return evidence.rank == matrix.shape[1], evidence.valid


def _source_channels(eta, precision, proper):
    """Write precision = B.T B and eta = B.T target + flat in source units."""
    diagonal = jnp.diag(precision)
    units = jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1.))
    correlation = precision / units[:, None] / units[None, :]
    projection = _schur_projection(correlation, correlation, proper)
    axes = projection.eigenvectors
    retained = projection.eigenvalues > 0
    roots = jnp.sqrt(jnp.where(retained, projection.eigenvalues, 1.))
    channel = jnp.where(retained[:, None], roots[:, None] * axes.T * units, 0.)
    scaled = eta / units
    natural = axes.T @ scaled
    # A supported observation can leave dot-product roundoff on a null axis.
    error = 16 * len(eta) * jnp.finfo(eta.dtype).eps * (jnp.abs(axes.T) @ jnp.abs(scaled))
    flat = units * (axes @ jnp.where(~retained & (jnp.abs(natural) > error), natural, 0.))
    target = jnp.where(retained, natural / roots, 0.)
    return channel, target, flat, retained.sum(), projection.valid


def backward_projection(eta, precision, matrix, noise_precision, proper):
    """Integrate supported channels in noise units, keeping null rows exactly zero.

    With W = L L.T, pivoted QR rotates B inv(L.T) to U. Whiten [U, target]
    by the total covariance I + U U.T. A flat tilt shifts the process mean
    by inv(W) flat and survives separately as a linear term.
    """
    channel, target, flat, rank, valid = _source_channels(eta, precision, proper)
    noise = jnp.linalg.cholesky(noise_precision)
    whitened = jax.lax.linalg.triangular_solve(noise, channel.T, left_side=True, lower=True).T
    rotation, triangular, pivots = jax.lax.linalg.qr(whitened, pivoting=True)
    keep = jnp.arange(len(eta)) < rank
    u = jnp.where(keep[:, None], triangular[:, jnp.argsort(pivots)], 0.)
    shift = jax.lax.linalg.triangular_solve(noise, flat[:, None], left_side=True, lower=True)
    rhs = jnp.where(keep, rotation.T @ target - (u @ shift)[:, 0], 0.)
    identity = jnp.eye(len(eta), dtype=eta.dtype)
    total = jnp.linalg.qr(jnp.vstack((u.T, identity)), mode="r")
    scaled = jax.lax.linalg.triangular_solve(
        total, jnp.column_stack((u, rhs)), left_side=True, transpose_a=True,
    )
    scaled = jnp.where(keep[:, None], scaled, 0.)
    root = scaled[:, :-1] @ noise.T
    linear = flat + root.T @ scaled[:, -1]

    # Bound cancellation when restoring physical units before testing F A.
    tolerance = 16 * len(eta) * jnp.finfo(eta.dtype).eps
    error = tolerance * (jnp.abs(scaled[:, :-1]) @ jnp.abs(noise.T)) @ jnp.abs(matrix)
    evidence = _column_evidence(jnp.where(proper, identity, root), matrix,
                                jnp.where(proper, 0., error))
    valid &= jnp.isfinite(error).all() & jnp.isfinite(linear).all()
    evidence = evidence._replace(valid=evidence.valid & (proper | valid))
    return root, linear, evidence


def backward_evidence(precision, matrix, proper, noise_precision=None):
    """Certify the same likelihood generator used in the backward message."""
    if noise_precision is None:
        noise_precision = jnp.eye(len(precision), dtype=precision.dtype)
    eta = jnp.zeros(len(precision), dtype=precision.dtype)
    return backward_projection(eta, precision, matrix, noise_precision, proper)[2]


def _free_image(free, tilt):
    """Certify rank in local units, but keep the residual basis orthogonal."""
    rank = _rank_evidence(free, jnp.isfinite(free).all())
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
    image = gauss._image_channels(eta, precision, matrix)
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
def _partial_forward(eta, precision, matrix, offset, noise):
    component, *_ = _forward_projection(eta, precision, matrix, noise)
    return component._replace(eta=component.eta + component.precision @ offset)


@_partial_forward.defjvp
def _partial_forward_jvp(primals, tangents):
    # Differentiate the integral at the conditional mode m+B(y-offset).
    # Its free part solves the residual equation in the same output units.
    eta, precision, matrix, offset, noise = primals
    de, dp, da, db, dw = tangents
    component, image, pinv, residual, center, correction = _forward_projection(eta, precision, matrix, noise)
    h, p = component.eta, component.precision
    solution = gauss._pd_solve(noise, jnp.column_stack((h, p)))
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


def forward_component(eta_i, precision_i, matrix, offset, noise_precision):
    """Forward image rank remains authoritative after matrix reconstruction."""
    proper_input = gauss._resolved_precision(precision_i)
    identity = jnp.eye(len(eta_i), dtype=eta_i.dtype)
    partial = _partial_forward(
        jnp.where(proper_input, 0., eta_i), jnp.where(proper_input, identity, precision_i),
        jnp.where(proper_input, 0., matrix), jnp.where(proper_input, 0., offset),
        jnp.where(proper_input, jnp.eye(len(offset), dtype=eta_i.dtype), noise_precision),
    )
    source = jnp.where(proper_input, precision_i, identity)
    covariance_i = gauss._pd_inverse(source)
    mean_i = gauss._pd_solve(source, eta_i)
    covariance_noise = gauss._pd_inverse(noise_precision)
    covariance = covariance_noise + matrix @ covariance_i @ matrix.T
    precision = gauss._pd_inverse(covariance)
    eta = precision @ (offset + matrix @ mean_i)
    covariance_valid = (
        gauss._pd_ok(covariance_i) & gauss._pd_ok(covariance_noise)
        & gauss._pd_ok(covariance) & gauss._pd_ok(precision)
    )
    normalizable = proper_input | partial.normalizable
    precision = jnp.where(proper_input, precision, partial.precision)
    eta = jnp.where(proper_input, eta, partial.eta)
    valid = (
        gauss._pd_ok(noise_precision) & gauss._psd_ok(precision_i)
        & jnp.all(jnp.isfinite(matrix)) & jnp.all(jnp.isfinite(offset))
        & jnp.all(jnp.isfinite(eta_i)) & jnp.all(jnp.isfinite(eta))
        & jnp.all(jnp.isfinite(precision))
        & jnp.where(proper_input, covariance_valid, partial.valid)
        & jnp.where(normalizable, gauss._pd_ok(precision), True)
    )
    return GaussianComponent(eta, precision, normalizable, valid)


def _apply_projection(root, linear, matrix, offset):
    design = root @ matrix
    h = matrix.T @ (linear - root.T @ (root @ offset))
    return h, design.T @ design


@jax.custom_jvp
def _partial_backward(eta, precision, matrix, offset, noise, proper):
    root, linear, evidence = backward_projection(eta, precision, matrix, noise, proper)
    return (*_apply_projection(root, linear, matrix, offset), evidence)


@_partial_backward.defjvp
def _partial_backward_jvp(primals, tangents):
    # A rank-deficient QR has no unique basis derivative. Differentiate
    # the Gaussian integral at its conditional mode instead.
    eta, precision, matrix, offset, noise, proper = primals
    de, dp, da, db, dw, _ = tangents
    root, linear, evidence = backward_projection(eta, precision, matrix, noise, proper)
    result = (*_apply_projection(root, linear, matrix, offset), evidence)
    g = root.T @ root
    gain = gauss._pd_solve(noise + precision, noise)
    # Solve for I - gain directly to retain small directions near identity.
    complement = gauss._pd_solve(noise, g)
    mode = gauss._pd_solve(noise, linear)
    dg = gain.T @ dp @ gain + complement.T @ dw @ complement
    dh = gain.T @ (de - dp @ mode) + complement.T @ (dw @ mode)

    def canonical(h, j, a, b):
        return a.T @ (h - j @ b), a.T @ j @ a, evidence

    _, tangent = jax.jvp(canonical, (linear, g, matrix, offset), (dh, dg, da, db))
    return result, tangent


def backward_component(eta_o, precision_o, matrix, offset, noise_precision):
    """Check the generating factor's input rank, not its rounded Gram matrix."""
    return backward_with_evidence(eta_o, precision_o, matrix, offset, noise_precision)[0]


def backward_with_evidence(eta_o, precision_o, matrix, offset, noise_precision):
    # A rounded outer product can admit a Cholesky factor despite a flat axis.
    proper_output = gauss._resolved_precision(precision_o)
    system = noise_precision + precision_o
    eta_schur, precision_schur, evidence = _partial_backward(
        eta_o, precision_o, matrix, offset, noise_precision, proper_output,
    )

    covariance_o = gauss._pd_inverse(precision_o)
    mean_o = gauss._pd_solve(precision_o, eta_o)
    covariance_noise = gauss._pd_inverse(noise_precision)
    covariance = covariance_noise + covariance_o
    combined_precision = gauss._pd_inverse(covariance)
    covariance_valid = (
        gauss._pd_ok(covariance_o) & gauss._pd_ok(covariance_noise)
        & gauss._pd_ok(covariance) & gauss._pd_ok(combined_precision)
    )
    normalizable = evidence.rank == matrix.shape[1]
    precision = jnp.where(proper_output, matrix.T @ combined_precision @ matrix, precision_schur)
    eta = jnp.where(
        proper_output, matrix.T @ (combined_precision @ (mean_o - offset)), eta_schur,
    )
    valid = (
        gauss._pd_ok(noise_precision) & gauss._psd_ok(precision_o)
        & gauss._pd_ok(system)
        & jnp.all(jnp.isfinite(matrix)) & jnp.all(jnp.isfinite(offset))
        & jnp.all(jnp.isfinite(eta_o)) & jnp.all(jnp.isfinite(eta))
        & jnp.all(jnp.isfinite(precision)) & evidence.valid
        & (~proper_output | covariance_valid)
        & jnp.where(normalizable, gauss._pd_ok(precision), True)
    )
    return GaussianComponent(eta, precision, normalizable, valid), evidence


def _distinct_diagonal(matrix):
    return jnp.diag(jnp.arange(1, matrix.shape[-1] + 1, dtype=matrix.dtype))


def _schur_projection(matrix, reference, unused):
    # An unselected repeated eigenspace otherwise poisons proper-branch VJPs.
    dummy = _distinct_diagonal(matrix)
    return gauss._project_psd_with_rank(
        jnp.where(unused, dummy, matrix), jnp.where(unused, dummy, reference),
    )
