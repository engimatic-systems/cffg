"""Rank and arithmetic certificates for normalized linear-mixture components."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from cffg import gauss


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


def _backward_root(precision, noise_precision, proper, solved):
    """Factor the quadratic at its conditional mode S = inv(W + precision) W.

    For W = L L.T and precision = B.T B, the residuals L.T (I - S)
    and B S give a root of G. This avoids subtracting large nearly equal
    matrices or mixing tight and weak measurements in a channel solve.
    """
    diagonal = jnp.diag(precision)
    units = jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1.))
    correlation = precision / units[:, None] / units[None, :]
    projection = _schur_projection(correlation, correlation, proper)
    channel = jnp.sqrt(projection.eigenvalues)[:, None] * projection.eigenvectors.T * units
    identity = jnp.eye(len(precision), dtype=precision.dtype)
    noise = jnp.linalg.cholesky(noise_precision).T
    # S acts as identity on an empty source column. Restore that exact
    # column so a solve residual cannot supply information on a flat axis.
    solved = jnp.where((precision != 0).any(axis=0), solved, identity)
    root = jnp.vstack((noise @ (identity - solved), channel @ solved))
    return root, projection.valid


def _root_evidence(root, matrix, noise_precision, proper, valid):
    # A proper output preserves the rank of A exactly. For partial outputs,
    # bound projection roundoff using each noise-adjusted row in its own units.
    root = jnp.where(proper, jnp.eye(*root.shape, dtype=root.dtype), root)
    scale = jnp.max(jnp.abs(matrix), axis=0)
    normalized = matrix / jnp.where(scale > 0, scale, 1.)
    column_norm = jnp.linalg.norm(normalized, axis=0) * scale
    tolerance = 16 * len(matrix) * jnp.finfo(root.dtype).eps
    # In the process block, S close to identity cancels almost every digit.
    # Bound that subtraction against the rows before cancellation.
    row_scale = jnp.linalg.norm(root, axis=1)
    noise_scale = jnp.linalg.norm(jnp.linalg.cholesky(noise_precision), axis=0)
    row_scale = row_scale.at[:len(matrix)].max(noise_scale)
    error = tolerance * row_scale[:, None] * column_norm
    evidence = _column_evidence(root, matrix, jnp.where(proper, 0., error))
    return evidence._replace(valid=evidence.valid & (proper | valid))


def backward_evidence(precision, matrix, proper, noise_precision=None):
    """Certify the same likelihood generator used in the backward message."""
    if noise_precision is None:
        noise_precision = jnp.eye(len(precision), dtype=precision.dtype)
    solved = gauss._pd_solve(noise_precision + precision, noise_precision)
    root, valid = _backward_root(precision, noise_precision, proper, solved)
    return _root_evidence(root, matrix, noise_precision, proper, valid)


def forward_component(eta_i, precision_i, matrix, offset, noise_precision):
    """Forward Schur rank remains authoritative after matrix reconstruction."""
    proper_input = gauss._pd_ok(precision_i)
    weighted = noise_precision @ matrix
    system = matrix.T @ weighted + precision_i
    inverse = gauss._psd_pinv(jnp.where(proper_input, _distinct_diagonal(system), system))
    projection = _schur_projection(
        noise_precision - weighted @ inverse @ weighted.T, noise_precision, proper_input,
    )
    eta_schur = projection.matrix @ offset + weighted @ (inverse @ eta_i)

    covariance_i = gauss._pd_inverse(precision_i)
    mean_i = gauss._pd_solve(precision_i, eta_i)
    covariance_noise = gauss._pd_inverse(noise_precision)
    covariance = covariance_noise + matrix @ covariance_i @ matrix.T
    precision = gauss._pd_inverse(covariance)
    eta = precision @ (offset + matrix @ mean_i)
    covariance_valid = (
        gauss._pd_ok(covariance_i) & gauss._pd_ok(covariance_noise)
        & gauss._pd_ok(covariance) & gauss._pd_ok(precision)
    )
    normalizable = proper_input | projection.full_rank
    precision = jnp.where(proper_input, precision, projection.matrix)
    eta = jnp.where(proper_input, eta, eta_schur)
    valid = (
        gauss._pd_ok(noise_precision) & gauss._psd_ok(precision_i)
        & jnp.all(jnp.isfinite(matrix)) & jnp.all(jnp.isfinite(offset))
        & jnp.all(jnp.isfinite(eta_i)) & jnp.all(jnp.isfinite(eta))
        & jnp.all(jnp.isfinite(precision))
        & jnp.where(proper_input, covariance_valid, projection.valid)
        & jnp.where(normalizable, gauss._pd_ok(precision), True)
    )
    return GaussianComponent(eta, precision, normalizable, valid)


def backward_component(eta_o, precision_o, matrix, offset, noise_precision):
    """Check the generating factor's input rank, not its rounded Gram matrix."""
    return backward_with_evidence(eta_o, precision_o, matrix, offset, noise_precision)[0]


def backward_with_evidence(eta_o, precision_o, matrix, offset, noise_precision):
    proper_output = gauss._pd_ok(precision_o)
    system = noise_precision + precision_o
    solved = gauss._pd_solve(system, noise_precision)
    root, root_valid = _backward_root(precision_o, noise_precision, proper_output, solved)
    eta_schur = matrix.T @ (solved.T @ eta_o - root.T @ (root @ offset))

    covariance_o = gauss._pd_inverse(precision_o)
    mean_o = gauss._pd_solve(precision_o, eta_o)
    covariance_noise = gauss._pd_inverse(noise_precision)
    covariance = covariance_noise + covariance_o
    combined_precision = gauss._pd_inverse(covariance)
    covariance_valid = (
        gauss._pd_ok(covariance_o) & gauss._pd_ok(covariance_noise)
        & gauss._pd_ok(covariance) & gauss._pd_ok(combined_precision)
    )
    evidence = _root_evidence(root, matrix, noise_precision, proper_output, root_valid)
    normalizable = evidence.rank == matrix.shape[1]
    rank_valid = evidence.valid
    design = root @ matrix
    precision = jnp.where(proper_output, matrix.T @ combined_precision @ matrix, design.T @ design)
    eta = jnp.where(
        proper_output, matrix.T @ (combined_precision @ (mean_o - offset)), eta_schur,
    )
    valid = (
        gauss._pd_ok(noise_precision) & gauss._psd_ok(precision_o)
        & gauss._pd_ok(system)
        & jnp.all(jnp.isfinite(matrix)) & jnp.all(jnp.isfinite(offset))
        & jnp.all(jnp.isfinite(eta_o)) & jnp.all(jnp.isfinite(eta))
        & jnp.all(jnp.isfinite(precision)) & rank_valid
        & jnp.where(proper_output, covariance_valid, root_valid)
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
