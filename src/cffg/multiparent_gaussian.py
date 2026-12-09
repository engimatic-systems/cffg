"""Information-form affine messages for separate Gaussian parent edges."""

import jax
import jax.numpy as jnp

from cffg import gauss
from cffg._cavities import sum_other_legs


def _design(params, dims):
    """Maps for y - sum A_j x_j in output coordinates, padded by role."""
    m, do = params["b"].shape
    width = max(dims)
    matrices = [jnp.broadcast_to(jnp.eye(do, dtype=params["A"].dtype), (m, do, do))]
    offset = 0
    for d in dims[1:]:
        matrices.append(-params["A"][:, :, offset : offset + d])
        offset += d
    return jnp.stack(
        [jnp.pad(a, ((0, 0), (0, 0), (0, width - d))) for a, d in zip(matrices, dims, strict=True)],
        axis=1,
    )


def _image(eta, precision, design):
    """Mean, finite covariance and flat directions in the residual space."""
    roots, axes, scale, natural = gauss._likelihood_axes(eta, precision)
    image = (design / scale) @ axes
    cutoff = len(eta) * jnp.finfo(eta.dtype).eps * (roots.max() ** 2)
    active = roots**2 > cutoff
    reciprocal = jnp.where(active, 1 / jnp.where(active, roots, 1), 0)
    finite = image * reciprocal
    flat = jnp.where(active, 0, image)
    # Only the span of each free direction matters. Normalization prevents
    # a large transform column from masking an independent small one.
    norms = abs(flat).max(axis=0)
    flat = flat / jnp.where(norms > 0, norms, 1)
    rhs = jnp.where(active, 0, natural) / jnp.where(norms > 0, norms, 1)
    logdet = 2 * (
        jnp.log(scale).sum()
        + jnp.log(jnp.where(active, roots, 1)).sum()
        + jnp.log(jnp.where((~active) & (norms > 0), norms, 1)).sum()
    )
    return (
        finite @ (reciprocal * natural),
        finite @ finite.T,
        flat @ flat.T,
        flat @ rhs,
        rhs @ rhs,
        (~active).sum(dtype=jnp.int32),
        logdet,
    )


def _residual_information(mean, cov, flat, rhs, norm):
    """Integrate free translations, including any compatible linear tilt."""
    eye = jnp.eye(len(cov), dtype=cov.dtype)
    root = jnp.linalg.cholesky(cov)
    whiten = jax.lax.linalg.triangular_solve(root, eye, left_side=True, lower=True)
    free = whiten @ flat @ whiten.T
    values, axes = jnp.linalg.eigh((free + free.T) / 2)
    cutoff = len(cov) * jnp.finfo(cov.dtype).eps * values[-1]
    active = values > cutoff
    rows = jnp.where(active[:, None], 0, axes.T @ whiten)
    precision = rows.T @ rows
    scores = axes.T @ (whiten @ rhs)
    # Solve D.T @ tilt = incoming null-coordinate natural parameters.
    # free = (whiten @ D) @ (whiten @ D).T.
    coeff = jnp.where(active, scores / jnp.where(active, values, 1), 0)
    tilt = whiten.T @ (axes @ coeff)
    explained = scores @ coeff
    roundoff = 32 * len(cov) * jnp.finfo(cov.dtype).eps * (norm + abs(explained))
    consistent = (norm - explained) <= roundoff
    eta = precision @ (mean + cov @ tilt) - tilt
    logdet = jnp.log(jnp.where(active, values, 1)).sum()
    return jnp.where(consistent, eta, jnp.nan), precision, active.sum(dtype=jnp.int32), logdet


def _proper_image(eta, precision, design):
    solved = gauss._pd_solve(precision, jnp.column_stack((eta, design.T)))
    mean, covariance = design @ solved[:, 0], design @ solved[:, 1:]
    return (
        mean,
        covariance,
        jnp.zeros_like(covariance),
        jnp.zeros_like(mean),
        jnp.zeros((), eta.dtype),
        jnp.zeros((), jnp.int32),
        gauss._pd_logdet(precision),
    )


def _inputs(eta, precision, params, dims, observed_role, observation, mask):
    design = _design(params, dims)
    width = eta.shape[-1]
    # Padded coordinates have zero design columns. Giving them unit precision
    # enables Cholesky without changing the distribution or its determinant.
    padding = jnp.stack([jnp.diag(jnp.arange(width) >= d) for d in dims])
    precision = precision + padding
    if observed_role is not None:
        precision = precision.at[:, 0].set(jnp.eye(width, dtype=eta.dtype))
        eta = eta.at[:, 0].set(0)

    resolved = jax.vmap(jax.vmap(gauss._resolved_precision))(precision)
    means, covs, flats, rhs, norms, counts, logdets = jax.lax.cond(
        resolved.all(),
        jax.vmap(jax.vmap(_proper_image)),
        jax.vmap(jax.vmap(_image)),
        eta,
        precision,
        design,
    )
    if observed_role is not None:
        means = means.at[:, 0].set(jnp.where(mask[:, None], observation, 0))
        covs = covs.at[:, 0].set(0)
        flats = flats.at[:, 0].set(jnp.where(mask[:, None, None], 0, jnp.eye(dims[0], dtype=eta.dtype)))
        counts = counts.at[:, 0].set(jnp.where(mask, 0, dims[0]))
    return (
        design,
        jax.vmap(gauss._pd_inverse)(params["W"]),
        means,
        covs,
        flats,
        rhs,
        norms,
        counts,
        logdets,
    )


def _residuals(means, covs, flats, rhs, norms, counts):
    def proper():
        w = jax.vmap(gauss._pd_inverse)(covs)
        return (w @ means[..., None])[..., 0], w, jnp.zeros_like(counts), jnp.zeros_like(norms)

    return jax.lax.cond(
        (counts == 0).all(),
        proper,
        lambda: jax.vmap(_residual_information)(means, covs, flats, rhs, norms),
    )


def messages(eta, precision, params, dims, observed_role, observation, mask):
    design, noise, means, covs, flats, rhs, norms, counts, _ = _inputs(
        eta, precision, params, dims, observed_role, observation, mask
    )
    differences = params["b"][:, None, :] - sum_other_legs(means)
    covariance = noise[:, None, :, :] + sum_other_legs(covs)
    natural, w, _, _ = jax.vmap(_residuals)(
        differences,
        covariance,
        sum_other_legs(flats),
        sum_other_legs(rhs),
        sum_other_legs(norms),
        sum_other_legs(counts),
    )
    transposed = design.swapaxes(-2, -1)
    e = (transposed @ natural[..., None])[..., 0]
    l = transposed @ w @ design
    if observed_role is not None:
        # Integrating an unobserved normalized child sends a neutral density.
        e = e.at[:, 1:].set(jnp.where(mask[:, None, None], e[:, 1:], 0))
        l = l.at[:, 1:].set(jnp.where(mask[:, None, None, None], l[:, 1:], 0))
    return tuple((e[:, r, :d], l[:, r, :d, :d]) for r, d in enumerate(dims))


def energy(eta, precision, params, dims, observed_role, observation, mask):
    """Gaussian node entropy and expected innovation energy in output space."""
    _, noise, means, covs, flats, rhs, norms, counts, logdets = _inputs(
        eta, precision, params, dims, observed_role, observation, mask
    )
    covariance = noise + covs.sum(axis=1)
    difference = params["b"] - means.sum(axis=1)
    count = counts.sum(axis=1, dtype=jnp.int32)
    natural, w, rank, quotient_logdet = _residuals(
        difference, covariance, flats.sum(axis=1), rhs.sum(axis=1), norms.sum(axis=1), count
    )
    dimension = sum(dims) if observed_role is None else sum(dims) - mask * dims[0]
    quadratic = jnp.einsum("mi,mij,mj->m", natural, noise, natural)
    trace = jnp.einsum("mij,mji->m", noise, w)
    value = 0.5 * (
        (dims[0] - dimension) * (1 + gauss._LOG2PI)
        + logdets.sum(axis=1)
        + jax.vmap(gauss._pd_logdet)(covariance)
        + quotient_logdet
        - trace
        + quadratic
    )
    return jnp.where((rank == count) & jnp.isfinite(value), value, jnp.inf)
