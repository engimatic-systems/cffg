"""Information-form affine messages for separate Gaussian parent edges."""

import jax
import jax.numpy as jnp

from cffg.kernels import gauss
from cffg.kernels.arithmetic import sum_other_legs
from cffg.kernels.gaussian_projection import image_channels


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
    channels = image_channels(eta, precision, design)
    finite, flat, rhs = channels.finite, channels.free, channels.tilt
    design_rows = jnp.column_stack((flat.T, rhs))
    slots = design.shape[0] + 1
    augmented = jnp.pad(design_rows, ((0, max(0, slots - len(rhs))), (0, 0)))
    return (
        jnp.where(gauss._psd_ok(precision), finite @ channels.target, jnp.nan),
        finite @ finite.T,
        jnp.linalg.qr(augmented, mode="r"),
        (~channels.active).sum(dtype=jnp.int32),
        channels.logdet,
    )


def _residual_information(mean, cov, equations):
    """Project using singular values of the whitened design before squaring."""
    eye = jnp.eye(len(cov), dtype=cov.dtype)
    root = jnp.linalg.cholesky(cov)
    whiten = jax.lax.linalg.triangular_solve(root, eye, left_side=True, lower=True)
    design = equations[:, :-1] @ whiten.T
    rhs = equations[:, -1]
    left, singular, right = jnp.linalg.svd(design, full_matrices=False)
    cutoff = max(design.shape) * jnp.finfo(cov.dtype).eps * singular[0]
    active = singular > cutoff
    rows = jnp.where(active[:, None], 0, right @ whiten)
    precision = rows.T @ rows
    coeff = jnp.where(active, (left.T @ rhs) / jnp.where(active, singular, 1), 0)
    solution = right.T @ coeff
    tilt = whiten.T @ solution
    residual = design @ solution - rhs
    error = 32 * max(design.shape) * jnp.finfo(cov.dtype).eps * (abs(design) @ abs(solution) + abs(rhs))
    consistent = jnp.all(abs(residual) <= error)
    eta = precision @ (mean + cov @ tilt) - tilt
    logdet = 2 * jnp.log(jnp.where(active, singular, 1)).sum()
    return (jnp.where(consistent, eta, jnp.nan), precision, active.sum(dtype=jnp.int32),
            logdet, rows, tilt)


def _merge_roots(a, b):
    return jnp.linalg.qr(jnp.concatenate((a, b), axis=-2), mode="r")


def _all_but_each_root(roots):
    """Exclusive QR reductions of augmented nullspace equations, in two passes."""

    def extend(previous, current):
        return _merge_roots(previous, current), previous

    ordered = roots.swapaxes(0, 1)
    empty = jnp.zeros_like(ordered[0])
    _, prefix = jax.lax.scan(extend, empty, ordered)
    _, suffix = jax.lax.scan(extend, empty, ordered, reverse=True)
    return _merge_roots(prefix, suffix).swapaxes(0, 1)


def _all_roots(roots):
    def extend(previous, current):
        return _merge_roots(previous, current), None

    ordered = roots.swapaxes(0, 1)
    return jax.lax.scan(extend, jnp.zeros_like(ordered[0]), ordered)[0]


def _proper_image(eta, precision, design):
    solved = gauss._pd_solve(precision, jnp.column_stack((eta, design.T)))
    mean, covariance = design @ solved[:, 0], design @ solved[:, 1:]
    return (
        mean,
        covariance,
        jnp.zeros((len(mean) + 1, len(mean) + 1), eta.dtype),
        jnp.zeros((), jnp.int32),
        gauss._pd_logdet(precision),
    )


def observations(dims, role, observation, mask):
    """Return active (point, present) by role, discarding padded lanes."""
    if role is None:
        return {}
    if isinstance(role, tuple):
        return {r: (observation[:, i, :dims[r]], mask[:, i] != 0) for i, r in enumerate(role)}
    return {role: (observation, mask != 0)}


def _inputs(eta, precision, params, dims, observed_role, observation, mask):
    design = _design(params, dims)
    width = eta.shape[-1]
    # Padded coordinates have zero design columns. Giving them unit precision
    # enables Cholesky without changing the distribution or its determinant.
    padding = jnp.stack([jnp.diag(jnp.arange(width) >= d) for d in dims])
    precision = precision + padding
    data = observations(dims, observed_role, observation, mask)
    for r, (_, active) in data.items():
        fixed = jnp.eye(width, dtype=eta.dtype)
        # A missing parent is a free variable, never an implicit zero command.
        if r:
            fixed = jnp.where(active[:, None, None], fixed, padding[r])
        precision = precision.at[:, r].set(fixed)
        eta = eta.at[:, r].set(0)

    resolved = jax.vmap(jax.vmap(gauss._resolved_precision))(precision) & gauss._symmetry_ok(precision)
    means, covs, roots, counts, logdets = jax.lax.cond(
        resolved.all(),
        jax.vmap(jax.vmap(_proper_image)),
        jax.vmap(jax.vmap(_image)),
        eta,
        precision,
        design,
    )
    for r, (value, active) in data.items():
        if r == 0:
            means = means.at[:, 0].set(jnp.where(active[:, None], value, 0))
            covs = covs.at[:, 0].set(0)
            free = jnp.pad(jnp.eye(dims[0], dtype=eta.dtype), ((0, 1), (0, 1)))
            roots = roots.at[:, 0].set(jnp.where(active[:, None, None], 0, free))
            counts = counts.at[:, 0].set(jnp.where(active, 0, dims[0]))
        else:
            # A deterministic input contributes -B u and no covariance or entropy.
            image = jnp.einsum("mij,mj->mi", design[:, r, :, :dims[r]], value)
            means = means.at[:, r].set(jnp.where(active[:, None], image, means[:, r]))
            covs = covs.at[:, r].set(jnp.where(active[:, None, None], 0., covs[:, r]))
    return (
        design,
        jnp.where(
            gauss._pd_ok(params["W"])[:, None, None], jax.vmap(gauss._pd_inverse)(params["W"]), jnp.nan
        ),
        means,
        covs,
        roots,
        counts,
        logdets,
    )


def _residuals(means, covs, roots, counts):
    def proper():
        w = jax.vmap(gauss._pd_inverse)(covs)
        return (
            (w @ means[..., None])[..., 0],
            w,
            jnp.zeros_like(counts),
            jnp.zeros(counts.shape, means.dtype),
            jnp.linalg.cholesky(w).swapaxes(-2, -1),
            jnp.zeros_like(means),
        )

    return jax.lax.cond(
        (counts == 0).all(),
        proper,
        lambda: jax.vmap(_residual_information)(means, covs, roots),
    )


def _predictive_inputs(eta, precision, params, dims):
    """Independent proper parents give a Gaussian predictive in output space."""
    design = -_design(params, dims)[:, 1:]
    width = eta.shape[-1]
    padding = jnp.stack([jnp.diag(jnp.arange(width) >= d) for d in dims[1:]])
    means, covs, _, _, logdets = jax.vmap(jax.vmap(_proper_image))(
        eta[:, 1:], precision[:, 1:] + padding, design
    )
    return design, means, covs, logdets, jax.vmap(gauss._pd_inverse)(params["W"])


def _proper_parents(precision, params, dims):
    valid = gauss._pd_ok(params["W"]) & gauss._psd_ok(precision[:, 0, :dims[0], :dims[0]])
    for i, d in enumerate(dims[1:], 1):
        p = precision[:, i, :d, :d]
        valid &= gauss._symmetry_ok(p) & jax.vmap(gauss._resolved_precision)(p)
    return valid.all()


def _innovation(h, p, mean, cov):
    """Integrate exp(h'y - y'Py/2) against N(y; mean, cov).

    I + P cov stays nonsingular on a flat likelihood. No basis selection,
    rank derivative or inverse of P enters the messages or their tangents.
    """
    p = (p + p.swapaxes(-1, -2)) * .5
    system = jnp.eye(p.shape[-1], dtype=p.dtype) + p @ cov
    residual = h[..., None] - p @ mean[..., None]
    solved = jnp.linalg.solve(system, jnp.concatenate((residual, jnp.broadcast_to(p, system.shape)), -1))
    w = solved[..., 1:]
    return solved[..., 0], .5 * (w + w.swapaxes(-1, -2)), system


def _predictive_messages(eta, precision, params, dims):
    design, means, covs, _, noise = _predictive_inputs(eta, precision, params, dims)
    d = dims[0]
    forward = jax.vmap(gauss._pd_inverse)(noise + covs.sum(axis=1))
    mean = params["b"] + means.sum(axis=1)
    score, w, _ = _innovation(
        eta[:, :1, :d], precision[:, :1, :d, :d],
        params["b"][:, None] + sum_other_legs(means), noise[:, None] + sum_other_legs(covs),
    )
    a = design.swapaxes(-1, -2)
    h = (a @ score[..., None])[..., 0]
    j = a @ w @ design
    return (((forward @ mean[..., None])[..., 0], forward),
            *((h[:, i, :di], j[:, i, :di, :di]) for i, di in enumerate(dims[1:])))


def messages(eta, precision, params, dims, observed_role, observation, mask):
    if observed_role is None:
        return jax.lax.cond(_proper_parents(precision, params, dims),
                            lambda: _predictive_messages(eta, precision, params, dims),
                            lambda: _general_messages(eta, precision, params, dims, None, None, None))
    return _general_messages(eta, precision, params, dims, observed_role, observation, mask)


def exclusive(eta, precision, params, dims, observed_role, observation, mask):
    """Eliminate all but each recipient. Keep the unsquared image and its log volume."""
    design, noise, means, covs, roots, counts, logdets = _inputs(
        eta, precision, params, dims, observed_role, observation, mask
    )
    differences = params["b"][:, None, :] - sum_other_legs(means)
    covariance = noise[:, None, :, :] + sum_other_legs(covs)
    natural, w, rank, logdet, rows, tilt = jax.vmap(_residuals)(
        differences,
        covariance,
        jax.lax.cond((counts != 0).any(), _all_but_each_root, jnp.zeros_like, roots),
        sum_other_legs(counts),
    )
    transposed = design.swapaxes(-2, -1)
    e = (transposed @ natural[..., None])[..., 0]
    l = transposed @ w @ design
    # Constants independent of the affine parameters cancel between modes.
    # Image column norms in logdets are essential even for a flat nuisance.
    volume = sum_other_legs(logdets) + gauss._pd_logdet(covariance) + logdet
    shifted = differences + (covariance @ tilt[..., None])[..., 0]
    # Keep a square-root residual until the switching rule has a component
    # center. Subtracting two canonical log masses loses translated tails.
    residual = (rows @ shifted[..., None])[..., 0]
    volume -= ((shifted + differences) * tilt).sum(-1)
    linear = (transposed @ tilt[..., None])[..., 0]
    return e, l, rows @ design, residual, linear, volume, rank == sum_other_legs(counts)


def _general_messages(eta, precision, params, dims, observed_role, observation, mask):
    e, l, *_ = exclusive(eta, precision, params, dims, observed_role, observation, mask)
    data = observations(dims, observed_role, observation, mask)
    if 0 in data:
        mask = data[0][1]
        # Integrating an unobserved normalized child sends a neutral density.
        e = e.at[:, 1:].set(jnp.where(mask[:, None, None], e[:, 1:], 0))
        l = l.at[:, 1:].set(jnp.where(mask[:, None, None, None], l[:, 1:], 0))
    return tuple((e[:, r, :d], l[:, r, :d, :d]) for r, d in enumerate(dims))


def energy(eta, precision, params, dims, observed_role, observation, mask):
    """Gaussian node entropy and expected innovation energy in output space."""
    if observed_role is None:
        return jax.lax.cond(_proper_parents(precision, params, dims),
                            lambda: _predictive_energy(eta, precision, params, dims),
                            lambda: _general_energy(eta, precision, params, dims, None, None, None))
    return _general_energy(eta, precision, params, dims, observed_role, observation, mask)


def _predictive_energy(eta, precision, params, dims):
    _, means, covs, logdets, noise = _predictive_inputs(eta, precision, params, dims)
    d = dims[0]
    score, w, system = _innovation(
        eta[:, 0, :d], precision[:, 0, :d, :d],
        params["b"] + means.sum(axis=1), noise + covs.sum(axis=1),
    )
    # Joint precision determinant by the determinant lemma. The process
    # precision cancels against the conditional Gaussian normalizer.
    sign, logdet = jnp.linalg.slogdet(system)
    quadratic = jnp.einsum("mi,mij,mj->m", score, noise, score)
    trace = jnp.einsum("mij,mji->m", noise, w)
    value = .5 * (logdets.sum(axis=1) + logdet + quadratic - trace
                  - sum(dims[1:]) * (1 + gauss._LOG2PI))
    return jnp.where((sign > 0) & jnp.isfinite(value), value, jnp.inf)


def _general_energy(eta, precision, params, dims, observed_role, observation, mask):
    _, noise, means, covs, roots, counts, logdets = _inputs(
        eta, precision, params, dims, observed_role, observation, mask
    )
    covariance = noise + covs.sum(axis=1)
    difference = params["b"] - means.sum(axis=1)
    count = counts.sum(axis=1, dtype=jnp.int32)
    natural, w, rank, quotient_logdet, *_ = _residuals(
        difference,
        covariance,
        jax.lax.cond((count != 0).any(), _all_roots, lambda x: x[:, 0], roots),
        count,
    )
    data = observations(dims, observed_role, observation, mask)
    dimension = sum(dims) - sum(present * dims[r] for r, (_, present) in data.items())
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


def centered_affine_statistics(eta, precision, params, dims, observed_role, observation, mask):
    """Joint moments of (output, ordered parents) including lag cross-covariances.

    Substitute a fixed coordinate in the natural vector before solving. The
    identity block for its unused solve slots is removed from both moments.
    """
    dy, n = dims[0], sum(dims)
    w = params["W"]
    eye = jnp.broadcast_to(jnp.eye(dy, dtype=eta.dtype), w.shape)
    design = jnp.concatenate((eye, -params["A"]), axis=-1)
    cross = design.swapaxes(-1, -2) @ w
    j = cross @ design
    h = (cross @ params["b"][..., None])[..., 0]
    fixed = jnp.zeros_like(h)
    known = jnp.zeros_like(h, dtype=bool)
    data = observations(dims, observed_role, observation, mask)
    start = 0
    for r, d in enumerate(dims):
        index = slice(start, start + d)
        if r in data:
            value, present = data[r]
            known = known.at[:, index].set(present[:, None])
            fixed = fixed.at[:, index].set(jnp.where(present[:, None], value, 0.))
        else:
            j = j.at[:, index, index].add(precision[:, r, :d, :d])
            h = h.at[:, index].add(eta[:, r, :d])
        start += d
    free = ~(known[:, :, None] | known[:, None, :])
    h = jnp.where(known, 0., h - (j @ fixed[..., None])[..., 0])
    j = jnp.where(free, j, jnp.eye(n, dtype=eta.dtype))
    mean, cov = gauss.moments(h, j)
    proper = gauss.is_proper_precision(w) & jnp.isfinite(mean).all(-1) & jnp.isfinite(cov).all((-1, -2))
    mean = jnp.where(proper[:, None], mean + fixed, jnp.nan)
    cov = jnp.where(proper[:, None, None], jnp.where(free, cov, 0.), jnp.nan)
    result = dict(mean=mean, cov_yy=cov[:, :dy, :dy], cov_yx=cov[:, :dy, dy:],
                  cov_xx=cov[:, dy:, dy:], proper=proper)
    if observed_role is not None:
        result["mask"] = mask if mask.ndim == 1 else mask.all(-1)
    return result


def statistics(eta, precision, params, dims, observed_role, observation, mask):
    """Raw regression moments with the intercept appended after all parents."""
    stats = centered_affine_statistics(eta, precision, params, dims, observed_role, observation, mask)
    y, x = jnp.split(stats["mean"], [dims[0]], axis=-1)
    x = jnp.concatenate((x, jnp.ones_like(y[:, :1])), axis=-1)
    result = dict(Syy=stats["cov_yy"] + y[:, :, None] * y[:, None, :],
                  Syx=jnp.pad(stats["cov_yx"], ((0, 0), (0, 0), (0, 1))) + y[:, :, None] * x[:, None, :],
                  Sxx=jnp.pad(stats["cov_xx"], ((0, 0), (0, 1), (0, 1))) + x[:, :, None] * x[:, None, :],
                  proper=stats["proper"])
    if observed_role is not None:
        result["mask"] = stats["mask"]
    return result
