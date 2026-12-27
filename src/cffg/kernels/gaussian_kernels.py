"""Registered adapters for Gaussian priors and linear conditionals.

The message and energy formulas stay in gauss.py. Host sufficient-statistic
operations preserve the original per-member NumPy/JAX evaluation order.
"""

from __future__ import annotations

from functools import cache, wraps

import numpy as np

from cffg.core.ir import FACTOR_TYPES
from cffg.core.metadata import BUILTIN_KERNELS
from cffg.kernels.bindings import GaussianBinding, GaussianConditioning, ParameterSpec


def _pack(parameters):
    def pack(template, members, resolved):
        out = {spec.key: [] for spec in parameters.values()}
        for name in members:
            factor = template.factors[name]
            for role, spec in parameters.items():
                value = resolved[factor.param_blobs[role]]
                if spec.transform == "covariance_to_precision":
                    value = np.linalg.inv(value)
                out[spec.key].append(value)
        return {key: np.stack(rows) for key, rows in out.items()}

    return pack


def prior_message(eta, precision, params, dims, observed_role, observation, mask):
    import jax.numpy as jnp

    from cffg.kernels import gauss

    w, m = params["W"], params["m"]
    return (gauss.prior_message(jnp.einsum("mij,mj->mi", w, m), w),)


def prior_energy(eta, precision, params, dims, observed_role, observation, mask):
    from cffg.kernels import gauss

    (d,) = dims
    return gauss.prior_energy(
        eta[:, 0, :d], precision[:, 0, :d, :d], params["m"], params["W"]
    )


def linear_message(eta, precision, params, dims, observed_role, observation, mask):
    from cffg.kernels import gauss

    do, di = dims
    a, b, w = params["A"], params["b"], params["W"]
    forward = gauss.linear_forward(eta[:, 1, :di], precision[:, 1, :di, :di], a, b, w)
    if observed_role is not None:
        backward = gauss.linear_observed_backward(observation, mask, a, b, w)
    else:
        backward = gauss.linear_backward(
            eta[:, 0, :do], precision[:, 0, :do, :do], a, b, w
        )
    return forward, backward


def linear_energy(eta, precision, params, dims, observed_role, observation, mask):
    from cffg.kernels import gauss

    do, di = dims
    a, b, w = params["A"], params["b"], params["W"]
    ei, li = eta[:, 1, :di], precision[:, 1, :di, :di]
    if observed_role is not None:
        return gauss.linear_observed_energy(ei, li, observation, mask, a, b, w)
    return gauss.linear_energy(
        eta[:, 0, :do], precision[:, 0, :do, :do], ei, li, a, b, w
    )


def validate_observation(value, dimension):
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape[0] != dimension:
        raise ValueError(f"observation has dim {arr.shape[0]}, edge has {dimension}")
    return arr


def _stack_stats(rows):
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def prior_statistics(eta, precision, params, dims, observed_role, observation, mask):
    from cffg.kernels import gauss

    eta, precision = np.asarray(eta), np.asarray(precision)
    (d,) = dims
    rows = []
    for i in range(eta.shape[0]):
        w, m_blob = np.asarray(params["W"][i]), np.asarray(params["m"][i])
        lam_q = w + precision[i, 0, :d, :d]
        proper = bool(gauss.is_proper_precision(w)) and bool(
            gauss.is_proper_precision(lam_q)
        )
        m_q, sig_q = gauss.moments(w @ m_blob + eta[i, 0, :d], lam_q)
        m_q, sig_q = np.asarray(m_q), np.asarray(sig_q)
        if not proper:
            m_q, sig_q = np.full_like(m_q, np.nan), np.full_like(sig_q, np.nan)
        rows.append(
            {
                "mean": m_q,
                "second": sig_q + np.outer(m_q, m_q),
                "proper": np.asarray(proper),
            }
        )
    return _stack_stats(rows)


def centered_prior_statistics(eta, precision, params, dims, observed_role, observation, mask):
    import jax.numpy as jnp
    from cffg.kernels import gauss

    (d,) = dims
    w = params["W"]
    total = w + precision[:, 0, :d, :d]
    h = jnp.einsum("mij,mj->mi", w, params["m"]) + eta[:, 0, :d]
    mean, cov = gauss.moments(h, total)
    proper = gauss.is_proper_precision(w) & jnp.all(jnp.isfinite(mean), axis=-1)
    return {"mean": jnp.where(proper[:, None], mean, jnp.nan),
            "covariance": jnp.where(proper[:, None, None], cov, jnp.nan), "proper": proper}


def linear_statistics(eta, precision, params, dims, observed_role, observation, mask):
    from cffg.kernels import gauss

    eta, precision = np.asarray(eta), np.asarray(precision)
    do, di = dims
    rows = []
    for i in range(eta.shape[0]):
        w, a, b = (np.asarray(params[key][i]) for key in ("W", "A", "b"))
        ei, li = eta[i, 1, :di], precision[i, 1, :di, :di]
        if observed_role is None:
            eo, lo = eta[i, 0, :do], precision[i, 0, :do, :do]
            lam_j = np.block([[w + lo, -w @ a], [-a.T @ w, a.T @ w @ a + li]])
            eta_j = np.concatenate([w @ b + eo, -a.T @ w @ b + ei])
            proper = bool(gauss.is_proper_precision(w)) and bool(
                gauss.is_proper_precision(lam_j)
            )
            m_j, sig_j = gauss.moments(eta_j, lam_j)
            m_j, sig_j = np.asarray(m_j), np.asarray(sig_j)
            if not proper:
                m_j, sig_j = np.full_like(m_j, np.nan), np.full_like(sig_j, np.nan)
            my, mx = m_j[:do], m_j[do:]
            syy = sig_j[:do, :do] + np.outer(my, my)
            syx = sig_j[:do, do:] + np.outer(my, mx)
            sxx = sig_j[do:, do:] + np.outer(mx, mx)
            syx_aug = np.concatenate([syx, my[:, None]], axis=1)
            sxx_aug = np.block([[sxx, mx[:, None]], [mx[None, :], np.ones((1, 1))]])
            if not proper:
                syy, syx_aug, sxx_aug = (
                    np.full_like(x, np.nan) for x in (syy, syx_aug, sxx_aug)
                )
            rows.append(
                {
                    "Syy": syy,
                    "Syx": syx_aug,
                    "Sxx": sxx_aug,
                    "proper": np.asarray(proper),
                }
            )
        else:
            y, mk = np.asarray(observation[i]), np.asarray(mask[i])
            lam_q = mk * (a.T @ w @ a) + li
            proper = bool(gauss.is_proper_precision(w)) and bool(
                gauss.is_proper_precision(lam_q)
            )
            mx, sig_q = gauss.moments(mk * (a.T @ (w @ (y - b))) + ei, lam_q)
            mx, sig_q = np.asarray(mx), np.asarray(sig_q)
            if not proper:
                mx, sig_q = np.full_like(mx, np.nan), np.full_like(sig_q, np.nan)
            sxx = sig_q + np.outer(mx, mx)
            syx_aug = np.concatenate([np.outer(y, mx), y[:, None]], axis=1)
            sxx_aug = np.block([[sxx, mx[:, None]], [mx[None, :], np.ones((1, 1))]])
            if not proper:
                syx_aug, sxx_aug = (
                    np.full_like(syx_aug, np.nan),
                    np.full_like(sxx_aug, np.nan),
                )
            rows.append(
                {
                    "Syy": np.outer(y, y) if proper else np.full((do, do), np.nan),
                    "Syx": syx_aug,
                    "Sxx": sxx_aug,
                    "mask": np.asarray(mk),
                    "proper": np.asarray(proper),
                }
            )
    return _stack_stats(rows)


def centered_linear_statistics(eta, precision, params, dims, observed_role, observation, mask):
    import jax.numpy as jnp
    from cffg.kernels import gauss

    dy, dx = dims
    a, b, w = params["A"], params["b"], params["W"]
    ei, li = eta[:, 1, :dx], precision[:, 1, :dx, :dx]
    atw = a.swapaxes(-1, -2) @ w
    proper = gauss.is_proper_precision(w)
    if observed_role is None:
        eo, lo = eta[:, 0, :dy], precision[:, 0, :dy, :dy]
        top = jnp.concatenate((w + lo, -w @ a), axis=-1)
        bottom = jnp.concatenate((-atw, atw @ a + li), axis=-1)
        block_precision = jnp.concatenate((top, bottom), axis=-2)
        wb = jnp.einsum("mij,mj->mi", w, b)
        joint_eta = jnp.concatenate((wb + eo, ei - jnp.einsum("mji,mj->mi", a, wb)), axis=-1)
        mean, covariance = gauss.moments(joint_eta, block_precision)
        blocks = {"cov_yy": covariance[:, :dy, :dy], "cov_yx": covariance[:, :dy, dy:],
                  "cov_xx": covariance[:, dy:, dy:]}
    else:
        total = li + mask[:, None, None] * (atw @ a)
        h = ei + mask[:, None] * jnp.einsum("mij,mj->mi", atw, observation - b)
        mx, cov = gauss.moments(h, total)
        mean = jnp.concatenate((observation, mx), axis=-1)
        blocks = {"cov_xx": cov}
    proper &= jnp.all(jnp.isfinite(mean), axis=-1)
    rows = {key: jnp.where(proper[:, None, None], value, jnp.nan) for key, value in blocks.items()}
    rows.update(mean=jnp.where(proper[:, None], mean, jnp.nan), proper=proper)
    if observed_role is not None:
        rows["mask"] = mask
    return rows


def _compiled_statistics(statistics):
    """Keep registration runtime-free and reuse the JIT callback across reads."""
    @cache
    def compiled():
        from jax import jit

        return jit(statistics, static_argnums=(3, 4))

    @wraps(statistics)
    def read(*args, **kwargs):
        return compiled()(*args, **kwargs)

    return read


def install(register, kernel, hostile):
    prior = {
        "mean": ParameterSpec(lambda s: (s["out"],), "m"),
        "cov": ParameterSpec(
            lambda s: (s["out"], s["out"]), "W", "covariance_to_precision"
        ),
    }
    linear = {
        "matrix": ParameterSpec(lambda s: (s["out"], s["in"]), "A"),
        "offset": ParameterSpec(lambda s: (s["out"],), "b"),
        "cov": ParameterSpec(
            lambda s: (s["out"], s["out"]), "W", "covariance_to_precision"
        ),
    }
    for name, specs, message, energy, stats, conditioning in (
        ("gaussian", prior, prior_message, prior_energy, prior_statistics, None),
        (
            "gaussian_linear",
            linear,
            linear_message,
            linear_energy,
            linear_statistics,
            GaussianConditioning("out", validate_observation, "gaussian_linear_obs"),
        ),
    ):
        register(
            kernel(
                FACTOR_TYPES[name],
                *BUILTIN_KERNELS[name],
                hostile=hostile,
                binding=GaussianBinding(
                    FACTOR_TYPES[name].edge_roles,
                    specs,
                    tuple(spec.key for spec in specs.values()),
                    _pack(specs),
                    message,
                    energy,
                    conditioning,
                    stats,
                    centered_statistics=_compiled_statistics(
                        centered_prior_statistics if name == "gaussian" else centered_linear_statistics
                    ),
                    exact_elimination_message=message,
                    moment_projections=frozenset({"gaussian_first_second"}),
                ),
            )
        )

    affine = dict(linear, matrix=ParameterSpec(
        lambda sizes: (sizes["out"], sum(d for r, d in sizes.items() if r != "out")), "A"))

    def affine_messages(*args):
        from cffg.kernels.multiparent_gaussian import messages
        return messages(*args)

    def affine_energy(*args):
        from cffg.kernels.multiparent_gaussian import energy
        return energy(*args)

    def affine_statistics(*args):
        from cffg.kernels.multiparent_gaussian import statistics
        return statistics(*args)

    def centered_affine_statistics(*args):
        from cffg.kernels.multiparent_gaussian import centered_affine_statistics
        return centered_affine_statistics(*args)

    register(kernel(FACTOR_TYPES["gaussian_affine"], *BUILTIN_KERNELS["gaussian_affine"],
                    hostile=hostile, binding=GaussianBinding(
                        ("out",), affine, tuple(spec.key for spec in affine.values()), _pack(affine),
                        affine_messages, affine_energy,
                        GaussianConditioning("out", validate_observation, variadic_inputs=True),
                        statistics=_compiled_statistics(affine_statistics),
                        centered_statistics=_compiled_statistics(centered_affine_statistics),
                        exact_elimination_message=affine_messages)))
