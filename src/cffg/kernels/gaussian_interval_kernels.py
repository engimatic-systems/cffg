"""Registered rank-one EP sites for hard bounds, preferences and range evidence."""

import numpy as np

from cffg.core.ir import FACTOR_TYPES
from cffg.core.metadata import BUILTIN_KERNELS
from cffg.kernels.bindings import GaussianBinding, GaussianConditioning, ParameterSpec
from cffg.kernels.gaussian_kernels import _compiled_statistics


def _bounds(value, dtype, *, preference=False):
    if np.iscomplexobj(value):
        raise ValueError("interval endpoints must be real")
    raw = np.asarray(value, dtype=np.float64)
    if raw.shape != (2,) or np.isnan(raw).any() or raw[0] > raw[1]:
        raise ValueError("expected ordered interval endpoints [lower, upper]")
    if np.isposinf(raw[0]) or np.isneginf(raw[1]):
        raise ValueError("an interval must include finite coordinates")
    if preference and (raw[0] == raw[1] or not np.isfinite(raw).all()):
        raise ValueError("box preference requires finite positive width")
    # State leaves must remain finite. The two signed extreme values encode
    # open tails exclusively. Do not silently turn a finite limit into a tail.
    limit = np.finfo(dtype).max
    encoded = np.where(np.isfinite(raw), raw, np.sign(raw) * limit).astype(dtype)
    if np.any(np.isfinite(raw) & (np.abs(encoded) >= limit)):
        raise ValueError("finite endpoints exceed the interval encoding range")
    if raw[0] < raw[1] and encoded[0] == encoded[1]:
        raise ValueError("interval endpoints collapse at the working precision")
    return encoded


def validate_range(value, dimension, *, dtype=None):
    if dimension != 2:
        raise ValueError("range readings require two endpoints")
    if dtype is None:
        import jax.numpy as jnp

        dtype = jnp.asarray(0.).dtype
    return _bounds(value, dtype)


def _pack(template, members, resolved):
    import jax.numpy as jnp

    bounds, axes, constants = [], [], []
    dtype = jnp.asarray(0.).dtype
    for name in members:
        f = template.factors[name]
        preference = f.type == "gaussian_box"
        pair = resolved[f.param_blobs["bounds"]] if f.type != "gaussian_range" else [-np.inf, np.inf]
        raw = _bounds(pair, dtype, preference=preference)
        bounds.append(raw)
        constants.append(-np.log(float(raw[1]) - float(raw[0])) if preference else 0.)
        axis = np.zeros(template.variables[f.edges["in"]].dim, dtype=dtype)
        axis[f.interval_coordinate] = 1.
        axes.append(axis)
    return dict(axis=np.stack(axes), bounds=np.stack(bounds), log_height=np.asarray(constants, dtype=dtype),
                intersection=np.stack(bounds), combined=np.zeros(len(bounds), dtype=dtype))


def _cavity(eta, precision, dims):
    d = dims[-1]
    return eta[:, -1, :d], precision[:, -1, :d, :d]


def admission(eta, precision, params, dims, observed_role, observation, mask):
    import jax
    import jax.numpy as jnp

    from cffg.kernels.failure_facts import FailureReason
    from cffg.kernels.gaussian_readiness import InputReadiness, input_readiness

    ready = jax.vmap(input_readiness)(*_cavity(eta, precision, dims))
    return ready, jnp.where(ready == InputReadiness.INVALID,
                            FailureReason.IMPROPER_CAVITY, FailureReason.NONE).astype(jnp.int32)


def _outer(x, y):
    return x[..., :, None] * y[..., None, :]


def _apply(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


@_compiled_statistics
def results(eta, precision, params, dims, observed_role, observation, mask):
    """Use the opposite-slot cavity, so a previous site never enters its own tilt.

    The vector conditional given the bounded scalar is unchanged. Its entropy is
    H(cavity) - H(scalar cavity). Add it to the tilted scalar entropy for the
    local D15a contribution. The ordinary vector edge supplies the correction.
    """
    import jax.numpy as jnp

    from cffg.kernels import gauss
    from cffg.kernels.gaussian_interval import IntervalStatus, interval_moments

    h, j = _cavity(eta, precision, dims)
    axis = params["axis"]
    limit = jnp.finfo(h.dtype).max
    pair = params["bounds"]
    if observation is not None:
        pair = jnp.where(mask[:, None] != 0, observation, pair)
    pair = jnp.where(params["combined"][:, None] != 0, params["intersection"], pair)
    lo = jnp.where(pair[:, 0] == -limit, -jnp.inf, pair[:, 0])
    hi = jnp.where(pair[:, 1] == limit, jnp.inf, pair[:, 1])
    proper = gauss._pd_ok(j) & jnp.all(jnp.isfinite(h), axis=-1)
    safe = jnp.where(proper[:, None, None], j, jnp.eye(j.shape[-1], dtype=j.dtype))
    covariance = gauss._pd_inverse(safe)
    mean = _apply(covariance, h)
    column = _apply(covariance, axis)
    variance = (axis * column).sum(-1)
    location = (axis * mean).sum(-1)
    tilt = interval_moments(location, variance, lo, hi)
    gain = column / variance[:, None]
    mean_shift = tilt.mean - location
    tilted_mean = mean + gain * mean_shift[:, None]
    # Form the conditional and restored marginal separately to retain tiny
    # positive tilt variances on the selected coordinate.
    conditional = covariance - _outer(column, gain)
    conditional *= _outer(1. - axis, 1. - axis)
    tilted_cov = conditional + _outer(gain, gain) * tilt.variance[:, None, None]
    projected = 1. / tilt.variance - 1. / variance
    linear = mean_shift / tilt.variance + projected * location
    site_eta = axis * linear[:, None]
    site_precision = _outer(axis, axis) * projected[:, None, None]
    conditional_entropy = -gauss._neg_entropy(safe) - .5 * (1 + np.log(2*np.pi) + jnp.log(variance))
    energy = -conditional_entropy - tilt.entropy - params["log_height"]
    numerical = (~gauss._pd_ok(safe + site_precision) | ~gauss._pd_ok(tilted_cov)
                 | ~jnp.isfinite(energy) | ~jnp.isfinite(linear)
                 | ~jnp.isfinite(tilted_mean).all(-1))
    status = jnp.where(proper, tilt.status, IntervalStatus.IMPROPER)
    status = jnp.where((status == IntervalStatus.OK) & numerical, IntervalStatus.NUMERICAL, status)
    ok = status == IntervalStatus.OK
    return dict(tilted_mean=jnp.where(ok[:, None], tilted_mean, jnp.nan),
                tilted_covariance=jnp.where(ok[:, None, None], tilted_cov, jnp.nan),
                cavity_mean=jnp.where(proper, location, jnp.nan),
                cavity_variance=jnp.where(proper, variance, jnp.nan),
                tilted_entropy=jnp.where(ok, tilt.entropy, jnp.nan),
                log_mass=jnp.where(proper, tilt.log_mass + params["log_height"], jnp.nan),
                status=status, proper=ok,
                site_eta=jnp.where(ok[:, None], site_eta, 0.),
                site_precision=jnp.where(ok[:, None, None], site_precision, 0.),
                energy=jnp.where(ok, energy, jnp.inf))


def message(*args):
    import jax.numpy as jnp
    from cffg.kernels.gaussian_interval import IntervalStatus

    from cffg.kernels.contracts import ExecutionDelta
    from cffg.kernels.failure_facts import FailureReason

    result = results(*args)
    pair = result["site_eta"], result["site_precision"]
    outgoing = (pair,)
    if args[4] is not None:
        # A range port carries a pair of endpoints, with no Gaussian predictive.
        n = len(pair[0])
        outgoing = ((jnp.zeros((n, 2), pair[0].dtype), jnp.zeros((n, 2, 2), pair[0].dtype)), pair)
    ok = result["proper"]
    reason = jnp.where(result["status"] == IntervalStatus.IMPROPER,
                       FailureReason.IMPROPER_CAVITY, FailureReason.IMPROPER_TILT)
    return ExecutionDelta(outgoing, jnp.where(ok, 0., jnp.inf).astype(pair[0].dtype),
                          jnp.where(ok, 0, 2).astype(jnp.int32), jnp.where(ok, 0, reason).astype(jnp.int32))


def energy(*args):
    return results(*args)["energy"]


def selector_support(params, xp):
    """Structural support on the outside and inside, before reading the selector."""
    bounds = params["bounds"]
    limit = xp.finfo(bounds.dtype).max
    lo, hi = bounds[..., 0], bounds[..., 1]
    outside = ((lo != -limit) | (hi != limit)).any(axis=-1)
    return xp.stack((outside, (lo < hi).all(axis=-1)), axis=-1)


def _pack_boxes(template, members, resolved):
    import jax.numpy as jnp

    dtype = jnp.asarray(0.).dtype
    boxes = (resolved[template.factors[name].param_blobs["bounds"]] for name in members)
    return dict(bounds=np.stack([np.stack([_bounds(pair, dtype) for pair in box]) for box in boxes]))


@_compiled_statistics
def event_results(eta, precision, params, dims, observed_role, observation, mask):
    import jax
    from cffg.kernels.box_event import statistics

    return jax.vmap(statistics)(*_cavity(eta, precision, dims), params["bounds"], params["selector"])


def event_message(*args):
    import jax.numpy as jnp
    from cffg.kernels.contracts import ExecutionDelta, GaussianMessage, HybridMessages
    from cffg.kernels.failure_facts import FailureReason

    result = event_results(*args)
    # A disjoint label is an exact support failure. The outgoing event
    # masses still carry its structural zero to the categorical neighbour.
    ok = result["proper"] | ~result["feasible"]
    site = GaussianMessage(result["site_eta"], result["site_precision"])
    outgoing = HybridMessages(jnp.where(ok[:, None], result["log_mass"], 0.), (site,))
    reason = jnp.where(result["cavity_proper"], FailureReason.IMPROPER_TILT, FailureReason.IMPROPER_CAVITY)
    return ExecutionDelta(outgoing, jnp.where(ok, 0., jnp.inf).astype(site.eta.dtype),
                          jnp.where(ok, 0, 2).astype(jnp.int32), jnp.where(ok, 0, reason).astype(jnp.int32))


def event_energy(*args):
    return event_results(*args)["energy"]


def install(register, kernel, hostile):
    kind = "gaussian_box_event"
    register(kernel(FACTOR_TYPES[kind], *BUILTIN_KERNELS[kind], hostile=hostile,
                    binding=GaussianBinding(
                        ("in",), {"bounds": ParameterSpec(lambda sizes: (sizes["in"], 2))},
                        ("bounds",), _pack_boxes, event_message, event_energy,
                        statistics=event_results, readout=event_results, selector_support=selector_support,
                        moment_projections=frozenset({"gaussian_first_second"}),
                        iterative=True, objective="box event EP", admission=admission,
                        work={"box_event_tilts": 1})))
    for kind in ("gaussian_interval", "gaussian_box", "gaussian_range"):
        observed = kind == "gaussian_range"
        parameters = {} if observed else {"bounds": ParameterSpec(lambda sizes: (2,))}
        register(kernel(FACTOR_TYPES[kind], *BUILTIN_KERNELS[kind], hostile=hostile,
                        binding=GaussianBinding(
                            FACTOR_TYPES[kind].edge_roles, parameters,
                            ("axis", "bounds", "log_height", "intersection", "combined"),
                            _pack, message, energy,
                            GaussianConditioning("out", validate_range) if observed else None,
                            statistics=results, readout=results,
                            moment_projections=frozenset({"gaussian_first_second"}),
                            iterative=True, objective="interval EP", admission=admission,
                            work={"scalar_interval_tilts": 1})))
