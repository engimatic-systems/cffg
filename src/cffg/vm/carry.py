"""Read and install a set of member-local beliefs at a window boundary."""

import numpy as np

from cffg.compiler.compiled import NEG
from cffg.core.clock import _value
from cffg.core.ir import BoundaryFactorization
from cffg.core.numeric import _validate_covariance
from cffg.kernels.packing import _log_of
from cffg.vm.params import with_log_priors
from cffg.vm.readouts.predictive import log_marginal, validate_log_prior


def gaussian_record(mean, covariance, label):
    """Pack [mean | covariance] for one named checkpoint field per binding."""
    mean, covariance = np.asarray(mean), np.asarray(covariance)
    if mean.ndim != 1 or not np.isfinite(mean).all() or covariance.shape != (len(mean), len(mean)):
        raise ValueError(f"{label} has invalid Gaussian moments")
    _validate_covariance(covariance, label)
    return np.column_stack((mean, covariance))


def check_belief(
    value: np.ndarray,
    label: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
    normalized: bool = False,
) -> np.ndarray:
    """Validate categorical mass or Gaussian moments without changing checkpoint bits."""
    value = np.asarray(value)
    if expected_shape is not None and len(expected_shape) == 2:
        if value.shape != expected_shape:
            raise ValueError(f"{label} shape {value.shape} != {expected_shape}")
        return gaussian_record(value[:, 0], value[:, 1:], label)
    if value.ndim != 1:
        raise ValueError(f"{label} must be a 1-D categorical belief, got {value.shape}")
    if expected_shape is not None and value.shape != expected_shape:
        raise ValueError(f"{label} shape {value.shape} != {expected_shape}")
    if not np.all(np.isfinite(value)) or np.any(value < 0):
        raise ValueError(f"{label} must be finite and non-negative")
    total = value.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{label} must have positive finite mass")
    if normalized:
        real_dtype = value.dtype if np.issubdtype(value.dtype, np.floating) else float
        tolerance = np.finfo(real_dtype).eps * max(8, value.size * 4)
        if abs(float(total) - 1.0) > tolerance:
            raise ValueError(f"{label} must sum to one within dtype precision")
    return value.copy()


def normalized(value, label):
    """Normalize a categorical boundary without changing exact-zero support."""
    value = check_belief(value, label)
    return value / value.sum()


def initial_belief(template, arrays, binding):
    prior = template.factors[binding.prior]
    blobs = prior.param_blobs
    if prior.type == "gaussian":
        return gaussian_record(arrays[blobs["mean"]], arrays[blobs["cov"]], binding.name)
    blob = blobs["statistic"]
    if blob not in arrays:
        raise KeyError(f"agent belief {binding.name!r}: prior blob {blob!r} has no array")
    return normalized(arrays[blob], f"agent belief {binding.name!r} prior {binding.prior!r}")


def posteriors(engine, state, bindings, *, log_space=False):
    """Select only boundary edges, batching disjoint components by active shape."""
    discrete, continuous = [], []
    for b in bindings:
        (continuous if engine.arena.edges[b.posterior].dim else discrete).append(b.posterior)
    if continuous and engine.arena.gauss_data:
        # Terminal DATA readouts can report the predictive, even when the
        # observed posterior is a point mass. A proper prior cannot carry it.
        mask = np.asarray(state.g_mask)
        pinned = {engine.arena.ports[name].variable
                  for name, (row, _) in engine.arena.gauss_data.items() if mask[row]}
        if pinned.intersection(continuous):
            raise ValueError("an observed Gaussian carry has no positive definite covariance")
    moments = engine.gaussian_marginals(state, edges=continuous) if continuous else {}
    if log_space and discrete:
        messages = np.asarray(state.messages)
        masses = {edge: log_marginal(engine, state, edge, messages=messages) for edge in discrete}
    else:
        masses = engine.marginals(state, edges=discrete) if discrete else {}
    return {
        b.name: (gaussian_record(*moments[b.posterior], b.name) if b.posterior in moments
                 else masses[b.posterior] if log_space
                 else normalized(masses[b.posterior], f"filter posterior {b.posterior!r}"))
        for b in bindings
    }


def with_beliefs(engine, params, bindings, beliefs, *, log_space=False):
    discrete, continuous = {}, {}
    banks = {r.bank: r.mass for r in engine.arena.hybrid_regions if r.bank}
    for b in bindings:
        value = np.asarray(beliefs[b.name])
        if b.prior in banks:
            d = engine.arena.edges[b.posterior].dim
            discrete[banks[b.prior]] = value[:, 0]
            continuous[b.prior] = (value[:, 1:1+d], value[:, 1+d:].reshape(len(value), d, d))
        elif engine.arena.member_of[b.prior].factor_type == "gaussian":
            continuous[b.prior] = (value[:, 0], value[:, 1:])
        else:
            discrete[b.prior] = value if log_space else _log_of(value)
    return with_log_priors(engine, params, discrete, moments=continuous)


def condition_boundary(engine, state, budget):
    """A joint categorical edge stores the whole law over its named blocks."""
    bindings = engine.arena.carries
    if not bindings or any(b.factorization != BoundaryFactorization.JOINT
                           or engine.arena.edges[b.posterior].dim for b in bindings):
        raise ValueError("exact carry requires categorical JOINT bindings")
    return engine.condition_discrete(state, budget=budget)


def _exact_logs(logs, dtype):
    zero = np.dtype(dtype).type(NEG)
    # The wire reserves one bit pattern for structural impossibility.
    # Keep a finite value that rounds to that pattern on the live support.
    with np.errstate(over="raise", invalid="raise"):
        values = np.asarray(logs, dtype=dtype)
    values = np.where(values == zero, np.nextafter(zero, dtype.type(0)), values)
    values = np.where(np.isneginf(logs), zero, values)
    validate_log_prior(values, dtype, len(logs))
    return values


def stage_boundary(engine, state, *, separator=None):
    """Keep the solved parameters intact, including for subsequent ledger queries."""
    bindings = engine.arena.carries
    if separator is None:
        banks = {b.name: b for b in bindings
                 if engine.arena.member_of[b.prior].factor_type == "gaussian_mixture"}
        values = posteriors(engine, state, [b for b in bindings if b.name not in banks], log_space=True)
        if banks:
            from cffg.vm.readouts.regions import rows

            endpoints = rows(engine._hybrid, state)[3]
            for name, b in banks.items():
                logs, mean, cov = endpoints[b.prior]
                inactive = np.isneginf(logs)
                # An impossible label has no conditional moments. Keep a
                # proper inert row for the fixed-size prior parameter bank.
                cov = np.where(inactive[:, None, None], np.eye(mean.shape[1], dtype=mean.dtype), cov)
                values[name] = np.column_stack((_exact_logs(logs, logs.dtype), mean, cov.reshape(len(logs), -1)))
    else:
        values = {b.name: _exact_logs(separator.discrete_log_marginals[b.posterior],
                                      state.messages.dtype) for b in bindings}
    return tuple((b.name, b.prior, b.posterior, values[b.name].dtype.str, _value(values[b.name]))
                 for b in bindings)


def install_boundary(engine, params, records):
    bindings = engine.arena.carries
    owners = {b.name: b for b in bindings}
    if set(owners) != {row[0] for row in records}:
        raise ValueError("carry inventory differs from the compiled model")
    values = {}
    for name, prior, posterior, dtype, raw in records:
        b = owners[name]
        if (b.prior, b.posterior) != (prior, posterior) or dtype not in ("<f4", "<f8"):
            raise ValueError(f"invalid carry binding {name!r}")
        edge = engine.arena.edges[posterior]
        value = np.asarray(raw, dtype=dtype)
        if engine.arena.member_of[prior].factor_type == "gaussian_mixture":
            mass = next(r.mass for r in engine.arena.hybrid_regions if r.bank == prior)
            addr = engine.arena.member_of[mass].parameter("statistic")
            k, d = params[addr.key].shape[-1], edge.dim
            if value.shape != (k, 1 + d + d*d) or not np.isfinite(value).all():
                raise ValueError(f"invalid joint carry {name!r}")
            validate_log_prior(value[:, 0], params[addr.key].dtype, k)
            _validate_covariance(value[:, 1+d:].reshape(k, d, d), name)
        elif edge.dim:
            value = check_belief(value, name, expected_shape=(edge.dim, edge.dim + 1))
        else:
            key = engine.arena.member_of[prior].parameter("statistic").key
            validate_log_prior(value, params[key].dtype, edge.card)
        values[name] = value
    return with_beliefs(engine, params, bindings, values, log_space=True)
