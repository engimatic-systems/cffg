"""Normalized log scores on a withheld DATA port, in its measured coordinates."""

import math

import numpy as np
from scipy.special import logsumexp

from cffg.compiler.compiled import NEG
from cffg.kernels.gaussian_kernels import validate_observation
from cffg.vm.hybrid_goal_likelihood import constant_goal_log_density
from cffg.vm.readouts.discrete import missing_category


def _normalize(logits):
    # Restore the exact log-zero sentinel before promotion. Exponentiating
    # first would also discard finite tail probabilities on narrow dtypes.
    zero = np.asarray(NEG, dtype=logits.dtype)
    values = np.where(logits == zero, -np.inf, logits.astype(np.float64))
    normalizer = logsumexp(values)
    if not np.isfinite(normalizer):
        raise ValueError("predictive distribution has no finite normalizer")
    return values - normalizer


def validate_log_prior(logs, dtype, size):
    """Check the active log simplex at the checkpoint's native precision."""
    if logs.dtype != dtype or logs.shape != (size,) or not np.isfinite(logs).all():
        raise ValueError("invalid categorical boundary")
    normalized = _normalize(logs)
    live = np.isfinite(normalized)
    # Rounding error in one normalized log vector, independent of tail magnitude.
    if np.max(np.abs(normalized[live] - logs[live])) > 8 * np.finfo(dtype).eps:
        raise ValueError("unnormalized categorical boundary")


def log_marginal(engine, state, name, *, messages=None):
    """Normalized posterior on an active categorical edge, ready for the next prior."""
    arena = engine.arena
    edge = arena.edges[name]
    rows = arena.message_indices([edge.slot0, edge.slot1], edge.card)
    pair = (np.asarray(state.messages) if messages is None else messages)[rows]
    zero = np.asarray(NEG, dtype=pair.dtype)
    support = (pair != zero).all(axis=0)
    logits = np.where(support, pair.astype(np.float64).sum(axis=0), -np.inf)
    logs = _normalize(logits)
    return np.where(np.isneginf(logs), zero, logs).astype(pair.dtype)


def _component_law(engine, state, edge):
    """Keep a mixture intact through a chain of unbranched affine observations."""
    arena = engine.arena
    path, visited = [], set()
    while edge not in visited:
        visited.add(edge)
        owners = [name for name, role in arena.endpoints[edge] if role == "out"]
        if len(owners) != 1:
            return None
        name, = owners
        member = arena.member_of.get(name)
        if not member or member.factor_type != "gaussian_linear":
            break
        path.append(member)
        edge, = (key for key, ends in arena.endpoints.items() if (name, "in") in ends)
    else:
        return None
    for group in arena.mix_groups:
        if name in group.members:
            slot = group.s_gather[group.members.index(name)]
            weights = _normalize(np.asarray(state.messages)[arena.message_indices(slot, group.k_sel)])
            break
    else:
        return None
    law = engine.gaussian_mixture_predictives(state)[name]
    if not law["proper"]:
        raise ValueError("improper Gaussian mixture prediction")
    if "log_weight" in law:
        weights = _normalize(law["log_weight"])
    support = np.isfinite(weights)
    means = law["component_mean"][support].astype(np.float64)
    covariances = law["component_covariance"][support].astype(np.float64)
    def parameter(member, role):
        address = member.parameter(role)
        return np.asarray(state.params[address.key][address.index], dtype=np.float64)

    for member in reversed(path):
        matrix, precision = parameter(member, "matrix"), parameter(member, "cov")
        means = means @ matrix.T + parameter(member, "offset")
        covariances = matrix @ covariances @ matrix.T + np.linalg.inv(precision)
    return weights[support], means, covariances


def log_predictive(engine, state, port, value):
    """Evaluate a normalized categorical or Gaussian predictive, never a ledger difference."""
    arena = engine.arena
    edge = arena.ports[port].variable
    info = arena.edges[edge]
    if port in arena.data_slots:
        slot = arena.data_slots[port]
        messages = np.asarray(state.messages)
        if not missing_category(messages[arena.message_indices(slot, info.card)]):
            raise ValueError("prediction requires a missing DATA port")
        if type(value) is not int or not 0 <= value < info.card:
            raise ValueError(f"reading outside the support of {port!r}")
        logits = messages[arena.message_indices(info.slot0, info.card)]
        return float(_normalize(logits)[value])
    if port not in arena.gauss_data or state.g_mask[arena.gauss_data[port][0]]:
        raise ValueError("prediction requires a missing port with a known density")
    target = validate_observation(value, info.dim)
    components = _component_law(engine, state, edge) if arena.mix_groups else None
    if components is None:
        mean, covariance = engine.gaussian_marginal(state, edge)
        density = constant_goal_log_density(mean, covariance, target)
    else:
        weights, means, covariances = components
        density = logsumexp([w + constant_goal_log_density(m, c, target)
                             for w, m, c in zip(weights, means, covariances, strict=True)])
    if not math.isfinite(density):
        raise ValueError("nonfinite predictive log density")
    return float(density)
