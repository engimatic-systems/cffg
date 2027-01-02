"""Local kernel calls shared by flooding, schedules, and public readouts.

These adapters never gather from a global message arena. In particular a
registerized scan can call them with its existing small local carry blocks.
"""

from dataclasses import dataclass, replace
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.kernels import efrules
from cffg.kernels.contracts import ExecutionDelta, HybridMessages
from cffg.kernels.rules import bp_equality, energy_equality


def parameters(group, values, rows=None):
    return {
        key: values[path] if rows is None else values[path][rows]
        for key, path in group.parameter_paths
    }


def discrete_input(group, incoming):
    if group.mode != "vmp":
        return incoming
    return tuple(
        efrules.CATEGORICAL.moments(
            efrules.CATEGORICAL.product(
                incoming[:, role, 0, :card], incoming[:, role, 1, :card]
            )
        )
        for role, card in enumerate(group.cards)
    )


def discrete_update(group, incoming, params, reduction):
    width = max(group.cards)
    if group.kernel is None:
        out = bp_equality(incoming, None, group.cards, width, reduction)
    else:
        binding = group.kernel.binding
        inputs = discrete_input(group, incoming)
        if group.mode == "vmp":
            out = binding.vmp.message(inputs, params, group.cards, width)
        else:
            out = binding.bp.message(inputs, params, group.cards, width, reduction)
    delta = out if isinstance(out, ExecutionDelta) else ExecutionDelta(out)
    expected = (incoming.shape[0], len(group.cards), width)
    if delta.outgoing.shape != expected:
        raise ValueError(
            f"group {group.name!r}: outgoing message shape {delta.outgoing.shape} != {expected}"
        )
    for fact in delta[1:]:
        if fact is not None and fact.shape != (incoming.shape[0],):
            raise ValueError(f"group {group.name!r}: expected one solver fact per member")
    return delta


def discrete_energy(group, incoming, params):
    if group.kernel is None:
        out = energy_equality(incoming, jnp.zeros(()), group.cards)
    else:
        mode = (
            group.kernel.binding.vmp if group.mode == "vmp" else group.kernel.binding.bp
        )
        out = mode.energy(discrete_input(group, incoming), params, group.cards)
    if out.shape != (incoming.shape[0],):
        raise ValueError(
            f"group {group.name!r}: node energy must have one value per member"
        )
    return out


def discrete_potential(group, params):
    out = group.kernel.binding.potential(params, group.cards)
    expected = (len(group.members), *group.cards)
    if out.shape != expected:
        raise ValueError(
            f"group {group.name!r}: log-potential shape {out.shape} != {expected}"
        )
    return out


def discrete_assignment(group, params, labels):
    """Select one log potential per member, retaining the native support dtype."""
    compact = group.kernel.binding.assignment
    if compact is not None:
        return np.asarray(compact(params, group.cards, jnp.asarray(labels)))
    joint = np.asarray(discrete_potential(group, params))
    return joint[(np.arange(len(group.members)), *labels.T)]


def discrete_readout(group, incoming, params):
    mode = group.kernel.binding.vmp if group.mode == "vmp" else group.kernel.binding.bp
    values = mode.readout(discrete_input(group, incoming), params, group.cards)
    for key, value in values.items():
        if not value.shape or value.shape[0] != incoming.shape[0]:
            raise ValueError(
                f"group {group.name!r}: readout {key!r} needs a member axis"
            )
    return values


@dataclass(frozen=True, eq=False)
class KernelIdentity:
    kernel: object

    def __hash__(self):
        return id(self.kernel)

    def __eq__(self, other):
        return isinstance(other, KernelIdentity) and self.kernel is other.kernel

    @property
    def binding(self):
        return self.kernel.binding


@dataclass(frozen=True)
class _AbstractGroup:
    kernel: KernelIdentity
    name: str
    roles: tuple
    members: range
    cards: tuple = ()
    dims: tuple = ()
    mode: str = "bp"
    observed_role: int | tuple[int, ...] | None = None
    taps: tuple = ()

    @property
    def observed_dim(self):
        return self.dims[self.observed_role]


def _abstract_parameters(packed):
    return tuple((key, jax.ShapeDtypeStruct(value.shape, jax.dtypes.canonicalize_dtype(value.dtype)))
                 for key, value in sorted(packed.items()))


def validate_discrete_shapes(group, packed, semiring, *, row_count=None):
    """Validate all declared modes once per binding, dtype and packed shape."""
    abstract = _AbstractGroup(KernelIdentity(group.kernel), group.type, group.roles,
                              range(len(group.members) if row_count is None else row_count), cards=group.cards)
    _check_discrete_shapes(abstract, _abstract_parameters(packed), semiring,
                           jax.dtypes.canonicalize_dtype(np.float64))


@lru_cache(maxsize=512)
def _check_discrete_shapes(group, parameters, semiring, dtype):
    params = dict(parameters)
    m, r, width = len(group.members), len(group.cards), max(group.cards)
    if group.kernel.binding.supported is None:
        jax.eval_shape(lambda p: discrete_potential(group, p), params)
    else:
        support = tuple(jax.ShapeDtypeStruct((m, card), jnp.bool_) for card in group.cards)
        mask = jax.eval_shape(
            lambda masks, p: group.kernel.binding.supported(masks, p, group.cards), support, params)
        if mask.shape != (m,) or mask.dtype != jnp.bool_:
            raise ValueError(f"group {group.name!r}: support must return one boolean per member")
    assignment = group.kernel.binding.assignment
    if assignment is not None:
        labels = jax.ShapeDtypeStruct((m, r), jnp.int32)
        scores = jax.eval_shape(lambda p, x: assignment(p, group.cards, x), params, labels)
        if scores.shape != (m,) or not jnp.issubdtype(scores.dtype, jnp.floating):
            raise ValueError(f"group {group.name!r}: assignment must return one log value per member")
    modes = ("bp", "vmp") if group.kernel.binding.vmp is not None else ("bp",)
    for mode in modes:
        plan = replace(group, mode=mode)
        shape = (m, r, width) if mode == "bp" else (m, r, 2, width)
        inc = jax.ShapeDtypeStruct(shape, dtype)
        reductions = group.kernel.binding.semirings if mode == "bp" else (semiring,)
        for reduction in reductions:
            op = jnp.max if reduction == "max" else logsumexp
            jax.eval_shape(partial(discrete_update, plan, reduction=op), inc, params)
        jax.eval_shape(partial(discrete_energy, plan), inc, params)
        callbacks = plan.kernel.binding.vmp if mode == "vmp" else plan.kernel.binding.bp
        if callbacks.readout is not None:
            jax.eval_shape(partial(discrete_readout, plan), inc, params)


def gaussian_update(group, eta, precision, params, observation=None, mask=None):
    if group.kernel is None:
        from cffg.kernels import gauss

        d = group.dims[0]
        e, p = gauss.equality_messages(eta[..., :d], precision[..., :d, :d])
        outputs = tuple((e[:, r], p[:, r]) for r in range(len(group.roles)))
    else:
        outputs = group.kernel.binding.message(
            eta,
            precision,
            params,
            group.dims,
            group.observed_role,
            observation,
            mask,
        )
    delta = outputs if isinstance(outputs, ExecutionDelta) else ExecutionDelta(outputs)
    if group.taps:
        from cffg.kernels.gaussian_taps import messages
        delta = ExecutionDelta(messages(group, delta.outgoing, params))
    outputs = delta.outgoing
    hybrid = group.kernel is not None and group.kernel.binding.selector_support is not None
    if hybrid != isinstance(outputs, HybridMessages):
        raise ValueError(f"group {group.name!r}: inconsistent binary selector declaration")
    if hybrid:
        if outputs.selector.shape != (len(eta), 2):
            raise ValueError(f"group {group.name!r}: selector message must be [M,2]")
        outputs = outputs.gaussian
    if len(outputs) != len(group.roles):
        raise ValueError(
            f"group {group.name!r}: outgoing message needs one pair per role"
        )
    for role, dim, pair in zip(group.roles, group.dims, outputs):
        e, p = pair
        if e.shape != (eta.shape[0], dim) or p.shape != (eta.shape[0], dim, dim):
            raise ValueError(
                f"group {group.name!r}: outgoing message shape for {role!r} must be [M,{dim}] and [M,{dim},{dim}]"
            )
    return delta


def gaussian_message(group, eta, precision, params, observation=None, mask=None):
    return gaussian_update(group, eta, precision, params, observation, mask).outgoing


def gaussian_energy(group, eta, precision, params, observation=None, mask=None):
    if group.kernel is None:
        from cffg.kernels import gauss

        d = group.dims[0]
        out = gauss.equality_energy(eta[..., :d], precision[..., :d, :d])
    else:
        out = group.kernel.binding.energy(
            eta,
            precision,
            params,
            group.dims,
            group.observed_role,
            observation,
            mask,
        )
    if group.taps:
        from cffg.kernels.gaussian_taps import energy
        out = energy(group, out, eta, precision, params, observation, mask)
    if out.shape != (eta.shape[0],):
        raise ValueError(
            f"group {group.name!r}: node energy must have one value per member"
        )
    return out


def gaussian_readout(
    group, eta, precision, params, observation=None, mask=None, *, statistics=False, centered=False
):
    binding = group.kernel.binding
    callback = binding.statistics if statistics else binding.readout
    use_centered = statistics and centered and binding.centered_statistics is not None
    if use_centered:
        callback = binding.centered_statistics
    values = callback(
        eta, precision, params, group.dims, group.observed_role, observation, mask
    )
    if group.taps and statistics:
        from cffg.kernels.gaussian_taps import statistics as point_statistics
        values = point_statistics(group, values, eta, precision, params, observation, mask, centered=use_centered)
    for key, value in values.items():
        if not value.shape or value.shape[0] != eta.shape[0]:
            raise ValueError(
                f"group {group.name!r}: readout {key!r} needs a member axis"
            )
    return values


def validate_gaussian_shapes(group, packed, *, row_count=None):
    abstract = _AbstractGroup(KernelIdentity(group.kernel), group.type, group.roles,
                              range(len(group.members) if row_count is None else row_count),
                              dims=group.dims, observed_role=group.observed_role)
    _check_gaussian_shapes(abstract, _abstract_parameters(packed), jax.dtypes.canonicalize_dtype(np.float64))


@lru_cache(maxsize=512)
def _check_gaussian_shapes(group, parameters, dtype):
    params = dict(parameters)
    m, r, width = len(group.members), len(group.roles), max(group.dims)
    if group.kernel.binding.selector_support is not None:
        params["selector"] = jax.ShapeDtypeStruct((m, 2), dtype)
    eta = jax.ShapeDtypeStruct((m, r, width), dtype)
    precision = jax.ShapeDtypeStruct((m, r, width, width), dtype)
    observation = mask = None
    if group.observed_role is not None:
        if isinstance(group.observed_role, tuple):
            batch = m, len(group.observed_role)
            width = max(group.dims[r] for r in group.observed_role)
        else:
            batch, width = (m,), group.observed_dim
        observation = jax.ShapeDtypeStruct((*batch, width), dtype)
        mask = jax.ShapeDtypeStruct(batch, dtype)
    args = (eta, precision, params, observation, mask)
    jax.eval_shape(partial(gaussian_message, group), *args)
    jax.eval_shape(partial(gaussian_energy, group), *args)
