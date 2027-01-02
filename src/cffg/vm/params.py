"""Validated named writes into compiled parameter arenas."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from cffg.kernels.changing_learning import check_count_representation
from cffg.core.numeric import _working_float, _validate_covariance

if TYPE_CHECKING:  # pragma: no cover - typing only
    from cffg.compiler.compiled import MemberAddress, ParameterAddress
    from cffg.vm.engine import Engine


_PROBABILITY_AXES = {
    ("categorical", "statistic"): 0,
    ("matrix_cat", "matrix"): 0,
    ("transition_mixture", "matrices"): 1,
}


@dataclass(frozen=True)
class _RuntimeWrite:
    key: str
    index: int
    value: np.ndarray


def _numeric(name: str, value: object) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric") from error
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.complexfloating
    ):
        raise TypeError(f"{name} must be a real numeric array")
    return array


def _validate_probability(
    factor_type: str, role: str, value: np.ndarray, name: str, axis=None
) -> None:
    if axis is None:
        axis = _PROBABILITY_AXES.get((factor_type, role))
    if axis is None:
        raise ValueError(
            f"{name}: role {role!r} of {factor_type!r} is not a probability parameter"
        )
    working = _working_float(value)
    if not np.all(np.isfinite(working)) or np.any(working < 0.0):
        raise ValueError(f"{name} must contain finite nonnegative probabilities")
    totals = working.sum(axis=axis)
    # Cover summation roundoff without relaxing the serialized simplex.
    tolerance = (
        16.0
        * working.shape[axis]
        * np.finfo(working.dtype).eps
        * np.maximum(1.0, np.abs(totals))
    )
    if not np.all(np.abs(totals - 1.0) <= tolerance):
        raise ValueError(
            f"{name} must sum to one along serialized axis {axis}"
        )


def _serialized_shape(
    params: Mapping[str, object],
    member: "MemberAddress",
    address: "ParameterAddress",
) -> tuple[int, ...]:
    if address.key not in params:
        raise KeyError(f"parameter mapping has no runtime array {address.key!r}")
    runtime_shape = tuple(np.shape(params[address.key]))
    if not runtime_shape or address.index >= runtime_shape[0]:
        raise ValueError(
            f"runtime address {address.key!r}[{address.index}] is outside shape "
            f"{runtime_shape}"
        )
    row_shape = runtime_shape[1:]
    if address.permutation:
        return tuple(row_shape[i] for i in np.argsort(address.permutation))
    return row_shape


def _runtime_layout(
    factor_type: str, address: "ParameterAddress", value: np.ndarray
) -> np.ndarray:
    if address.permutation:
        return value.transpose(address.permutation)
    return value


def _transform(
    factor_type: str, address: "ParameterAddress", value: np.ndarray
) -> np.ndarray:
    from cffg.compiler.compiled import NEG

    if address.transform == "identity":
        transformed = value
    elif address.transform == "probability_to_log":
        working = _working_float(value)
        dtype = working.dtype
        transformed = np.where(
            working > 0.0,
            np.log(np.maximum(working, np.finfo(dtype).tiny)),
            np.asarray(NEG, dtype=dtype),
        )
    else:
        transformed = np.linalg.inv(_working_float(value))
    return _runtime_layout(factor_type, address, np.asarray(transformed))


def _apply_runtime_writes(
    params: Mapping[str, object], writes: list[_RuntimeWrite]
) -> dict[str, object]:
    """Validate all row writes, then update each stacked array once."""
    pending: dict[tuple[str, int], np.ndarray] = {}
    for write in writes:
        if write.key not in params:
            raise KeyError(f"parameter mapping has no runtime array {write.key!r}")
        destination = params[write.key]
        if destination.ndim == 0 or not 0 <= write.index < destination.shape[0]:
            raise ValueError(
                f"runtime address {write.key!r}[{write.index}] is outside "
                f"shape {destination.shape}"
            )
        if write.value.shape != destination.shape[1:]:
            raise ValueError(
                f"runtime write {write.key!r}[{write.index}] shape "
                f"{write.value.shape} != {destination.shape[1:]}"
            )
        row = (write.key, write.index)
        if row in pending and not np.array_equal(pending[row], write.value):
            raise ValueError(f"conflicting values reach runtime row {row}")
        pending[row] = write.value

    by_key: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for (key, index), value in pending.items():
        by_key[key].append((index, value))

    out = dict(params)
    for key, rows in by_key.items():
        rows.sort(key=lambda item: item[0])
        if isinstance(out[key], np.ndarray):
            array = out[key].copy()
            for index, value in rows:
                array[index] = value
            out[key] = array
            continue
        indices = jnp.asarray([index for index, _ in rows], dtype=jnp.int32)
        values = jnp.asarray(
            np.stack([value for _, value in rows]), dtype=out[key].dtype
        )
        out[key] = out[key].at[indices].set(values)
    return out


def _condition_transition(engine, params, name, matrix):
    """Condition a dedicated matrix_cat for one private branch solve."""
    member = engine.arena.member_of[name]
    address = member.parameter("matrix")
    value = _transform(member.factor_type, address, matrix)
    return _apply_runtime_writes(params, [_RuntimeWrite(address.key, address.index, value)])


def with_log_priors(engine, params, priors, *, moments=None):
    """Install categorical log masses and Gaussian moments, after learning.

    A filtered belief belongs to this member, even when multiple priors
    were initialized from the same blob. Keep finite tails in log space.
    """
    writes = []
    for name, logs in priors.items():
        member = engine.arena.member_of[name]
        if member.factor_type != "categorical":
            raise ValueError(f"{name!r} is not a categorical prior")
        address = member.parameter("statistic")
        writes.append(_RuntimeWrite(address.key, address.index, logs))
    for name, (mean, cov) in (moments or {}).items():
        member = engine.arena.member_of[name]
        if member.factor_type not in ("gaussian", "gaussian_mixture"):
            raise ValueError(f"{name!r} is not a Gaussian prior")
        for role, raw in (("mean", mean), ("cov", cov)):
            address = member.parameter(role)
            value = np.asarray(raw, dtype=params[address.key].dtype)
            if role == "cov":
                _validate_covariance(value, name)
            value = _transform(member.factor_type, address, value)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"unresolved Gaussian boundary {name!r}")
            writes.append(_RuntimeWrite(address.key, address.index, value))
    from cffg.vm.reserved_parameters import ReservedParameters
    if isinstance(params, ReservedParameters):
        return ReservedParameters.pack(_apply_runtime_writes(params.host(), writes), params.rows)
    return _apply_runtime_writes(params, writes)


def set_params(
    engine: "Engine",
    params: Mapping[str, object],
    updates: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    """Return a new runtime parameter mapping with validated named updates.

    Factor names resolve through the compiler's role-bearing member map.
    Updating a serialized blob and role fans out to every runtime member that
    reads the same pair, preserving template-level parameter tying.
    """
    if not isinstance(updates, Mapping):
        raise TypeError("updates must map factor names to role mappings")

    from cffg.vm.reserved_parameters import ReservedParameters
    layout = params.rows if isinstance(params, ReservedParameters) else None
    if layout is not None:
        params = params.host()
    requested: dict[tuple[str, str], np.ndarray] = {}
    for factor_name, role_updates in updates.items():
        if factor_name not in engine.arena.member_of:
            raise KeyError(f"unknown or parameterless factor {factor_name!r}")
        if factor_name not in engine.arena.writable_members:
            if any(plan.ftype == "matrix_cat" and factor_name in plan.sources
                   for plan in engine.arena.learn_plans):
                raise ValueError(f"factor {factor_name!r} is a learner-owned transition")
            raise ValueError(
                f"factor {factor_name!r} has only an internal composite address"
            )
        if not isinstance(role_updates, Mapping):
            raise TypeError(f"updates for factor {factor_name!r} must map roles to arrays")
        member = engine.arena.member_of[factor_name]
        known_roles = {address.role for address in member.parameters}
        unknown_roles = sorted(set(role_updates) - known_roles)
        if unknown_roles:
            raise KeyError(
                f"factor {factor_name!r} has roles {sorted(known_roles)}, not "
                f"{unknown_roles}"
            )
        for role, raw in role_updates.items():
            address = member.parameter(role)
            name = f"factor {factor_name!r} role {role!r}"
            value = _numeric(name, raw)
            expected_shape = _serialized_shape(params, member, address)
            if value.shape != expected_shape:
                raise ValueError(
                    f"{name} shape {value.shape} != serialized blob shape "
                    f"{expected_shape}"
                )
            if address.transform == "probability_to_log":
                _validate_probability(member.factor_type, role, value, name, address.probability_axis)
            elif address.transform == "covariance_to_precision":
                _validate_covariance(value, name)
            elif not np.all(np.isfinite(_working_float(value))):
                raise ValueError(f"{name} must be finite")
            blob_role = (address.blob, role)
            if blob_role in requested and not np.array_equal(
                requested[blob_role], value
            ):
                raise ValueError(
                    f"tied blob {address.blob!r} role {role!r} received unequal values"
                )
            requested[blob_role] = value.copy()

    # Named writes to learned transition tables must retain their declared face.
    for plan in engine.arena.learn_plans:
        if plan.change_hazard is None:
            continue
        allowed = np.asarray(plan.transition_support)
        axis = 1 if plan.ftype == "transition_mixture" else 0
        for target in plan.targets:
            value = requested.get((target.blob, target.role))
            if value is None:
                continue
            if not np.array_equal(value > 0, allowed):
                raise ValueError(f"learnable {plan.name!r}: named write changes transition support")
            with np.errstate(over="ignore", under="ignore"):
                candidate = np.asarray(value, dtype=params[target.key].dtype)
            check_count_representation(plan.name, candidate, allowed, axis)

    writes: list[_RuntimeWrite] = []
    for member in engine.arena.member_of.values():
        for address in member.parameters:
            blob_role = (address.blob, address.role)
            if blob_role not in requested:
                continue
            value = requested[blob_role]
            writes.append(
                _RuntimeWrite(
                    address.key,
                    address.index,
                    _transform(member.factor_type, address, value),
                )
            )
    updated = _apply_runtime_writes(params, writes)
    return updated if layout is None else ReservedParameters.pack(updated, layout)
