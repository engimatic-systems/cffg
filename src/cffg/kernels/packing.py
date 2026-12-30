"""Host-side shape, support, and packing contracts shared by kernel families."""

import numpy as np

from cffg.kernels.ef import NEG


class CompileError(ValueError):
    pass


def _log_of(arr: np.ndarray) -> np.ndarray:
    """Elementwise log with exact zeros mapped to NEG, the engine's finite
    log-zero (semantically zero: exp(NEG) == 0, and NEG - NEG == 0).

    The floor under the log branch is the dtype's smallest normal, so log(0)
    is never evaluated even for the entries the where-mask discards — a
    literal 1e-300 floor underflows to exactly 0 under float32 and both warns
    and returns -inf (cff-ey4p). Positive normal values are unchanged in any
    float dtype; positive subnormals clamp to log(tiny), which is finite.
    """
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    return np.where(arr > 0.0, np.log(np.maximum(arr, np.finfo(dtype).tiny)), NEG)


def _expect(name: str, arr: np.ndarray, shape: tuple[int, ...]) -> None:
    if arr.shape != shape:
        raise CompileError(
            f"factor {name!r}: parameter shape {arr.shape} != expected {shape}"
        )


def _stochastic(name: str, arr: np.ndarray, *, role: str = "conditional") -> None:
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise CompileError(
            f"factor {name!r}: {role} must contain finite nonnegative probabilities"
        )
    sums = arr.sum(axis=0)
    if not np.allclose(sums, 1.0, atol=1e-6):
        raise CompileError(
            f"factor {name!r}: {role} not column-stochastic (col sums {sums}); "
            "true-FE semantics require normalized factors"
        )


def packed_parameters(kernel, template, members, resolved):
    """Pack once, checking the declared keys and member axis on the host."""
    for name in members:
        factor = template.factors[name]
        sizes = {
            role: template.variables[var].dim or template.variables[var].cardinality
            for role, var in factor.edges.items()
        }
        for role, spec in kernel.binding.parameters.items():
            expected = tuple(spec.shape(sizes))
            if spec.probability_axis is not None and (
                not isinstance(spec.probability_axis, int)
                or not -len(expected) <= spec.probability_axis < len(expected)
            ):
                raise ValueError(
                    f"factor {name!r}: parameter {role!r} probability axis is outside shape {expected}"
                )
            if spec.permutation and len(spec.permutation) != len(expected):
                raise ValueError(
                    f"factor {name!r}: parameter {role!r} permutation does not match rank {len(expected)}"
                )
            actual = resolved[factor.param_blobs[role]].shape
            if actual != expected:
                raise ValueError(
                    f"factor {name!r}: parameter {role!r} shape {actual} != {expected}"
                )
    packed = (
        {}
        if kernel.pack_params is None
        else kernel.pack_params(template, members, resolved)
    )
    if set(packed) != set(kernel.param_keys):
        raise ValueError(
            f"kernel {kernel.impl_id!r}: pack_params returned keys {sorted(packed)}, "
            f"declared param_keys {sorted(kernel.param_keys)}"
        )
    result = {}
    for key, value in packed.items():
        arr = np.asarray(value)
        if not arr.ndim or arr.shape[0] != len(members):
            raise ValueError(
                f"kernel {kernel.impl_id!r}: parameter {key!r} needs member axis {len(members)}, got {arr.shape}"
            )
        result[key] = arr
    return result


def parameter_paths(kernel, group_name):
    """Resolve logical packed keys to stable persistent-state addresses."""
    bare = {spec.key for spec in kernel.binding.parameters.values() if spec.group_key}
    if len(bare) > 1:
        raise ValueError("only one packed parameter may occupy the group-name key")
    return {
        key: group_name if key in bare else f"{group_name}:{key}"
        for key in kernel.param_keys
    }
