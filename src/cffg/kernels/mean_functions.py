"""Host-only registry of reconstructible nonlinear mean implementations.

Declarations and shape providers do not need JAX. Numerical evaluation enters
only through a configured Gaussian kernel; weights are always dynamic arrays.
"""

from dataclasses import dataclass
from collections.abc import Callable

from cffg.core import metadata
from cffg.core.functions import FunctionSpec
from cffg.core.metadata import BUILTIN_MEANS, MeanVersionError, MissingMeanImplementationError


class MeanShapeError(ValueError):
    pass


@dataclass(frozen=True)
class MeanImplementation:
    """Trusted implementation of a serialized mean function.

    Set `point_trainable=True` to fit the flat parameters with MeanTrainer.
    Evaluation must support JAX derivatives in both inputs and parameters.
    Omitting the flag preserves legacy network work declarations.
    """

    impl_id: str
    version: str
    parameter_shape: Callable
    evaluate: Callable
    work: Callable | None = None
    point_trainable: bool | None = None


MEAN_IMPLEMENTATIONS: dict[str, MeanImplementation] = {}


def register_mean_function(implementation: MeanImplementation):
    FunctionSpec(implementation.impl_id, implementation.version)
    if not callable(implementation.parameter_shape) or not callable(implementation.evaluate):
        raise TypeError("mean implementation requires shape and evaluation callbacks")
    if implementation.work is not None and not callable(implementation.work):
        raise TypeError("mean work declaration must be callable")
    if implementation.point_trainable is not None and type(implementation.point_trainable) is not bool:
        raise TypeError("mean point_trainable declaration must be a boolean")
    if implementation.impl_id in MEAN_IMPLEMENTATIONS:
        raise ValueError(f"mean implementation {implementation.impl_id!r} is already registered")
    MEAN_IMPLEMENTATIONS[implementation.impl_id] = implementation
    return implementation


def resolve_mean_function(spec: FunctionSpec) -> MeanImplementation:
    return metadata.require_mean(spec)


def _affine_shape(di, do, configuration):
    if configuration:
        raise ValueError("affine mean has no configuration fields")
    return (do * (di + 1),)


def _affine(x, parameters, configuration):
    di = x.shape[0]
    do = parameters.shape[0] // (di + 1)
    return parameters[:do * di].reshape(do, di) @ x + parameters[do * di:]


def _cubic_shape(di, do, configuration):
    if configuration or di != do:
        raise MeanShapeError("elementwise cubic mean requires equal dimensions and no configuration")
    return (1,)


def _cubic(x, parameters, configuration):
    return x + parameters[0] * x ** 3


register_mean_function(MeanImplementation(*BUILTIN_MEANS["affine"], _affine_shape, _affine))
register_mean_function(MeanImplementation(*BUILTIN_MEANS["cubic"], _cubic_shape, _cubic))

from cffg.kernels import neural as _neural_schema

register_mean_function(MeanImplementation(
    *BUILTIN_MEANS["mlp"], _neural_schema.parameter_shape, _neural_schema.evaluate,
    _neural_schema.work, point_trainable=True,
))

metadata.mean_registry = lambda: MEAN_IMPLEMENTATIONS
