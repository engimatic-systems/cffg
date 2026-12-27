"""Factor rules, bindings and registration for extension authors."""

from .bindings import (
    DiscreteBinding, DiscreteMode, EFBinding, GaussianBinding,
    GaussianConditioning, ParameterSpec,
)
from .conj import MNIW, NIW, SquareRootMNIW
from .learning_schema import (
    PersistentArray, PersistentParameter, PersistentStateDescriptor, PersistentTarget,
    resolve_persistent_state,
)
from .neural import initialize_neural_parameters
from .mean_functions import MeanImplementation, register_mean_function
from .registry import (
    BUILTIN_KERNELS, KERNELS, FactorKernel, HostileInputs, kernel_for,
    register_kernel, unregister_kernel,
)

__all__ = [
    "BUILTIN_KERNELS", "DiscreteBinding", "DiscreteMode", "EFBinding", "FactorKernel",
    "GaussianBinding", "GaussianConditioning", "HostileInputs", "KERNELS",
    "MNIW", "MeanImplementation", "NIW", "ParameterSpec", "PersistentArray",
    "PersistentParameter", "PersistentStateDescriptor", "PersistentTarget", "SquareRootMNIW",
    "initialize_neural_parameters", "kernel_for", "register_kernel", "register_mean_function",
    "resolve_persistent_state", "unregister_kernel",
]
