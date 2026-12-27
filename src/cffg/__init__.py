"""Supported pre-1.0 facade for common runtime and extension workflows."""

from importlib import import_module


_SUBPACKAGES = {"core", "goals", "models"}
_EXPORTS = {
    "CapacitySpec": "compiler.capacity",
    "DiscreteBinding": "kernels.bindings",
    "DiscreteMode": "kernels.bindings",
    "EFBinding": "kernels.bindings",
    "Engine": "vm.engine",
    "FactorKernel": "kernels.registry",
    "FailureDiagnostic": "vm.runtime_types",
    "FixedPointDifferentiator": "vm.implicit",
    "FixedPointGradient": "vm.implicit",
    "FunctionSpec": "core.functions",
    "GaussianAmortizer": "vm.amortization",
    "GaussianBinding": "kernels.bindings",
    "GaussianConditioning": "kernels.bindings",
    "GradientStatus": "vm.implicit",
    "HostileInputs": "kernels.registry",
    "LoadedBundle": "vm.bundle",
    "MNIW": "kernels.conj",
    "SquareRootMNIW": "kernels.conj",
    "MeanImplementation": "kernels.mean_functions",
    "MeanTrainer": "vm.training",
    "NIW": "kernels.conj",
    "NeuralTrainer": "vm.training",
    "ParameterSpec": "kernels.bindings",
    "PersistentArray": "kernels.learning_schema",
    "PersistentParameter": "kernels.learning_schema",
    "PersistentStateDescriptor": "kernels.learning_schema",
    "PersistentTarget": "kernels.learning_schema",
    "PlanResult": "vm.planning",
    "PolynomialFeatures": "vm.amortization",
    "RollingAgent": "agents.agent",
    "RunStatus": "vm.engine",
    "TrainingConfig": "vm.training",
    "build_gridworld": "models.gridworld",
    "compile_template": "compiler.compile",
    "fixed_point_gradient": "vm.implicit",
    "initialize_neural_parameters": "kernels.neural",
    "load_bundle": "vm.bundle",
    "neural_mean": "kernels.neural",
    "save_bundle": "vm.bundle",
    "register_kernel": "kernels.registry",
    "register_mean_function": "kernels.mean_functions",
    "resolve_persistent_state": "kernels.learning_schema",
    "set_params": "vm.params",
}


def __getattr__(name):
    """Keep core imports independent of JAX while retaining the public facade."""
    if name in _SUBPACKAGES:
        return import_module(f".{name}", __name__)
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"cffg.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | _SUBPACKAGES)

__all__ = list(_EXPORTS)
