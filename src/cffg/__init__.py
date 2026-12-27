"""Supported pre-1.0 facade for everyday modeling and inference."""

from importlib import import_module


_SUBPACKAGES = {"core", "goals", "models", "viz"}
_EXPORTS = {
    "Colony": "agents.colony",
    "Engine": "vm.engine",
    "FailureDiagnostic": "vm.runtime_types",
    "FunctionSpec": "core.functions",
    "Learnables": "vm.learn",
    "LoadedBundle": "vm.bundle",
    "MeanTrainer": "vm.training",
    "NeuralTrainer": "vm.training",
    "RollingAgent": "agents.agent",
    "RunStatus": "vm.engine",
    "Template": "core",
    "TrainingConfig": "vm.training",
    "build_gridworld": "models.gridworld",
    "compile_template": "compiler.compile",
    "load_bundle": "vm.bundle",
    "neural_mean": "kernels.neural",
    "save_bundle": "vm.bundle",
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
