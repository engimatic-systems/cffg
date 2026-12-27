"""Portable neural layout with deferred JAX evaluation and initialization."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cffg.core.functions import FunctionSpec


@dataclass(frozen=True)
class NeuralArchitecture:
    widths: tuple[int, ...]
    activation: str

    @property
    def parameter_count(self) -> int:
        return sum(output * (input_ + 1) for input_, output in zip(self.widths, self.widths[1:]))

    @property
    def dense_products(self) -> int:
        return sum(input_ * output for input_, output in zip(self.widths, self.widths[1:]))


def neural_architecture(configuration: Mapping) -> NeuralArchitecture:
    """Every layer packs its row-major matrix then bias; the output is affine."""
    if set(configuration) != {"widths", "activation"}:
        raise ValueError("neural architecture requires exactly widths and activation")
    widths = configuration["widths"]
    if not isinstance(widths, (tuple, list)) or len(widths) < 2:
        raise ValueError("neural widths must include input and output dimensions")
    if any(not isinstance(width, int) or isinstance(width, bool) or width <= 0 for width in widths):
        raise ValueError("neural widths must be positive integers")
    activation = configuration["activation"]
    if activation not in ("tanh", "identity"):
        raise ValueError("neural hidden activation must be tanh or identity")
    return NeuralArchitecture(tuple(widths), activation)


def neural_mean(widths: Sequence[int], *, activation="tanh", method="linearization") -> FunctionSpec:
    """Declare a portable Gaussian mean network, separately from weights and noise."""
    configuration = {"widths": list(widths), "activation": activation}
    neural_architecture(configuration)
    return FunctionSpec("cffg.mean.mlp", "1.0.0", configuration=configuration, method=method)


def parameter_shape(input_dim, output_dim, configuration):
    architecture = neural_architecture(configuration)
    if (architecture.widths[0], architecture.widths[-1]) != (input_dim, output_dim):
        raise ValueError("neural architecture input/output dimensions do not match Gaussian edges")
    return (architecture.parameter_count,)


def evaluate(x, parameters, configuration):
    # Resolution and inventory can import this callback without importing JAX.
    return neural_value(x, parameters, neural_architecture(configuration))


def work(input_dim, output_dim, configuration):
    parameter_shape(input_dim, output_dim, configuration)
    architecture = neural_architecture(configuration)
    return {
        "network_parameters": architecture.parameter_count,
        "dense_products_per_value": architecture.dense_products,
        "hidden_activations_per_value": sum(architecture.widths[1:-1]) if architecture.activation == "tanh" else 0,
    }


def neural_value(x, parameters, architecture: NeuralArchitecture):
    import jax.numpy as jnp

    if parameters.shape != (architecture.parameter_count,):
        raise ValueError("neural parameter vector does not match the architecture")
    if x.shape != (architecture.widths[0],):
        raise ValueError("neural input vector does not match the architecture")
    offset = 0
    value = x
    for index, (input_, output) in enumerate(zip(architecture.widths, architecture.widths[1:])):
        count = input_ * output
        matrix = parameters[offset:offset + count].reshape(output, input_)
        offset += count
        value = matrix @ value + parameters[offset:offset + output]
        offset += output
        if index < len(architecture.widths) - 2 and architecture.activation == "tanh":
            value = jnp.tanh(value)
    return value


def initialize_neural_parameters(function: FunctionSpec, key, *, dtype=np.float32):
    """Glorot normal weights and zero biases; random choices use only the given key."""
    import jax
    import jax.numpy as jnp

    if function.impl_id != "cffg.mean.mlp":
        raise ValueError("neural initialization requires the cffg.mean.mlp implementation")
    from cffg.kernels.mean_functions import resolve_mean_function

    resolve_mean_function(function)
    architecture = neural_architecture(function.configuration)
    keys = jax.random.split(key, len(architecture.widths) - 1)
    values = []
    for key, input_, output in zip(keys, architecture.widths, architecture.widths[1:]):
        matrix = jax.random.normal(key, (output, input_), dtype)
        matrix *= jnp.sqrt(jnp.asarray(2 / (input_ + output), dtype))
        values.extend((matrix.reshape(-1), jnp.zeros(output, dtype)))
    return jnp.concatenate(values)
