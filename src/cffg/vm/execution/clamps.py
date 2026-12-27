"""Fixed-layout categorical evidence for ordinary discrete sweeps."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiler.compiled import NEG
from cffg.vm.reserved_parameters import numeric_parameters


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ClampedParameters(Mapping):
    """Expose the unchanged parameter namespace and the two evidence arrays to a sweep."""

    params: Mapping
    mask: jax.Array
    evidence: jax.Array

    def __getitem__(self, name):
        return self.params[name]

    def __iter__(self):
        return iter(self.params)

    def __len__(self):
        return len(self.params)


def active_clamps(state):
    """Keep both arrays for a traced mask or any commitment in the batch."""
    mask = state.clamp_mask
    if mask.size and (isinstance(mask, jax.core.Tracer) or np.asarray(mask).any()):
        return mask, state.clamp_evidence
    return None


def sweep_parameters(state):
    """Select one executable for the whole batch, independent of the chosen labels."""
    params = numeric_parameters(state.params)
    clamps = active_clamps(state)
    return params if clamps is None else ClampedParameters(params, *clamps)


def project_messages(params, messages, indices=None):
    """Intersect with hard evidence. A forbidden chosen label remains forbidden."""
    if not isinstance(params, ClampedParameters):
        return messages
    mask, evidence = params.mask, params.evidence
    if indices is not None:
        mask, evidence = mask[indices], evidence[indices]
    zero = jnp.asarray(NEG, messages.dtype)
    supported = evidence & (messages != zero)
    clamped = jnp.where(supported, jnp.zeros_like(messages), zero)
    return jnp.where(mask & jnp.isfinite(messages), clamped, messages)
