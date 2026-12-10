"""Bounded reuse of fused callers whose complete static arena layouts agree."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import lru_cache
from hashlib import sha256

import jax
import numpy as np

from cffg import gauss, kernels, rules
from cffg._immutable import FrozenArray
from cffg.compiled import Arena
from cffg.schedule import Schedule


def _key(value):
    if isinstance(value, kernels.FactorKernel):
        return id(value)
    if isinstance(value, (FrozenArray, np.ndarray)):
        a = np.ascontiguousarray(value)
        return a.dtype.str, value.shape, sha256(a.view(np.uint8)).digest()
    if is_dataclass(value):
        return type(value), tuple(_key(getattr(value, f.name)) for f in fields(value))
    if isinstance(value, Mapping):
        return tuple((k, _key(v)) for k, v in value.items())
    if isinstance(value, tuple):
        return tuple(map(_key, value))
    return value


@dataclass(frozen=True)
class Layout:
    signature: tuple
    arena: Arena = field(compare=False)
    selection: str | Schedule = field(compare=False)
    # Retain registry callback identities for the lifetime of the cache key.
    callbacks: tuple = field(compare=False)


def registered_callbacks():
    registries = (rules.BP_UPDATES, rules.NODE_ENERGIES, rules.VMP_UPDATES, rules.VMP_ENERGIES,
                  kernels.KERNELS)
    callbacks = tuple((name, fn) for registry in registries for name, fn in registry.items())
    callbacks += (("gaussian equality", gauss.equality_messages),)
    return callbacks


def programs(arena, selection, policy, factory):
    # Numeric defaults belong to each instance. Fused sweeps and the ledger
    # consume State.params, so caching their closures needs only the layout.
    structure = replace(arena, log_params={})
    callbacks = registered_callbacks()
    signature = (_key(structure), _key(selection), jax.config.x64_enabled,
                 tuple((k, id(v)) for k, v in callbacks))
    return _build(Layout(signature, structure, selection, callbacks), policy, factory)


@lru_cache(maxsize=8)
def _build(layout, policy, factory):
    return factory(layout.arena, layout.selection, policy)
