"""Numerical incidence tables passed to the native sweep, ledger and support owners."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from cffg._immutable import FrozenArray, ImmutableRecord
from cffg.kernels import FactorKernel


@dataclass(frozen=True, eq=False)
class Identity:
    value: object

    def __eq__(self, other):
        return isinstance(other, Identity) and self.value is other.value

    def __hash__(self):
        return id(self.value)


class Record(NamedTuple):
    constructor: type
    arguments: dict


def _pack(value):
    if isinstance(value, FactorKernel):
        return Identity(value)
    if isinstance(value, ImmutableRecord):
        return Record(type(value), {f.name: _pack(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, FrozenArray):
        return np.asarray(value)
    if isinstance(value, Mapping):
        return {k: _pack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(map(_pack, value))
    return value


def _restore(value):
    if isinstance(value, Identity):
        return value.value
    if isinstance(value, Record):
        return value.constructor(**{k: _restore(v) for k, v in value.arguments.items()})
    if isinstance(value, tuple):
        return tuple(map(_restore, value))
    if isinstance(value, dict):
        return {k: _restore(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class NumericalLayout:
    """The portion of an Arena consumed inside a sweep or scalar energy evaluation."""
    semiring: str
    member_of: tuple
    groups: tuple
    gauss_groups: tuple
    ef_groups: tuple
    mix_groups: tuple
    recurrence_groups: tuple
    prec_groups: tuple
    dirichlet_groups: tuple
    constraint_groups: tuple
    gfe_groups: tuple
    gfe_tm_groups: tuple
    hybrid_gfe_groups: tuple
    mu3_groups: tuple
    goal_parameter_plans: tuple
    interior_slot_groups: tuple
    support_slot_groups: tuple
    gaussian_entropy_groups: tuple
    ef_interior: tuple
    delta_slot_groups: tuple
    delta_pairs: jax.Array
    message_starts: jax.Array
    g_eta_starts: jax.Array
    g_lam_starts: jax.Array
    g_obs_starts: jax.Array

    @staticmethod
    def _indices(starts, slots, width):
        return starts[slots][..., None] + jnp.arange(width, dtype=starts.dtype)

    def message_indices(self, slots, card):
        return self._indices(self.message_starts, slots, card)

    def g_eta_indices(self, slots, dim):
        return self._indices(self.g_eta_starts, slots, dim)

    def g_lam_indices(self, slots, dim):
        flat = self._indices(self.g_lam_starts, slots, dim * dim)
        return flat.reshape((*flat.shape[:-1], dim, dim))

    def g_obs_indices(self, rows, dim):
        return self._indices(self.g_obs_starts, rows, dim)


class Operands(eqx.Module):
    """Keep array leaves visible through nested jit and vmap; restore native plan types at trace time."""
    layout: Record
    callbacks: tuple = eqx.field(static=True)

    @classmethod
    def from_arena(cls, arena, callbacks):
        values = {f.name: _pack(getattr(arena, f.name))
                  for f in fields(NumericalLayout) if f.name != "member_of"}
        values["member_of"] = tuple(sorted(arena.member_of))
        return cls(Record(NumericalLayout, values), tuple((k, Identity(v)) for k, v in callbacks))

    def operation(self, factory, *options):
        return eqx.Partial(_evaluate, factory, self, options)


def _evaluate(factory, operands, options, *args, **kwargs):
    return factory(_restore(operands.layout), *options)(*args, **kwargs)
