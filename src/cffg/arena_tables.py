"""Numeric execution operands lowered from the immutable host arena.

Indices travel as one device buffer. Its layout describes array shapes and
registered rule bindings, so a wire edit can change every address without
changing the JAX program. Host labels are resolved to failure ranks here.
"""

from dataclasses import dataclass, field, fields
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cffg import compiled
from cffg.execution.failures import FailureIndex
from cffg.kernel_runtime import KernelIdentity


def _runtime_record(cls, operands):
    # These private views inherit properties such as observed_dim and
    # param_size. Host publication freezes arrays and is unnecessary here.
    view = type("Runtime" + cls.__name__, (cls,), {"__post_init__": lambda self: None})
    names = tuple(f.name for f in fields(cls))
    jax.tree_util.register_dataclass(view, data_fields=operands,
                                     meta_fields=tuple(n for n in names if n not in operands))
    return view


_GROUP_TYPES = {
    cls: _runtime_record(cls, operands.split())
    for cls, operands in (
        (compiled.GroupPlan, "members gather scatter gather_both"),
        (compiled.GaussianTapRole, "rows indices"),
        (compiled.GaussGroupPlan, "members gather scatter obs_rows taps"),
        (compiled.EfGroupPlan, "members gather scatter obs_rows"),
        (compiled.DirichletGroupPlan, "members priors gather_both scatter prior_scatter count_scatter"),
        (compiled.ConstraintPlan, "members gather scatter"),
        (compiled.MixGroupPlan, "members g_gather g_scatter s_gather s_scatter"),
        (compiled.RecurrencePlan, "members d_gather_both d_scatter drive_gather_both drive_scatter "
                                  "component_ids children owner_indices parameter_rows"),
        (compiled.PrecGroupPlan, "members x_gather_both tau_gather_both x_scatter tau_scatter"),
        (compiled.HybridGfePlan, "members goal_members g_gather g_scatter s_gather s_scatter"),
        (compiled.GfeTmPlan, "members gather scatter"),
        (compiled.GfePlan, "members gather_z scatter_z scatter_x goal_members goal_priors "
                           "goal_prior_scatter goal_count_scatter"),
        (compiled.Mu3Plan, "rows members"),
        (compiled.GoalParameterPlan, "group_rows prior_scatter count_scatter"),
    )
}


@partial(jax.tree_util.register_dataclass, data_fields=("rows",), meta_fields=("name",))
@dataclass(frozen=True)
class _Rows:
    name: int | str
    rows: object

    def __iter__(self):
        return iter((self.name, self.rows))


# Logical discrete slot numbers are resolved once. A sweep only adds the
# static within-segment offset when indexing the flat message buffer.
_MESSAGE_SLOTS = {
    compiled.GroupPlan: ("gather", "scatter", "gather_both"),
    compiled.DirichletGroupPlan: ("gather_both", "scatter", "prior_scatter", "count_scatter"),
    compiled.ConstraintPlan: ("gather", "scatter"),
    compiled.MixGroupPlan: ("s_gather", "s_scatter"),
    compiled.HybridGfePlan: ("s_gather", "s_scatter"),
    compiled.GfePlan: ("gather_z", "scatter_z", "scatter_x", "goal_prior_scatter", "goal_count_scatter"),
    compiled.GfeTmPlan: ("gather", "scatter"),
    compiled.RecurrencePlan: ("d_gather_both", "d_scatter"),
    compiled.GoalParameterPlan: ("prior_scatter", "count_scatter"),
}


def _group_view(plan, failures, starts):
    values = vars(plan).copy()
    for key in _MESSAGE_SLOTS.get(type(plan), ()):
        if values[key] is not None:
            values[key] = starts[np.asarray(values[key])]
    for key in ("members", "priors", "goal_members", "goal_priors"):
        if key in values:
            values[key] = failures.ranks(values[key])
    for key in ("param_blobs", "goal_param_edges", "goal_prior_blobs", "goal_tie_groups",
                "parameter_edges", "param_blob", "prior_blob"):
        if key in values:
            values[key] = ()
    if values.get("kernel") is not None:
        values["kernel"] = KernelIdentity(values["kernel"])
    if "taps" in values:
        values["taps"] = tuple(_group_view(tap, failures, starts) for tap in values["taps"])
    if "group_rows" in values:
        values["group_rows"] = tuple(_Rows(name, np.array(rows)) for name, rows in values["group_rows"])
    return _GROUP_TYPES[type(plan)](**values)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RuntimeArena:
    semiring: str = field(metadata={"static": True})
    message_starts: object
    g_eta_starts: object
    g_lam_starts: object
    g_obs_starts: object
    groups: tuple
    dirichlet_groups: tuple
    constraint_groups: tuple
    gauss_groups: tuple
    mix_groups: tuple
    recurrence_groups: tuple
    prec_groups: tuple
    ef_groups: tuple
    gfe_groups: tuple
    goal_parameter_plans: tuple
    mu3_groups: tuple
    gfe_tm_groups: tuple
    hybrid_gfe_groups: tuple
    gauss_interior: tuple
    ef_interior: tuple
    interior_slot_groups: tuple
    support_slot_groups: tuple
    delta_slot_groups: tuple
    gaussian_entropy_rows: tuple
    exterior_slots: object
    data_indices: object

    def message_indices(self, slots, card):
        return slots[..., None] + jnp.arange(card)

    def g_eta_indices(self, slots, dim):
        return self.g_eta_starts[slots][..., None] + jnp.arange(dim)

    def g_lam_indices(self, slots, dim):
        return self.g_lam_starts[slots][..., None, None] + jnp.arange(dim * dim).reshape(dim, dim)

    def g_obs_indices(self, rows, dim):
        return self.g_obs_starts[rows][..., None] + jnp.arange(dim)


@jax.tree_util.register_static
@dataclass(frozen=True)
class TableLayout:
    structure: object
    slices: tuple
    semiring: str


class ArenaTables(NamedTuple):
    layout: TableLayout
    addresses: jax.Array

    @classmethod
    def from_arena(cls, arena):
        failures = FailureIndex(arena)
        starts = np.asarray(arena.message_starts)
        groups = {key: tuple(_group_view(group, failures, starts) for group in getattr(arena, key))
                  for key in ("groups", "dirichlet_groups", "constraint_groups", "gauss_groups",
                              "mix_groups", "recurrence_groups", "prec_groups", "ef_groups",
                              "gfe_groups", "goal_parameter_plans", "mu3_groups", "gfe_tm_groups",
                              "hybrid_gfe_groups")}
        view = RuntimeArena(
            arena.semiring, arena.message_starts, arena.g_eta_starts, arena.g_lam_starts, arena.g_obs_starts,
            **groups,
            **{name: tuple(_Rows(key, rows) for key, rows in getattr(arena, name))
               for name in ("gauss_interior", "ef_interior")},
            **{name: tuple(_Rows(key, starts[rows]) for key, rows in getattr(arena, name))
               for name in ("interior_slot_groups", "support_slot_groups", "delta_slot_groups")},
            gaussian_entropy_rows=arena.gaussian_entropy_rows,
            exterior_slots=np.array([e.slot1 for e in arena.edges.values() if not e.interior]),
            data_indices=np.array(tuple(arena.data_slots.values())),
        )
        arrays, structure = jax.tree.flatten(view)
        arrays = [np.asarray(a) for a in arrays]
        slices = []
        offset = 0
        for array in arrays:
            slices.append((offset, offset + array.size, array.shape))
            offset += array.size
        addresses = np.concatenate([a.ravel() for a in arrays]).astype(np.int64)
        if addresses.max(initial=0) <= np.iinfo(np.int32).max:
            addresses = addresses.astype(np.int32)
        return cls(TableLayout(structure, tuple(slices), arena.semiring), jax.device_put(addresses))

    def unpack(self):
        arrays = [self.addresses[start:stop].reshape(shape)
                  for start, stop, shape in self.layout.slices]
        return jax.tree.unflatten(self.layout.structure, arrays)
