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

from cffg.compiler import compiled
from cffg.vm.execution.failures import FailureIndex
from cffg.kernels.runtime import KernelIdentity


def _runtime_record(cls, operands, reserved=False):
    # These private views inherit properties such as observed_dim and
    # param_size. Host publication freezes arrays and is unnecessary here.
    view = type(
        "Runtime" + cls.__name__,
        (cls,),
        {"__post_init__": lambda self: None, "reserved": reserved},
    )
    names = tuple(f.name for f in fields(cls))
    jax.tree_util.register_dataclass(
        view,
        data_fields=operands,
        meta_fields=tuple(n for n in names if n not in operands),
    )
    return view


_GROUP_TYPES = {
    (cls, reserved): _runtime_record(cls, operands.split(), reserved)
    for reserved in (False, True)
    for cls, operands in (
        (compiled.GroupPlan, "members gather scatter gather_both"),
        (compiled.GaussianTapRole, "rows indices"),
        (compiled.GaussGroupPlan, "members gather scatter obs_rows taps s_gather s_scatter"),
        (compiled.EfGroupPlan, "members gather scatter obs_rows"),
        (
            compiled.DirichletGroupPlan,
            "members priors prior_rows gather_both scatter prior_scatter count_scatter",
        ),
        (compiled.ConstraintPlan, "members gather scatter"),
        (compiled.MixGroupPlan, "members g_gather g_scatter s_gather s_scatter obs_rows"),
        (
            compiled.RecurrencePlan,
            "members d_gather_both d_scatter drive_gather_both drive_scatter "
            "component_ids children owner_indices parameter_rows",
        ),
        (
            compiled.PrecGroupPlan,
            "members x_gather_both tau_gather_both x_scatter tau_scatter",
        ),
        (
            compiled.HybridGfePlan,
            "members goal_members g_gather g_scatter s_gather s_scatter",
        ),
        (compiled.GfeTmPlan, "members gather scatter"),
        (
            compiled.GfePlan,
            "members gather_z scatter_z scatter_x gather_w scatter_w goal_members goal_priors "
            "goal_prior_scatter goal_count_scatter",
        ),
        (compiled.Mu3Plan, "rows members"),
        (compiled.GoalParameterPlan, "group_rows prior_scatter count_scatter"),
        (compiled.ParameterPool, "group_rows prior_scatter count_scatter"),
    )
}


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("rows", "active"),
    meta_fields=("name",),
)
@dataclass(frozen=True)
class _Rows:
    name: int | str
    rows: object
    active: object = None

    def __iter__(self):
        return iter((self.name, self.rows))


# Logical discrete slot numbers are resolved once. A sweep only adds the
# static within-segment offset when indexing the flat message buffer.
_MESSAGE_SLOTS = {
    compiled.GroupPlan: ("gather", "scatter", "gather_both"),
    compiled.DirichletGroupPlan: (
        "gather_both",
        "scatter",
        "prior_scatter",
        "count_scatter",
    ),
    compiled.ConstraintPlan: ("gather", "scatter"),
    compiled.GaussGroupPlan: ("s_gather", "s_scatter"),
    compiled.MixGroupPlan: ("s_gather", "s_scatter"),
    compiled.HybridGfePlan: ("s_gather", "s_scatter"),
    compiled.GfePlan: (
        "gather_z",
        "scatter_z",
        "scatter_x",
        "gather_w",
        "scatter_w",
        "goal_prior_scatter",
        "goal_count_scatter",
    ),
    compiled.GfeTmPlan: ("gather", "scatter"),
    compiled.RecurrencePlan: ("d_gather_both", "d_scatter"),
    compiled.GoalParameterPlan: ("prior_scatter", "count_scatter"),
    compiled.ParameterPool: ("prior_scatter", "count_scatter"),
}


def _extend(array, capacity, fill=None, axis=0):
    """Padded reads repeat the final valid row. Padded writes use discard addresses."""
    array = np.asarray(array)
    missing = capacity - array.shape[axis]
    if not missing:
        return array
    shape = list(array.shape)
    shape[axis] = missing
    tail = (
        np.repeat(np.take(array, [-1], axis=axis), missing, axis=axis)
        if fill is None
        else np.full(shape, fill, dtype=array.dtype)
    )
    return np.concatenate((array, tail), axis=axis)


def _group_view(plan, failures, starts, arena, capacity=None):
    values = vars(plan).copy()
    for key in _MESSAGE_SLOTS.get(type(plan), ()):
        if values[key] is not None:
            values[key] = starts[np.asarray(values[key])]
    for key in ("members", "priors", "goal_members", "goal_priors"):
        if key in values:
            values[key] = failures.ranks(values[key])
    for key in (
        "param_blobs",
        "goal_param_edges",
        "goal_prior_blobs",
        "goal_tie_groups",
        "parameter_edges",
        "param_blob",
        "prior_blob",
    ):
        if key in values:
            values[key] = ()
    if values.get("kernel") is not None:
        values["kernel"] = KernelIdentity(values["kernel"])
    if "taps" in values:
        values["taps"] = tuple(
            _group_view(tap, failures, starts, arena, capacity)
            for tap in values["taps"]
        )
    if "group_rows" in values:
        if arena.reservation is None:
            values["group_rows"] = tuple(
                _Rows(name, np.array(rows)) for name, rows in values["group_rows"]
            )
        else:
            from cffg.compiler.capacity import bucket

            spec = arena.reservation
            parts = []
            for name, rows in values["group_rows"]:
                size = bucket(len(rows), spec.group_rows.get(name))
                parts.append(
                    _Rows(name, _extend(rows, size), np.arange(size) < len(rows))
                )
            values["group_rows"] = tuple(parts)
            size = bucket(len(values["count_scatter"]))
            for name in ("count_scatter", "prior_scatter"):
                values[name] = _extend(values[name], size, arena.n_message_values)
    if capacity is not None:
        # Each bank has an out-of-bounds discard destination. Combined
        # count read/write tables repeat their last valid contributor.
        discard = dict.fromkeys(
            _MESSAGE_SLOTS.get(type(plan), ()), arena.n_message_values
        )
        discard.update(
            g_scatter=arena.n_gslots,
            x_scatter=arena.n_gslots,
            drive_scatter=arena.n_gslots,
            tau_scatter=arena.n_efslots,
        )
        if isinstance(plan, compiled.GaussGroupPlan):
            discard["scatter"] = arena.n_gslots
        if isinstance(plan, compiled.EfGroupPlan):
            discard["scatter"] = arena.n_efslots
        for key in (
            "gather",
            "scatter",
            "gather_both",
            "obs_rows",
            "members",
            "priors",
            "prior_rows",
            "goal_members",
            "goal_priors",
            "g_gather",
            "g_scatter",
            "s_gather",
            "s_scatter",
            "d_gather_both",
            "drive_gather_both",
            "d_scatter",
            "drive_scatter",
            "component_ids",
            "x_gather_both",
            "tau_gather_both",
            "x_scatter",
            "tau_scatter",
            "gather_z",
            "scatter_z",
            "scatter_x",
            "gather_w",
            "scatter_w",
            "prior_scatter",
            "count_scatter",
            "goal_count_scatter",
            "goal_prior_scatter",
            "rows",
            "indices",
        ):
            if key not in values or values[key] is None or not len(values[key]):
                continue
            fill = None
            if key in ("members", "priors", "goal_members", "goal_priors"):
                fill = -1
            elif "scatter" in key and key not in (
                "prior_scatter",
                "count_scatter",
                "goal_count_scatter",
            ):
                fill = discard[key]
            values[key] = _extend(values[key], capacity, fill)
        if values.get("parameter_rows") is not None:
            values["parameter_rows"] = _extend(
                values["parameter_rows"], capacity, axis=1
            )
    return _GROUP_TYPES[type(plan), capacity is not None](**values)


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
    dirichlet_ties: tuple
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
    gfe_latent_widths: tuple
    exterior_slots: object
    data_indices: object

    @property
    def unique_message_writes(self):
        return bool(self.groups) and not self.groups[0].reserved

    def message_indices(self, slots, card):
        return slots[..., None] + jnp.arange(card, dtype=self.message_starts.dtype)

    def g_eta_indices(self, slots, dim):
        return self.g_eta_starts[slots][..., None] + jnp.arange(dim, dtype=self.g_eta_starts.dtype)

    def g_lam_indices(self, slots, dim):
        return self.g_lam_starts[slots][..., None, None] + jnp.arange(
            dim * dim, dtype=self.g_lam_starts.dtype
        ).reshape(dim, dim)

    def g_obs_indices(self, rows, dim):
        return self.g_obs_starts[rows][..., None] + jnp.asarray(compiled.observation_offsets(dim), self.g_obs_starts.dtype)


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
        spec = arena.reservation

        def rows(name, values, *, flat=False):
            from cffg.compiler.capacity import bucket

            values = starts[values] if flat else np.asarray(values)
            if spec is None:
                return _Rows(name, values)
            capacity = (
                bucket(len(values), spec.entropy_pairs)
                if spec.entropy_pairs is not None
                else max(4, 1 << (len(values) - 1).bit_length())
            )
            active = np.arange(capacity) < len(values)
            return _Rows(name, _extend(values, capacity), active)

        def group_view(group):
            cap = (
                spec.rows(group)
                if spec is not None
                and hasattr(group, "members")
                and not isinstance(group, (compiled.Mu3Plan, compiled.ConstraintPlan))
                else None
            )
            return _group_view(group, failures, starts, arena, cap)

        def plans(key):
            if spec is not None and key in ("groups", "gfe_groups"):
                return getattr(arena.reserved_layout, key)
            return getattr(arena, key)

        def discrete_pairs(name):
            pairs = getattr(arena, name)
            if spec is None:
                return tuple(rows(card, pair, flat=True) for card, pair in pairs)
            domains = {}
            for card, pair in pairs:
                domains.setdefault(spec.domain(card), []).append(pair)
            return tuple(
                rows(card, np.concatenate(parts), flat=True)
                for card, parts in sorted(domains.items())
            )

        def addresses(slots):
            values = np.asarray(slots, dtype=np.int32)
            return values if spec is None else _extend(values, arena.n_slots, -1)

        groups = {
            key: tuple(group_view(group) for group in plans(key))
            for key in (
                "groups",
                "dirichlet_groups",
                "dirichlet_ties",
                "constraint_groups",
                "gauss_groups",
                "mix_groups",
                "recurrence_groups",
                "prec_groups",
                "ef_groups",
                "gfe_groups",
                "goal_parameter_plans",
                "mu3_groups",
                "gfe_tm_groups",
                "hybrid_gfe_groups",
            )
        }
        view = RuntimeArena(
            arena.semiring,
            arena.message_starts,
            arena.g_eta_starts,
            arena.g_lam_starts,
            arena.g_obs_starts,
            **groups,
            **{
                name: tuple(rows(key, pairs) for key, pairs in getattr(arena, name))
                for name in ("gauss_interior", "ef_interior")
            },
            **{
                name: discrete_pairs(name)
                for name in (
                    "interior_slot_groups",
                    "support_slot_groups",
                    "delta_slot_groups",
                )
            },
            exterior_slots=addresses(
                [
                    e.slot1
                    for e in arena.edges.values()
                    if not e.interior and not (e.dim or e.ef)
                ]
            ),
            data_indices=addresses(tuple(arena.data_slots.values())),
            gfe_latent_widths=tuple(
                _extend(arena.reserved_layout.latent_widths[g.name], spec.rows(g))
                if spec is not None and g.name in arena.reserved_layout.latent_widths
                else None
                for g in plans("gfe_groups")
            ),
            gaussian_entropy_rows=tuple(
                v
                if v is None or spec is None
                else _extend(v, rows(dim, pairs).rows.shape[0])
                for v, (dim, pairs) in zip(
                    arena.gaussian_entropy_rows, arena.gauss_interior, strict=True
                )
            ),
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
        return cls(
            TableLayout(structure, tuple(slices), arena.semiring),
            jax.device_put(addresses),
        )

    def unpack(self):
        arrays = [
            self.addresses[start:stop].reshape(shape)
            for start, stop, shape in self.layout.slices
        ]
        return jax.tree.unflatten(self.layout.structure, arrays)
