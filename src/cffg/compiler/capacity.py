"""Compile-time headroom for message banks, group rows and schedule operands."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from operator import index

import numpy as np

from cffg.kernels._immutable import ImmutableRecord


def _count(value):
    if isinstance(value, bool) or index(value) < 0:
        raise ValueError("capacity must be a nonnegative integer")
    return index(value)


def bucket(used, limit=None):
    """Smallest geometric bucket that fits the active extent."""
    if limit is not None:
        if limit < used:
            raise ValueError(
                f"reserved capacity {limit} is smaller than {used} active entries"
            )
        return limit
    return 0 if not used else max(4, 1 << (int(used) - 1).bit_length())


@dataclass(frozen=True)
class CapacitySpec(ImmutableRecord):
    """Explicit limits override geometric buckets in the corresponding bank."""

    message_slots: int | None = None
    message_values: int | None = None
    gaussian_slots: int | None = None
    gaussian_eta_values: int | None = None
    gaussian_precision_values: int | None = None
    observation_rows: int | None = None
    observation_values: int | None = None
    ef_slots: int | None = None
    ef_observations: int | None = None
    group_rows: Mapping[str, int] = field(default_factory=dict)
    entropy_pairs: int | None = None
    stage_rows: int | None = None
    stages: int | None = None
    outer_coordinates: int | None = None
    domain_buckets: bool = True

    def __post_init__(self):
        super().__post_init__()
        for name, value in vars(self).items():
            if name == "domain_buckets":
                continue
            if value is not None:
                if name == "group_rows":
                    for rows in value.values():
                        _count(rows)
                else:
                    _count(value)

    def domain(self, cardinality):
        if self.domain_buckets and cardinality <= 16:
            return 1 << (cardinality - 1).bit_length()
        return cardinality

    def rows(self, group):
        return self.row_capacity(group.name, len(group.members))

    def row_capacity(self, name, count):
        """Capacity from a group count, including before materialization."""
        limit = self.group_rows.get(name)
        if limit is not None:
            return bucket(count, limit)
        # Group limits are 3, 7, 15, ... . A new power-of-two batch has
        # headroom, and every subsequent edit up to the limit stays in it.
        return max(3, (1 << count.bit_length()) - 1)


def reservation(reserve):
    if reserve is False:
        return None
    if reserve is True:
        reserve = CapacitySpec()
    if not isinstance(reserve, CapacitySpec):
        raise TypeError("reserve must be a bool or CapacitySpec")
    return reserve


def reserve_arena(arena, reserve):
    reserve = reservation(reserve)
    if reserve is None:
        return arena

    def offsets(starts, slots, values):
        starts = np.asarray(starts)
        count = bucket(len(starts) - 1, slots)
        capacity = bucket(int(starts[-1]), values)
        result = np.full(count + 1, capacity, dtype=starts.dtype)
        result[: len(starts)] = starts
        result[-1] = capacity
        return result

    # Active segment bases retain their original addresses. The final entry
    # also supplies a discard address for inactive writes.
    widths = np.diff(np.asarray(arena.message_starts))
    for edge in arena.edges.values():
        if not (edge.dim or edge.ef or edge.param_shape):
            widths[[edge.slot0, edge.slot1]] = reserve.domain(edge.card)
    messages = offsets(
        np.r_[0, np.cumsum(widths)], reserve.message_slots, reserve.message_values
    )
    eta = offsets(
        arena.g_eta_starts, reserve.gaussian_slots, reserve.gaussian_eta_values
    )
    precision = offsets(
        arena.g_lam_starts, reserve.gaussian_slots, reserve.gaussian_precision_values
    )
    observations = offsets(
        arena.g_obs_starts, reserve.observation_rows, reserve.observation_values
    )
    arena = replace(
        arena,
        reservation=reserve,
        message_starts=messages,
        n_slots=len(messages) - 1,
        g_eta_starts=eta,
        g_lam_starts=precision,
        n_gslots=len(eta) - 1,
        g_obs_starts=observations,
        n_obs_rows=len(observations) - 1,
        n_efslots=bucket(arena.n_efslots, reserve.ef_slots),
        n_ef_obs=bucket(arena.n_ef_obs, reserve.ef_observations),
    )
    from cffg.compiler.reserved_layout import validate_reserved_shapes

    validate_reserved_shapes(arena)
    return arena
