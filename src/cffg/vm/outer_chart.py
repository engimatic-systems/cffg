"""Gauge-reduced coordinates and structural charts for outer inference."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cffg.kernels import efrules
from cffg.compiler.compiled import NEG, Arena
from cffg.vm.outer_structure import OuterStructure

class OuterArrays(NamedTuple):
    messages: jax.Array
    g_eta: jax.Array
    g_lam: jax.Array
    ef_eta: jax.Array


@dataclass(frozen=True)
class _CategoricalBlock:
    segment: np.ndarray
    support: np.ndarray
    reference: int
    coordinates: np.ndarray


@dataclass(frozen=True)
class _VectorBlock:
    field: str
    indices: np.ndarray
    forward: np.ndarray
    inverse: np.ndarray
    aliases: np.ndarray | None = None


@dataclass(frozen=True)
class _PrecisionBlock:
    indices: np.ndarray
    lower: np.ndarray
    whitening: np.ndarray


@dataclass(frozen=True)
class OuterChart:
    """One exact-support, gauge-reduced, dimensionless message chart."""

    base: OuterArrays
    categorical: tuple[_CategoricalBlock, ...]
    vectors: tuple[_VectorBlock, ...]
    precisions: tuple[_PrecisionBlock, ...]
    block_slices: tuple[tuple[int, int], ...]
    proper_reference: bool
    ef_shape: tuple[int, ...]
    coordinate_capacity: int | None = None

    @property
    def active(self):
        return self.program.tables.active

    @property
    def face(self):
        return self.program.tables.face

    @property
    def size(self) -> int:
        if self.coordinate_capacity is not None:
            return self.coordinate_capacity
        return self.block_slices[-1][1] if self.block_slices else 0

    @property
    def active_size(self):
        return self.block_slices[-1][1] if self.block_slices else 0

    @cached_property
    def program(self):
        from cffg.vm.outer_coordinates import coordinate_program
        return coordinate_program(self)

    @cached_property
    def metrics(self):
        return self.program.metrics(self)

    def pack(self, arrays: OuterArrays, metrics=None) -> jax.Array:
        return self.program.tables.pack(arrays, self.metrics if metrics is None else metrics)

    def unpack(self, coordinates, base=None, metrics=None) -> OuterArrays:
        return self.program.tables.unpack(coordinates, self.base if base is None else base,
                                   self.metrics if metrics is None else metrics)


    @cached_property
    def _reference_support(self):
        indices = (np.concatenate([block.segment for block in self.categorical])
                   if self.categorical else np.empty(0, np.intp))
        return indices, np.asarray(self.base.messages)[indices] != NEG

    def support_changed(self, messages: jax.Array) -> bool:
        indices, reference = self._reference_support
        return not np.array_equal(np.asarray(messages)[indices] != NEG, reference)

    def residual_scale(self, residual: jax.Array) -> jax.Array:
        host = np.asarray(residual)
        eps_root = np.sqrt(np.finfo(host.dtype).eps)
        scale = np.ones_like(host)
        for start, stop in self.block_slices:
            block = host[start:stop]
            rms = float(np.sqrt(np.mean(np.square(block)))) if block.size else 0.0
            scale[start:stop] = max(rms, eps_root)
        return jnp.asarray(scale)


def _linear_map(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return matrix, np.linalg.inv(matrix)


def _unit_scaled(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rms = float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0
    unit = max(rms, 1.0)
    eye = np.eye(values.size, dtype=values.dtype)
    return eye / unit, eye * unit


def _gaussian_blocks(arena, g_lam, dtype, eliminated):
    """Compute the current edge metrics in equal-dimension LAPACK batches."""
    groups = {}
    for edge in arena.edges.values():
        if edge.dim:
            groups.setdefault(edge.dim, []).append(edge)

    blocks = []
    proper = True
    for dim, edges in groups.items():
        slots = np.array([(edge.slot0, edge.slot1) for edge in edges])
        eta_indices = arena.g_eta_indices(slots, dim)
        lam_indices = arena.g_lam_indices(slots, dim)
        aggregate = g_lam[lam_indices[:, 0]] + g_lam[lam_indices[:, 1]]
        aggregate = 0.5 * (aggregate + aggregate.swapaxes(-1, -2))
        scale = np.linalg.norm(aggregate, ord=2, axis=(-2, -1))
        rank_floor = np.finfo(dtype).eps * dim * scale
        admitted = np.linalg.eigvalsh(aggregate)[:, 0] > rank_floor
        proper = proper and bool(admitted.all())

        # An improper edge keeps its identity chart even when both slots are eliminated.
        identity = np.eye(dim, dtype=dtype)
        aggregate[~admitted] = identity
        whitening = np.linalg.cholesky(aggregate)
        forward, inverse = _linear_map(np.linalg.inv(whitening))
        lower = np.argwhere(np.tril(np.ones((dim, dim), dtype=bool)))
        for i, edge in enumerate(edges):
            eta_forward, eta_inverse, metric = (
                (forward[i], inverse[i], whitening[i]) if admitted[i] else (identity,) * 3
            )
            for side, slot in enumerate(slots[i]):
                if slot in eliminated:
                    continue
                vector = _VectorBlock("g_eta", eta_indices[i, side], eta_forward, eta_inverse)
                precision = _PrecisionBlock(lam_indices[i, side], lower, metric)
                blocks.append((edge.name, side, vector, precision))
    return blocks, proper


def build_outer_chart(
    arena: Arena | OuterStructure,
    arrays: OuterArrays,
    eliminated: dict[str, frozenset[int]] | None = None,
) -> OuterChart:
    """Build the exact active chart and fixed continuous reference metrics."""
    eliminated = eliminated or {}
    discrete_eliminated = eliminated.get("messages", frozenset())
    gaussian_eliminated = eliminated.get("gaussian", frozenset())
    ef_eliminated = eliminated.get("ef", frozenset())
    messages = np.asarray(arrays.messages)
    dtype = messages.dtype
    categorical: list[_CategoricalBlock] = []
    vectors: list[_VectorBlock] = []
    precisions: list[_PrecisionBlock] = []
    proper = True

    parameter_aliases: dict[int, np.ndarray] = {}
    duplicate_slots: set[int] = set()
    for plan in arena.dirichlet_ties:
        # The prior is fixed. Only one vector of pooled counts can move.
        duplicate_slots.update(map(int, plan.prior_scatter))
        duplicate_slots.update(map(int, plan.count_scatter[1:]))
        parameter_aliases[int(plan.count_scatter[0])] = arena.message_indices(
            plan.count_scatter, plan.cardinality
        )
    for plan in arena.goal_parameter_plans:
        for slots in (plan.prior_scatter, plan.count_scatter):
            if len(slots) > 1:
                parameter_aliases[int(slots[0])] = arena.message_indices(
                    slots, plan.cardinality
                )
                duplicate_slots.update(int(slot) for slot in slots[1:])

    for edge in sorted(arena.edges.values(), key=lambda item: item.name):
        if not edge.dim and not edge.ef and not edge.param_shape:
            for slot in (edge.slot0, edge.slot1):
                if slot in discrete_eliminated:
                    continue
                indices = arena.message_indices(slot, edge.card)
                support = indices[messages[indices] != NEG]
                if not support.size:
                    proper = False
                    continue
                block = _CategoricalBlock(
                    segment=indices,
                    support=support,
                    reference=int(support[0]),
                    coordinates=support[1:],
                )
                categorical.append(block)
        elif edge.param_shape:
            width = int(np.prod(edge.param_shape))
            for slot in (edge.slot0, edge.slot1):
                if slot in discrete_eliminated or slot in duplicate_slots:
                    continue
                indices = arena.message_indices(slot, width)
                forward, inverse = _unit_scaled(messages[indices])
                vectors.append(
                    _VectorBlock(
                        "messages", indices, forward, inverse, parameter_aliases.get(slot)
                    )
                )

    gaussian_blocks, gaussian_proper = _gaussian_blocks(
        arena, np.asarray(arrays.g_lam), dtype, gaussian_eliminated,
    )
    for _, _, vector, precision in sorted(gaussian_blocks):
        vectors.append(vector)
        precisions.append(precision)
    proper = proper and gaussian_proper

    ef_eta = np.asarray(arrays.ef_eta)
    for edge in sorted(arena.edges.values(), key=lambda item: item.name):
        if not edge.ef:
            continue
        family = efrules.JFAMILIES[edge.ef]
        aggregate = ef_eta[edge.slot0] + ef_eta[edge.slot1]
        active = np.arange(aggregate.size, dtype=np.int64)
        if bool(np.asarray(family.is_proper(jnp.asarray(aggregate)))):
            fisher = np.asarray(
                jax.jacfwd(family.mean_stats)(jnp.asarray(aggregate))
            )
            fisher = 0.5 * (fisher + fisher.T)
            scale = max(float(np.linalg.norm(fisher, ord=2)), 1.0)
            rank_floor = np.finfo(dtype).eps * aggregate.size * scale
            if np.linalg.eigvalsh(fisher).min(initial=np.inf) > rank_floor:
                metric = np.linalg.cholesky(fisher).T
            else:
                metric = np.eye(aggregate.size, dtype=dtype)
                proper = False
        else:
            metric = np.eye(aggregate.size, dtype=dtype)
            proper = False
        forward, inverse = _linear_map(metric)
        for slot in (edge.slot0, edge.slot1):
            if slot in ef_eliminated:
                continue
            indices = slot * ef_eta.shape[1] + active
            vectors.append(
                _VectorBlock("ef_eta", indices, forward, inverse)
            )

    flat_arrays = OuterArrays(
        arrays.messages,
        arrays.g_eta,
        arrays.g_lam,
        arrays.ef_eta.reshape(-1),
    )
    ordered_widths = [
        *(block.coordinates.size for block in categorical),
        *(block.indices.size for block in vectors),
        *(block.lower.shape[0] for block in precisions),
    ]
    ordered_slices: list[tuple[int, int]] = []
    offset = 0
    for width in ordered_widths:
        if width:
            ordered_slices.append((offset, offset + width))
            offset += width
    from cffg.compiler.capacity import bucket

    capacity = None
    if arena.reservation is not None:
        # Any support face and every projection of these banks fits this
        # chart, including a cycle which brings forest messages back into it.
        available = sum(array.size for array in flat_arrays)
        limit = arena.reservation.outer_coordinates
        capacity = bucket(offset, available if limit is None else limit)
    return OuterChart(
        flat_arrays,
        tuple(categorical),
        tuple(vectors),
        tuple(precisions),
        tuple(ordered_slices),
        proper,
        tuple(arrays.ef_eta.shape),
        capacity,
    )


def chart_arrays(
    chart: OuterChart,
    coordinates: jax.Array,
    base: OuterArrays | None = None,
    metrics=None,
) -> OuterArrays:
    arrays = chart.unpack(coordinates, base, metrics)
    return arrays._replace(ef_eta=arrays.ef_eta.reshape(chart.ef_shape))


def chart_coordinates(chart: OuterChart, arrays: OuterArrays, metrics=None) -> jax.Array:
    return chart.pack(arrays._replace(ef_eta=arrays.ef_eta.reshape(-1)), metrics)


def outer_chart_signature(chart: OuterChart) -> tuple:
    """Exact cache identity for a chart's support, dtype, and metrics."""
    def array_key(value: np.ndarray) -> tuple:
        return value.dtype.str, value.shape, value.tobytes()

    return (
        np.asarray(chart.base.messages).dtype.str,
        tuple(
            (
                array_key(block.segment),
                array_key(block.support),
                block.reference,
                array_key(block.coordinates),
            )
            for block in chart.categorical
        ),
        tuple(
            (
                block.field,
                array_key(block.indices),
                array_key(block.forward),
                array_key(block.inverse),
                None if block.aliases is None else array_key(block.aliases),
            )
            for block in chart.vectors
        ),
        tuple(
            (
                array_key(block.indices),
                array_key(block.lower),
                array_key(block.whitening),
            )
            for block in chart.precisions
        ),
        chart.ef_shape,
    )
