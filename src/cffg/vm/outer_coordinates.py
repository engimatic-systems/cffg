"""Compiled chart conversion with immutable layout and dynamic reference metrics."""

from dataclasses import dataclass, field as static_field
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


from cffg.compiler.capacity import bucket


class ChartMetrics(NamedTuple):
    forward: tuple[jax.Array | np.ndarray, ...]
    inverse: tuple[jax.Array | np.ndarray, ...]
    whitening: tuple[jax.Array | np.ndarray, ...]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CoordinateTables:
    coordinates: object
    references: object
    support: object
    face: object
    active: object
    vectors: tuple
    precisions: tuple
    vector_fields: tuple = static_field(metadata={"static": True})
    size: int = static_field(metadata={"static": True})
    dtype: str = static_field(metadata={"static": True})
    ef_shape: tuple = static_field(metadata={"static": True})

    @property
    def active_size(self):
        """Live gauge-reduced dimension, possibly different per vmapped member."""
        return self.size if self.active is None else self.active.sum()

    def pack(self, arrays, metrics):
        return _pack(self, arrays, metrics)

    def unpack(self, coordinates, base, metrics):
        return _unpack(self, coordinates, base, metrics)


class CoordinateProgram(NamedTuple):
    tables: CoordinateTables
    vector_groups: tuple[tuple[int, ...], ...]
    precision_groups: tuple[tuple[int, ...], ...]

    def metrics(self, chart):
        def stack(blocks, kind, groups, layout):
            values = []
            for group, table in zip(groups, layout, strict=True):
                indices = (*group, *((group[-1],) * (len(table[0]) - len(group))))
                values.append(np.stack([getattr(blocks[i], kind) for i in indices]))
            return tuple(values)

        return ChartMetrics(
            stack(chart.vectors, "forward", self.vector_groups, self.tables.vectors),
            stack(chart.vectors, "inverse", self.vector_groups, self.tables.vectors),
            stack(chart.precisions, "whitening", self.precision_groups, self.tables.precisions),
        )


def _key(array):
    return array.dtype.str, array.shape, array.tobytes()


def structural_signature(chart):
    """Layout identity; numerical metrics are passed afresh for each solve."""
    return (
        tuple((value.dtype.str, value.shape) for value in chart.base),
        tuple((_key(block.segment), _key(block.support), block.reference, _key(block.coordinates))
              for block in chart.categorical),
        tuple((block.field, _key(block.indices), block.forward.dtype.str, block.forward.shape,
               block.inverse.dtype.str, block.inverse.shape,
               None if block.aliases is None else _key(block.aliases)) for block in chart.vectors),
        tuple((_key(block.indices), _key(block.lower), block.whitening.dtype.str, block.whitening.shape)
              for block in chart.precisions),
        chart.ef_shape, chart.coordinate_capacity,
    )


def coordinate_program(chart):
    return _program(structural_signature(chart))


def _array(key):
    dtype, shape, values = key
    return np.frombuffer(values, dtype=dtype).reshape(shape)


@lru_cache(maxsize=8)
def _program(signature):
    base, categorical, vectors, precisions, ef_shape, capacity = signature
    fields = dict(zip(("messages", "g_eta", "g_lam", "ef_eta"), base, strict=True))
    active_dtypes = ([base[0][0]] if any(_array(block[3]).size for block in categorical) else [])
    active_dtypes.extend(dtype for field, _, dtype, *_ in vectors)
    active_dtypes.extend(fields[field][0] for field, *_ in vectors)
    active_dtypes.extend(dtype for _, _, dtype, *_ in precisions)
    if precisions:
        active_dtypes.append(base[2][0])
    offset = 0
    categorical_coordinates, references, support = [], [], []
    for _, active, reference, indices in categorical:
        indices = _array(indices)
        categorical_coordinates.extend(indices)
        references.extend([reference] * len(indices))
        support.extend(_array(active))
        offset += len(indices)
    vector_groups, vector_layout = {}, {}
    for member, (field, indices, *_metrics, aliases) in enumerate(vectors):
        indices = _array(indices)
        width = len(indices)
        group = field, width
        vector_groups.setdefault(group, []).append(member)
        targets = indices if aliases is None else _array(aliases).reshape(-1)
        vector_layout.setdefault(group, []).append((indices, np.arange(offset, offset + width), targets))
        offset += width
    precision_groups, precision_layout = {}, {}
    for member, (indices, lower, *_metric) in enumerate(precisions):
        indices, lower = _array(indices), _array(lower)
        dimension = len(indices)
        width = len(lower)
        group = dimension, tuple(map(tuple, lower))
        precision_groups.setdefault(group, []).append(member)
        precision_layout.setdefault(group, []).append((indices, lower, np.arange(offset, offset + width)))
        offset += width
    size = offset
    categorical_coordinates = np.asarray(categorical_coordinates, dtype=np.int64)
    references = np.asarray(references, dtype=np.int64)
    support = np.asarray(support, dtype=np.int64)
    grouped_vectors = []
    for (field, width), rows in vector_layout.items():
        indices, coordinates, targets = zip(*rows, strict=True)
        sources = np.concatenate([member * width + np.tile(np.arange(width), len(target) // width)
                                  for member, target in enumerate(targets)])
        grouped_vectors.append((field, np.stack(indices), np.stack(coordinates), np.concatenate(targets), sources))
    grouped_precisions = []
    for rows in precision_layout.values():
        indices, lower, coordinates = zip(*rows, strict=True)
        grouped_precisions.append((np.stack(indices), lower[0][:, 0], lower[0][:, 1], np.stack(coordinates)))

    dtype = np.result_type(*active_dtypes) if active_dtypes else np.dtype(base[0][0])
    face = np.concatenate([_array(block[0]) for block in categorical]) if categorical else np.empty(0, np.int32)
    active = None
    if capacity is not None:
        def pad_rows(array, count, fill=None):
            amount = count - len(array)
            if not amount:
                return array
            shape = (amount, *array.shape[1:])
            tail = np.broadcast_to(array[-1], shape) if fill is None else np.full(shape, fill, array.dtype)
            return np.concatenate((array, tail))

        active = np.arange(capacity) < size
        size = capacity
        end = base[0][1][0]
        cat_capacity = min(capacity, end) if len(categorical_coordinates) else 0
        categorical_coordinates = pad_rows(categorical_coordinates, cat_capacity, end)
        references = pad_rows(references, cat_capacity, end)
        support = pad_rows(support, end, end)
        face = pad_rows(face, end, end)
        padded_vectors = []
        for field, indices, coords, targets, sources in grouped_vectors:
            count = bucket(len(indices))
            padded_vectors.append((field, pad_rows(indices, count), pad_rows(coords, count, capacity),
                                   pad_rows(targets, bucket(len(targets)), int(np.prod(fields[field][1]))),
                                   pad_rows(sources, bucket(len(sources)))))
        grouped_vectors = padded_vectors
        grouped_precisions = [(pad_rows(indices, bucket(len(indices)), base[2][1][0]), rows, cols,
                               pad_rows(coords, bucket(len(coords)), capacity))
                              for indices, rows, cols, coords in grouped_precisions]
    tables = CoordinateTables(categorical_coordinates, references, support, face, active,
                              tuple(row[1:] for row in grouped_vectors), tuple(grouped_precisions),
                              tuple(row[0] for row in grouped_vectors), size, dtype.str, ef_shape)
    return CoordinateProgram(tables, tuple(tuple(group) for group in vector_groups.values()),
                             tuple(tuple(group) for group in precision_groups.values()))


@jax.jit
def _pack(tables, arrays, metrics):
    dtype = np.dtype(tables.dtype)
    coordinates = jnp.zeros(tables.size, dtype=dtype)
    categorical_width = tables.coordinates.size
    if categorical_width:
        coordinates = coordinates.at[:categorical_width].set(
            arrays.messages[tables.coordinates] - arrays.messages[tables.references])
    for field, (indices, targets, _, _), forward in zip(tables.vector_fields, tables.vectors, metrics.forward, strict=True):
        values = getattr(arrays, field)[indices]
        coordinates = coordinates.at[targets].set(jnp.einsum("bij,bj->bi", forward, values))
    for (indices, rows, cols, targets), whitening in zip(tables.precisions, metrics.whitening, strict=True):
        matrix = arrays.g_lam[indices]
        reduced = jnp.linalg.solve(whitening, jnp.linalg.solve(whitening, matrix).swapaxes(-1, -2)).swapaxes(-1, -2)
        coordinates = coordinates.at[targets].set(reduced[:, rows, cols])
    return coordinates


@jax.jit
def _unpack(tables, coordinates, arrays, metrics):
    messages = arrays.messages.at[tables.support].set(0.)
    categorical_width = tables.coordinates.size
    if categorical_width:
        messages = messages.at[tables.coordinates].set(coordinates[:categorical_width])
    fields = {"messages": messages, "g_eta": arrays.g_eta, "ef_eta": arrays.ef_eta}
    for field, (_, source, targets, aliases), inverse in zip(tables.vector_fields, tables.vectors, metrics.inverse, strict=True):
        values = jnp.einsum("bij,bj->bi", inverse, coordinates[source]).reshape(-1)
        fields[field] = fields[field].at[targets].set(values[aliases])
    precision = arrays.g_lam
    for (indices, rows, cols, source), whitening in zip(tables.precisions, metrics.whitening, strict=True):
        reduced = jnp.zeros(indices.shape, dtype=precision.dtype)
        reduced = reduced.at[:, rows, cols].set(coordinates[source])
        reduced = reduced.at[:, cols, rows].set(coordinates[source])
        matrix = whitening @ reduced @ whitening.swapaxes(-1, -2)
        precision = precision.at[indices.reshape(-1)].set(matrix.reshape(-1))
    return type(arrays)(fields["messages"], fields["g_eta"], precision, fields["ef_eta"])
