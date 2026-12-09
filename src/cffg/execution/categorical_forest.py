"""Run an observed categorical forest with shape-keyed JAX executables."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from cffg import efrules
from cffg.compiled import NEG
from cffg.execution.categorical_program import (
    _logsum,
    capacity,
    checked_execute,
    sentinel_margin,
    factor_tables,
    sparse_stage_arrays,
)
from cffg.failure_facts import FailurePhase, first_failure, in_phase
from cffg.schedule import BatchStage


def _rows(arrays, owners, count):
    owners = np.asarray(owners, dtype=np.int32)
    size = capacity(len(owners))
    mask = np.arange(size) < len(owners)
    represented = np.arange(capacity(count)) < count
    return tuple(
        map(
            jax.device_put,
            (
                *[
                    np.pad(np.asarray(a), [(0, size - len(a))] + [(0, 0)] * (np.ndim(a) - 1))
                    for a in (*arrays, owners)
                ],
                mask,
                represented,
            ),
        )
    )


def ledger_tables(arena, layout):
    groups = list(layout.terms.values())
    owners = np.concatenate([np.full(len(t[2]), i, np.int32) for i, t in enumerate(groups)])
    nodes = _rows(
        (np.concatenate([t[0] for t in groups]), np.concatenate([t[2] for t in groups])),
        owners,
        len(groups),
    )
    left, right, owners, interior = [], [], [], []
    for e in arena.edges.values():
        i = len(interior)
        left.extend(arena.message_indices(e.slot0, e.card))
        right.extend(arena.message_indices(e.slot1, e.card))
        owners.extend([i] * e.card)
        interior.append(e.interior and e.name not in arena.gfe_x_edges)
    edges = _rows((np.asarray(left, np.int32), np.asarray(right, np.int32)), owners, len(interior))
    interior = np.pad(interior, (0, capacity(len(interior)) - len(interior)))
    return nodes, edges, jax.device_put(interior)


@jax.jit
def ledger(messages, values, node, edge, interior):
    def contribution(logits, log_factor, groups, active, represented, include):
        sums = _logsum(jnp.where(active, logits, -jnp.inf), groups, len(represented))
        probability_log = logits - jnp.where(jnp.isfinite(sums[groups]), sums[groups], 0)
        probability = jnp.where(
            active & include[groups], jnp.exp(jnp.minimum(probability_log, 0)), 0
        )
        term = efrules.CATEGORICAL.negative_entropy_from_moments(
            probability, jnp.where(active, probability_log - log_factor, 0), axis=None
        )
        return term, jnp.all(~represented | jnp.isfinite(sums))

    reads, ids, groups, active, represented = node
    factors = values[ids]
    active &= (factors != NEG) & (messages[reads] != NEG).all(axis=1)
    node_fe, nodes_ok = contribution(
        factors + messages[reads].sum(axis=1), factors, groups, active, represented, represented
    )
    left, right, groups, active, represented = edge
    active &= (messages[left] != NEG) & (messages[right] != NEG)
    edge_fe, edges_ok = contribution(
        messages[left] + messages[right], 0, groups, active, represented, interior
    )
    supported = nodes_ok & edges_ok
    return jnp.where(supported, node_fe - edge_fe, jnp.inf), supported


@jax.jit
def _compare(current, next_messages):
    diff = jnp.abs(current - next_messages)
    return jnp.max(diff, initial=0.0), jnp.max(diff / (1 + jnp.abs(current)), initial=0.0)


@dataclass
class ForestData:
    layout: tuple
    ledger: tuple
    flood: tuple
    members: dict
    params: tuple
    values: jax.Array


class PackedForest:
    def __init__(self, arena):
        self.arena = arena
        self.current = None
        self._checked = None
        self.paths = tuple(path for g in arena.groups for _, path in g.parameter_paths)

    def admits(self, state):
        return self.representable(state.messages, state.params)

    def representable(self, messages, params):
        limit = sentinel_margin(messages.dtype)

        def representable(values):
            a = np.asarray(values)
            return a.dtype == messages.dtype and np.all((a == NEG) | (np.abs(a) < limit))

        leaves = tuple(params[p] for p in self.paths)
        if self._checked is None or self._checked[2] != messages.dtype or not all(
            a is b for a, b in zip(self._checked[0], leaves, strict=True)
        ):
            self._checked = leaves, all(representable(v) for v in leaves), messages.dtype
        return self._checked[1] and representable(messages)

    def data(self, params, dtype):
        leaves = tuple(params[p] for p in self.paths)
        old = self.current
        if (
            old is not None
            and old.values.dtype == dtype
            and all(a is b for a, b in zip(old.params, leaves, strict=True))
        ):
            return old
        # A numerical parameter replacement can create or remove exact zeros.
        # Rebuild from this state's live support before selecting any tuples.
        layout = factor_tables(self.arena, params)
        table = ledger_tables(self.arena, layout)
        flood = tuple(
            BatchStage("disc", i, np.arange(len(g.members)))
            for i, g in enumerate(self.arena.groups)
        )
        schedule = sparse_stage_arrays(self.arena, flood, layout, flood=True)
        weights = np.concatenate(
            [np.zeros(1, dtype=dtype)]
            + [np.asarray(params[key]).reshape(-1)[idx] for key, idx in layout.parameter_indices]
        ).astype(dtype, copy=False)
        values = jax.device_put(np.pad(weights, (0, capacity(len(weights)) - len(weights))))
        current = ForestData(layout, table, schedule, {}, leaves, values)
        self.current = current
        return current

    def padded(self, messages, data):
        host = np.asarray(messages)
        return jax.device_put(np.pad(host, (0, data.layout.message_capacity - len(host))))

    def energy(self, state):
        data = self.data(state.params, state.messages.dtype)
        value, _ = ledger(self.padded(state.messages, data), data.values, *data.ledger)
        return float(value)

    def unit(self, key, stages, reference):
        def update(messages, eta, lam, go, gm, ef, eo, em, params):
            data = self.data(params, messages.dtype)
            if key not in data.members:
                if len(data.members) == 16:
                    del data.members[next(iter(data.members))]
                data.members[key] = sparse_stage_arrays(self.arena, stages, data.layout)
            padded = self.padded(messages, data)
            _, before = ledger(padded, data.values, *data.ledger)
            tables, slots, ranks, widths = data.members[key]
            updated, failure, safe = checked_execute(padded, tables, data.values, slots, ranks, widths)
            tables, slots, ranks, widths = data.flood
            successor, check, verified = checked_execute(updated, tables, data.values, slots, ranks, widths)
            if not bool(safe & verified):
                return reference()(messages, eta, lam, go, gm, ef, eo, em, params)
            failure = first_failure(
                in_phase(failure, FailurePhase.PROPAGATION),
                in_phase(check, FailurePhase.CERTIFICATION),
            )
            delta, relative = _compare(updated, successor)
            fe, after = ledger(updated, data.values, *data.ledger)
            # Return a compact public State. Slicing on the host avoids XLA
            # specializations for the differing active lengths inside one bucket.
            compact = jax.device_put(np.asarray(updated)[: len(messages)])
            return compact, eta, lam, ef, delta, relative, fe, ~before, ~after, failure

        return update
