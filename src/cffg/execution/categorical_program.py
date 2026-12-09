"""Bucketed categorical stage operands and log-domain sum-product reductions."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cffg import rules
from cffg.compiled import NEG
from cffg.execution.failures import FailureIndex
from cffg.failure_facts import empty_failure, first_failure, local_failure
from cffg.kernels import BUILTIN_KERNELS
from cffg.schedule import BatchStage


def capacity(count):
    """Powers of two and their midpoints bound workspace padding."""
    if count <= 1:
        return 1
    lower = 1 << (int(count).bit_length() - 1)
    middle = lower + lower // 2
    return lower if count == lower else middle if count <= middle else 2 * lower


def builtin_bp(arena):
    owners = {
        "categorical": rules.bp_categorical,
        "equality": rules.bp_equality,
        "matrix_cat": rules.bp_matrix_cat,
        "transition_mixture": rules.bp_transition_mixture,
    }
    energies = {
        "categorical": rules.energy_categorical,
        "equality": rules.energy_equality,
        "matrix_cat": rules.energy_matrix_cat,
        "transition_mixture": rules.energy_transition_mixture,
    }
    return arena.semiring == "sum" and all(
        g.mode == "bp"
        and g.type in owners
        and rules.BP_UPDATES.get(g.type) is owners[g.type]
        and rules.NODE_ENERGIES.get(g.type) is energies[g.type]
        and (g.kernel is None if g.type == "equality" else g.kernel is BUILTIN_KERNELS[g.type])
        for g in arena.groups
    )


def batches(stages):
    for stage in stages:
        if isinstance(stage, BatchStage):
            yield stage
        else:
            for i in range(stage.length):
                for item in stage.elems:
                    yield BatchStage(item.kind, item.group, item.rows[i])


def independent_stages(arena, stages):
    """Earliest legal parallel levels, preserving all read and write hazards."""
    levels = []
    read, written = {}, {}
    for stage in stages:
        group = arena.groups[stage.group]
        additions = []
        for row in np.asarray(stage.rows):
            source, target = np.asarray(group.gather[row]), np.asarray(group.scatter[row])
            last = max(
                [written.get(int(i), -1) for i in source]
                + [max(read.get(int(i), -1), written.get(int(i), -1)) for i in target]
            )
            depth = last + 1
            if depth == len(levels):
                levels.append([])
            levels[depth].append((stage.group, int(row)))
            additions.append((depth, source, target))
        for depth, source, target in additions:
            for i in source:
                read[int(i)] = max(read.get(int(i), -1), depth)
            for i in target:
                written[int(i)] = depth
    return levels


def _logsum(values, ids, size):
    # Inactive tuples are negative infinity. Avoid subtracting infinity in
    # empty segments and differentiating the stabilization constant.
    greatest = jax.ops.segment_max(values, ids, num_segments=size)
    shift = jax.lax.stop_gradient(jnp.where(jnp.isfinite(greatest), greatest, 0))
    total = jax.ops.segment_sum(jnp.exp(values - shift[ids]), ids, num_segments=size)
    return jnp.where(total > 0, jnp.log(jnp.where(total > 0, total, 1)) + shift, -jnp.inf)


def sentinel_margin(dtype):
    # With three incoming terms, a potential and a normalization constant,
    # staying below this margin leaves a dense forbidden logit exactly NEG.
    return abs(np.spacing(np.asarray(NEG, dtype=dtype))) / 16


@partial(jax.jit, static_argnames=("widths",))
def checked_execute(messages, tables, factor_values, destinations, factor_ranks, widths):
    reads, sends, factor_index, *control = tables
    global_states, local_slots = destinations

    def step(carry, inputs):
        m, failure, safe = carry
        start, dest_start, rank_start, active_stage, width_index = inputs

        def reduce_tuples(shape):
            width, states, slots = shape
            source = jax.lax.dynamic_slice_in_dim(reads, start, width)
            target = jax.lax.dynamic_slice_in_dim(sends, start, width).astype(jnp.int32)
            logits = factor_values[jax.lax.dynamic_slice_in_dim(factor_index, start, width)]
            a, b, c = m[source].T
            values = jnp.stack((logits + b + c, logits + a + c, logits + a + b), axis=1)
            values = jnp.where(target < states, values, -jnp.inf)
            sums = _logsum(values.ravel(), jnp.minimum(target, states).ravel(), states + 1)[:states]
            slot = jax.lax.dynamic_slice_in_dim(local_slots, dest_start, states)
            dest = jax.lax.dynamic_slice_in_dim(global_states, dest_start, states)
            ranks = jax.lax.dynamic_slice_in_dim(factor_ranks, rank_start, slots)
            norms = _logsum(sums, slot, slots + 1)[slot]
            finite = jnp.isfinite(norms)
            out = jnp.maximum(jnp.where(finite, sums - jnp.where(finite, norms, 0), 0), NEG)
            written = dest < m.size
            bad = written & (jnp.isnan(out) | jnp.isposinf(out))
            invalid = jax.ops.segment_max(bad.astype(jnp.int32), slot, slots + 1)[:slots] > 0
            updated = m.at[dest].set(out, mode="drop")
            valid = jnp.all(~written | (out == NEG) | (jnp.abs(out) < sentinel_margin(m.dtype)))
            return updated, first_failure(failure, local_failure(ranks, nonfinite=invalid)), safe & valid

        branches = tuple(partial(reduce_tuples, shape) for shape in widths)
        return jax.lax.cond(active_stage, lambda: jax.lax.switch(width_index, branches), lambda: carry), None

    initial = messages, empty_failure(), jnp.asarray(True)
    return jax.lax.scan(jax.checkpoint(step), initial, control)[0]


def execute(messages, tables, factor_values, destinations, ranks, widths):
    return checked_execute(messages, tables, factor_values, destinations, ranks, widths)[:2]


class FactorTables(NamedTuple):
    physical: int
    message_capacity: int
    ranks: np.ndarray
    terms: dict
    parameter_indices: list


def factor_tables(arena, params):
    """Supported tuples and the numerical parameter addresses for this source."""
    starts = np.asarray(arena.message_starts)
    physical = int(starts[-1])
    nstates, nslots = capacity(physical + 1), capacity(len(starts))
    ranks = np.full(nslots, -1, np.int32)
    owner = FailureIndex(arena)
    offsets = []
    terms = {}
    sentinel = nstates - 1
    position = 1  # element zero is the equality log potential
    for gi, group in enumerate(arena.groups):
        paths = dict(group.parameter_paths)
        weights = np.asarray(params[paths["logf"]]) if paths else None
        if weights is not None:
            flat = np.flatnonzero((weights != NEG) & ~np.isneginf(weights))
            offsets.append((paths["logf"], flat))
        member_ranks = owner.ranks(group.members)
        for row, _ in enumerate(group.members):
            if weights is None:
                x = np.arange(group.cards[0])
                labels = np.stack([x] * len(group.cards), axis=-1)
                ids = np.zeros(len(x), np.int32)
            else:
                weight = weights[row]
                labels = np.argwhere((weight != NEG) & ~np.isneginf(weight))
                ids = np.arange(position, position + len(labels), dtype=np.int32)
                position += len(labels)
            inputs, outputs = np.asarray(group.gather[row]), np.asarray(group.scatter[row])
            source = np.full((len(labels), 3), sentinel, np.int32)
            dest = np.full((len(labels), 3), nstates, np.int32)
            n = len(group.cards)
            source[:, :n] = starts[inputs] + labels
            dest[:, :n] = starts[outputs] + labels
            ranks[outputs] = member_ranks[row]
            terms[gi, row] = source, dest, ids, outputs
    return FactorTables(physical, nstates, ranks, terms, offsets)


def sparse_stage_arrays(arena, stages, layout, *, flood=False):
    nstates, ranks, terms = layout.message_capacity, layout.ranks, layout.terms
    sentinel = nstates - 1
    if flood:
        levels = [[(s.group, int(row)) for s in stages for row in s.rows]]
    else:
        levels = independent_stages(arena, tuple(batches(stages)))
    depth = capacity(len(levels))
    widths_by_stage = [capacity(sum(len(terms[key][2]) for key in level)) for level in levels]
    # Normalize and scatter only the slots written in each level. A narrow
    # update in a broad model otherwise scans the whole physical arena.
    offsets = np.asarray(arena.message_starts)
    level_slots = [np.concatenate([terms[k][3] for k in nodes]) for nodes in levels]
    state_counts = [int((offsets[slots + 1] - offsets[slots]).sum()) for slots in level_slots]
    width_classes = sorted(set(widths_by_stage))
    shapes = {}
    for w in width_classes:
        members = [d for d, size in enumerate(widths_by_stage) if size == w]
        # A few KiB of local reductions share one shape, even if an edit
        # moves a small group to the neighboring schedule level.
        states = max(min(512, nstates), max(state_counts[d] for d in members))
        slots = max(min(64, len(ranks)), max(len(level_slots[d]) for d in members))
        shapes[w] = w, capacity(states), 1 << (int(slots) - 1).bit_length()
    widths = tuple(shapes[w] for w in width_classes)
    indices = np.zeros(depth, np.int32)
    indices[:len(levels)] = [width_classes.index(w) for w in widths_by_stage]

    def pool_sizes(sizes):
        starts = np.zeros(depth, np.int32)
        starts[:len(sizes)] = np.cumsum([0, *sizes[:-1]])
        return starts, capacity(sum(sizes))

    tuple_starts, ntuples = pool_sizes(widths_by_stage)
    state_starts, nvalues = pool_sizes([shapes[w][1] for w in widths_by_stage])
    rank_starts, nranks = pool_sizes([shapes[w][2] for w in widths_by_stage])
    addr_dtype = np.uint16 if nstates <= np.iinfo(np.uint16).max else np.int32
    reads = np.full((ntuples, 3), sentinel, addr_dtype)
    sends = np.full((ntuples, 3), nstates, addr_dtype)
    params = np.zeros(ntuples, np.int32)
    writes = np.full(nvalues, nstates, addr_dtype)
    local_slots = np.zeros(nvalues, np.int32)
    member_ranks = np.full(nranks, -1, np.int32)
    local_states = np.empty(nstates + 1, np.int32)
    for d, nodes in enumerate(levels):
        _, state_width, slot_width = shapes[widths_by_stage[d]]
        real_slots = level_slots[d]
        size = state_counts[d]
        start = state_starts[d]
        counts = offsets[real_slots + 1] - offsets[real_slots]
        local = np.repeat(np.arange(len(counts)), counts)
        start_of_slot = np.repeat(np.cumsum(counts) - counts, counts)
        real_states = offsets[real_slots][local] + np.arange(size) - start_of_slot
        writes[start:start + size] = real_states
        local_slots[start:start + size] = local
        local_slots[start + size:start + state_width] = slot_width
        r = rank_starts[d]
        member_ranks[r:r + len(real_slots)] = ranks[real_slots]
        local_states[real_states] = np.arange(size)
        local_states[nstates] = state_width
        i = tuple_starts[d]
        for key in nodes:
            source, dest, ids, _ = terms[key]
            j = i + len(ids)
            reads[i:j], sends[i:j], params[i:j] = source, local_states[dest], ids
            i = j
    tables = tuple(map(jax.device_put, (
        reads, sends, params, tuple_starts, state_starts, rank_starts,
        np.arange(depth) < len(levels), indices,
    )))
    return tables, (jax.device_put(writes), jax.device_put(local_slots)), jax.device_put(member_ranks), widths
