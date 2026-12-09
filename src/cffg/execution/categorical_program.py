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
def checked_execute(messages, tables, factor_values, slot_for_state, ranks, widths):
    reads, sends, factor_index, *control = tables

    def step(carry, inputs):
        m, failure, safe = carry
        start, active_sends, active_stage, width_index = inputs

        def reduce_tuples(width):
            source = jax.lax.dynamic_slice_in_dim(reads, start, width)
            target = jax.lax.dynamic_slice_in_dim(sends, start, width).astype(jnp.int32)
            logits = factor_values[jax.lax.dynamic_slice_in_dim(factor_index, start, width)]
            a, b, c = m[source].T
            values = jnp.stack((logits + b + c, logits + a + c, logits + a + b), axis=1)
            values = jnp.where(target < m.size, values, -jnp.inf)
            return _logsum(values.flatten(), target.flatten(), m.size + 1)[: m.size]

        sums = jax.lax.switch(width_index, tuple(partial(reduce_tuples, w) for w in widths))
        norms = _logsum(sums, slot_for_state, len(ranks))
        normalizer = norms[slot_for_state]
        out = jnp.where(
            jnp.isfinite(normalizer), sums - jnp.where(jnp.isfinite(normalizer), normalizer, 0), 0
        )
        out = jnp.maximum(out, NEG)
        written = active_sends[slot_for_state] & active_stage
        invalid = (
            jax.ops.segment_max(
                (written & (jnp.isnan(out) | jnp.isposinf(out))).astype(jnp.int32),
                slot_for_state,
                len(ranks),
            )
            > 0
        )
        return (
            jnp.where(written, out, m),
            first_failure(failure, local_failure(ranks, nonfinite=invalid)),
            safe & jnp.all(~written | (out == NEG) | (jnp.abs(out) < sentinel_margin(m.dtype))),
        ), None

    return jax.lax.scan(jax.checkpoint(step), (messages, empty_failure(), jnp.asarray(True)), control)[0]


def execute(messages, tables, factor_values, slot_for_state, ranks, widths):
    return checked_execute(messages, tables, factor_values, slot_for_state, ranks, widths)[:2]


class FactorTables(NamedTuple):
    physical: int
    message_capacity: int
    slot_capacity: int
    slot_for_state: np.ndarray
    ranks: np.ndarray
    terms: dict
    parameter_indices: list


def factor_tables(arena, params):
    """Supported tuples and the numerical parameter addresses for this source."""
    starts = np.asarray(arena.message_starts)
    physical = int(starts[-1])
    nstates, nslots = capacity(physical + 1), capacity(len(starts))
    slot_ids = np.full(nstates, len(starts) - 1, np.int32)
    slot_ids[:physical] = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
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
    return FactorTables(physical, nstates, nslots, slot_ids, ranks, terms, offsets)


def sparse_stage_arrays(arena, stages, layout, *, flood=False):
    physical, nstates, nslots, slot_ids, ranks, terms, offsets = layout
    sentinel = nstates - 1
    if flood:
        levels = [[(s.group, int(row)) for s in stages for row in s.rows]]
    else:
        levels = independent_stages(arena, tuple(batches(stages)))
    depth = capacity(len(levels))
    widths_by_stage = [capacity(sum(len(terms[key][2]) for key in level)) for level in levels]
    widths = tuple(sorted(set(widths_by_stage)))
    width_index = np.zeros(depth, np.int32)
    width_index[: len(levels)] = [widths.index(w) for w in widths_by_stage]
    # Store each level at its own width. A broad equality layer otherwise
    # reserves the same workspace for every narrow leaf-to-root update.
    starts = np.zeros(depth, np.int32)
    starts[:len(levels)] = np.cumsum([0, *widths_by_stage[:-1]])
    tuples = capacity(sum(widths_by_stage))
    # Message addresses are unsigned and include one dropped write at nstates.
    # Keep operand transfers proportional to the address space of this arena.
    address_dtype = np.uint16 if nstates <= np.iinfo(np.uint16).max else np.int32
    reads = np.full((tuples, 3), sentinel, address_dtype)
    sends = np.full((tuples, 3), nstates, address_dtype)
    indices = np.zeros(tuples, np.int32)
    active = np.zeros((depth, nslots), bool)
    for d, nodes in enumerate(levels):
        i = starts[d]
        for key in nodes:
            src, dst, ids, slots = terms[key]
            j = i + len(ids)
            reads[i:j], sends[i:j], indices[i:j] = src, dst, ids
            active[d, slots] = True
            i = j
    tables = tuple(
        map(
            jax.device_put,
            (reads, sends, indices, starts, active, np.arange(depth) < len(levels), width_index),
        )
    )
    slot_ids, ranks = jax.device_put(slot_ids), jax.device_put(ranks)

    return tables, slot_ids, ranks, widths
