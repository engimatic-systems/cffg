"""Time a shape-independent staged sum-product program for the wide fixtures.

The experiment reindexes each source table's supported tuples. The benchmark
keeps the parameter support fixed during a solve and rebuilds it at every
edit. Local membership, tuple labels, parameters and stage rows are operands.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiled import NEG
from cffg.execution.failures import FailureIndex
from cffg.failure_facts import empty_failure, first_failure, local_failure
from cffg.schedule import BatchStage
from cffg.schedule_program import make_propagate
from wide_stage_loop import capacity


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


@partial(jax.jit, static_argnames=("widths",))
def _execute(messages, tables, factor_values, slot_for_state, ranks, widths):
    def step(carry, inputs):
        m, failure = carry
        reads, sends, factor_index, active_sends, active_stage, width_index = inputs

        def reduce_tuples(width):
            source, target = reads[:width], sends[:width]
            logits = factor_values[factor_index[:width]]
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
        ), None

    return jax.lax.scan(jax.checkpoint(step), (messages, empty_failure()), tables)[0]


def factor_tables(arena):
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
        weights = np.asarray(arena.log_params[paths["logf"]]) if paths else None
        if weights is not None:
            flat = np.flatnonzero((weights != NEG) & ~np.isneginf(weights))
            offsets.append((paths["logf"], flat))
        for row, name in enumerate(group.members):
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
            ranks[outputs] = owner.ranks([name])[0]
            terms[gi, row] = source, dest, ids, outputs
    return physical, nstates, nslots, slot_ids, ranks, terms, offsets


def packed_values(params, offsets, dtype):
    values = jnp.concatenate(
        [jnp.zeros(1, dtype)] + [params[path].reshape(-1)[idx] for path, idx in offsets]
    )
    return jnp.pad(values, (0, capacity(len(values)) - len(values)))


def sparse_stage_arrays(arena, stages, layout, *, flood=False):
    physical, nstates, nslots, slot_ids, ranks, terms, offsets = layout
    sentinel = nstates - 1
    if flood:
        levels = [[(s.group, int(row)) for s in stages for row in s.rows]]
    else:
        levels = independent_stages(arena, stages)
    depth = capacity(len(levels))
    widths_by_stage = [capacity(sum(len(terms[key][2]) for key in level)) for level in levels]
    widths = tuple(sorted(set(widths_by_stage)))
    width_index = np.zeros(depth, np.int32)
    width_index[: len(levels)] = [widths.index(w) for w in widths_by_stage]
    tuples = max(widths)
    reads = np.full((depth, tuples, 3), sentinel, np.int32)
    sends = np.full((depth, tuples, 3), nstates, np.int32)
    indices = np.zeros((depth, tuples), np.int32)
    active = np.zeros((depth, nslots), bool)
    for d, nodes in enumerate(levels):
        i = 0
        for key in nodes:
            src, dst, ids, slots = terms[key]
            j = i + len(ids)
            reads[d, i:j], sends[d, i:j], indices[d, i:j] = src, dst, ids
            active[d, slots] = True
            i = j
    tables = tuple(
        map(
            jax.device_put,
            (reads, sends, indices, active, np.arange(depth) < len(levels), width_index),
        )
    )
    slot_ids, ranks = jax.device_put(slot_ids), jax.device_put(ranks)

    return tables, slot_ids, ranks, widths


def sparse_loop(arena, stages, executors, *, unroll_limit=4, flood=False, **kwargs):
    if (
        len(stages) <= unroll_limit
        or arena.semiring != "sum"
        or any(not isinstance(s, BatchStage) or s.kind != "disc" for s in stages)
        or any(
            g.type not in ("categorical", "matrix_cat", "transition_mixture", "equality")
            for g in arena.groups
        )
    ):
        return make_propagate(arena, stages, executors, **kwargs)

    layout = factor_tables(arena)
    physical, nstates, _, _, _, _, offsets = layout
    tables, slot_ids, ranks, widths = sparse_stage_arrays(arena, stages, layout, flood=flood)

    def propagate(messages, eta, lam, ef, go, gm, eo, em, params):
        values = packed_values(params, offsets, messages.dtype)
        padded = jnp.pad(messages, (0, nstates - physical))
        result, failure = _execute(padded, tables, values, slot_ids, ranks, widths)
        return result[:physical], eta, lam, ef, failure

    propagate.scan_registerized = ()
    propagate.hmm_fused = ()
    return propagate


def sparse_forest(arena, stages):
    from cffg.execution.categorical_stages import _batches
    from cffg.execution.owners import SCHEDULED_EXECUTORS

    return sparse_loop(arena, tuple(_batches(stages)), SCHEDULED_EXECUTORS, unroll_limit=0)


def sparse_certification_sweep(arena, skip_scheduled=False):
    from cffg.execution.owners import SCHEDULED_EXECUTORS
    from cffg.execution.synchronous import make_sweep

    if skip_scheduled or arena.gfe_groups:
        return make_sweep(arena, skip_scheduled)
    groups = tuple(
        BatchStage("disc", i, np.arange(len(g.members))) for i, g in enumerate(arena.groups)
    )
    propagate = sparse_loop(arena, groups, SCHEDULED_EXECUTORS, unroll_limit=0, flood=True)

    def step(messages, eta, lam, go, gm, ef, eo, em, params, damp=0.0, harden=True):
        updated, eta, lam, ef, failure = propagate(messages, eta, lam, ef, go, gm, eo, em, params)
        return (
            damp * messages + (1 - damp) * updated,
            eta,
            lam,
            ef,
            jnp.zeros((), messages.dtype),
            jnp.int32(0),
            failure,
        )

    return step
