"""Stage-control experiment for the wide compiler benchmark.

Keep the baseline groups, addresses, and local kernels. Only stage dispatch
changes. This isolates reverse-mode storage from capacity padding and lets us
measure rematerialization on the same trust-region fallback.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.compiled import NEG
from cffg.execution.failures import FailureIndex
from cffg.failure_facts import empty_failure, first_failure, local_failure, nonfinite_rows
from cffg.schedule import BatchStage
from cffg.schedule_program import _batch_stage_fn, make_propagate


def staged_loop(arena, stages, executors, *, checkpoint, unroll_limit=4, **kwargs):
    if len(stages) <= unroll_limit or any(not isinstance(s, BatchStage) for s in stages):
        return make_propagate(arena, stages, executors, **kwargs)
    updates = tuple(_batch_stage_fn(arena, s, logsumexp, executors) for s in stages)

    def propagate(messages, eta, precision, ef, *observations_and_params):
        def update(fn, carry):
            m, e, l, f, earlier = carry
            m, e, l, f, local = fn(m, e, l, f, *observations_and_params)
            return m, e, l, f, first_failure(earlier, local)

        branches = tuple(partial(update, fn) for fn in updates)

        def step(index, carry):
            return jax.lax.switch(index, branches, carry)

        return jax.lax.fori_loop(
            0,
            len(branches),
            jax.checkpoint(step) if checkpoint else step,
            (messages, eta, precision, ef, empty_failure()),
        )

    propagate.scan_registerized = ()
    propagate.hmm_fused = ()
    return propagate


def capacity(n):
    """Capacities at each power of two and the midpoint to the next."""
    if n <= 1:
        return 1
    floor = 1 << (int(n).bit_length() - 1)
    for limit in (floor, floor + floor // 2, 2 * floor):
        if n <= limit:
            return limit
    raise ValueError(f"no bucket for {n}")


def bucketed_loop(arena, stages, executors, *, unroll_limit=4, **kwargs):
    """Measure dynamic row tables and masked writes on the original BP groups."""
    if (
        len(stages) <= unroll_limit
        or arena.semiring != "sum"
        or any(not isinstance(s, BatchStage) or s.kind != "disc" for s in stages)
    ):
        return make_propagate(arena, stages, executors, **kwargs)
    ranks = FailureIndex(arena)
    starts = np.asarray(arena.message_starts)
    signatures = {}
    stage_rows = []
    index = []
    offsets = []
    for stage in stages:
        key = (stage.group, capacity(len(stage.rows)))
        if key not in signatures:
            signatures[key] = len(stage_rows)
            stage_rows.append([])
        which = signatures[key]
        index.append(which)
        offsets.append(len(stage_rows[which]))
        stage_rows[which].append(np.asarray(stage.rows, dtype=np.int32))

    def build(group, width, entries):
        select = np.stack([np.pad(r, (0, width - len(r)), mode="edge") for r in entries])
        live = np.arange(width) < np.asarray([len(r) for r in entries])[:, None]
        reads = starts[np.asarray(group.gather)[select]].astype(np.int32)
        writes = starts[np.asarray(group.scatter)[select]].astype(np.int32)
        ids = ranks.ranks(group.members)[select]
        static = tuple(map(jnp.asarray, (select, live, reads, writes, ids)))

        def apply(args):
            messages, earlier, row, params = args
            selected, valid, gather, scatter, factors = (a[row] for a in static)
            blocks = []
            kernel_width = max(group.cards)
            for role, card in enumerate(group.cards):
                values = messages[gather[:, role, None] + jnp.arange(card)]
                blocks.append(
                    jnp.pad(values, ((0, 0), (0, kernel_width - card)), constant_values=NEG)
                )
            out = executors.discrete(
                group,
                jnp.stack(blocks, axis=1),
                executors.parameters(group, params, selected),
                logsumexp,
            ).outgoing
            bad = jnp.zeros_like(valid)
            for role, card in enumerate(group.cards):
                values = out[:, role, :card].astype(messages.dtype)
                bad |= nonfinite_rows(values, log_support=True)
                dest = jnp.where(
                    valid[:, None], scatter[:, role, None] + jnp.arange(card), messages.size
                )
                messages = messages.at[dest].set(jnp.maximum(values, NEG), mode="drop")
            return messages, first_failure(earlier, local_failure(factors, nonfinite=valid & bad))

        return apply

    branches = tuple(
        build(arena.groups[gi], width, stage_rows[i]) for (gi, width), i in signatures.items()
    )
    opcodes, positions = jnp.asarray(index), jnp.asarray(offsets)

    def propagate(messages, eta, lam, ef, g_obs, g_mask, ef_obs, ef_mask, params):
        def step(i, carry):
            return jax.lax.switch(opcodes[i], branches, (*carry, positions[i], params))

        messages, failure = jax.lax.fori_loop(
            0, len(index), jax.checkpoint(step), (messages, empty_failure())
        )
        return messages, eta, lam, ef, failure

    propagate.scan_registerized = ()
    propagate.hmm_fused = ()
    return propagate
