"""Reusable JAX updates for separately dispatched categorical schedule stages."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.compiled import NEG
from cffg.execution.failures import FailureIndex
from cffg.failure_facts import empty_failure, first_failure, local_failure, nonfinite_rows
from cffg.rules import bp_equality
from cffg.schedule import BatchStage


def _capacity(count):
    """Round up to a power of two or its halfway point."""
    if count <= 2:
        return count
    lower = 1 << (count.bit_length() - 1)
    middle = lower + lower // 2
    return lower if count == lower else middle if count <= middle else 2 * lower


def _equality(incoming, parameters, cards, width, reduction):
    return bp_equality(incoming, None, cards, width, reduction)


@partial(jax.jit, static_argnames=("rule", "cards", "reduce_max"))
def _fire(messages, failure, reads, writes, selected, live, ranks, parameters, *, rule, cards, reduce_max):
    width = max(cards)
    incoming = []
    for role, card in enumerate(cards):
        rows = messages[reads[:, role, None] + jnp.arange(card)]
        incoming.append(jnp.pad(rows, ((0, 0), (0, width - card)), constant_values=NEG))
    outgoing = rule(jnp.stack(incoming, axis=1), {k: a[selected] for k, a in parameters.items()},
                    cards, width, jnp.max if reduce_max else logsumexp)
    invalid = jnp.zeros_like(live)
    for role, card in enumerate(cards):
        values = outgoing[:, role, :card].astype(messages.dtype)
        invalid |= nonfinite_rows(values, log_support=True)
        indices = writes[:, role, None] + jnp.arange(card)
        # Out-of-bounds scatter drops dummy rows even if their padded reads
        # refer to the same member as a live row.
        indices = jnp.where(live[:, None], indices, messages.size)
        messages = messages.at[indices].set(jnp.maximum(values, NEG), mode="drop")
    failure = first_failure(failure, local_failure(ranks, nonfinite=live & invalid))
    return messages, failure


def _batches(stages):
    for stage in stages:
        if isinstance(stage, BatchStage):
            yield stage
        else:
            for index in range(stage.length):
                for element in stage.elems:
                    yield BatchStage(element.kind, element.group, element.rows[index])


def categorical_propagate(arena, stages):
    """Share compiled local rules across schedule stages and Engine instances."""
    starts = np.asarray(arena.message_starts)
    ranks = FailureIndex(arena)
    programs = []
    for stage in _batches(stages):
        group = arena.groups[stage.group]
        rows = np.asarray(stage.rows, dtype=np.int32)
        n = len(rows)
        capacity = _capacity(n)
        padded = np.pad(rows, (0, capacity - n), mode="edge")
        live = np.arange(capacity) < n
        args = (starts[np.asarray(group.gather)[padded]].astype(np.int32),
                starts[np.asarray(group.scatter)[padded]].astype(np.int32),
                padded, live, ranks.ranks(group.members)[padded])
        rule = _equality if group.kernel is None else group.kernel.binding.bp.message
        programs.append((stage.group, tuple(map(jax.device_put, args)), rule))
    count = int(starts[-1])
    capacity = _capacity(count)

    def propagate(messages, eta, lam, ef, g_obs, g_mask, ef_obs, ef_mask, params):
        # Each runtime parameter stays dynamic. The source paths and host model
        # names never participate in the reusable JIT signature.
        parameters = [{key: params[path] for key, path in group.parameter_paths}
                      for group in arena.groups]
        messages = jnp.pad(messages, (0, capacity - count))
        failure = empty_failure()
        for gi, args, rule in programs:
            messages, failure = _fire(messages, failure, *args, parameters[gi], rule=rule,
                                      cards=arena.groups[gi].cards, reduce_max=arena.semiring == "max")
        return messages[:count], eta, lam, ef, failure

    return propagate
