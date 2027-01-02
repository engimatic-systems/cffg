"""Exact assignment minors on the current log-support frontier."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.kernels.ef import log_support
from cffg.vm.runtime_types import ASSIGNMENT_WIDTH_HINT, FailureDiagnostic, RunStatus


MAX_WIDTH = 12


def cuts(support, *, xp=jnp):
    """A label occupies a bit only if it occurs on both sides of a cut."""
    count = xp.cumsum(support, axis=0)
    return (count > 0) & (count < count[-1])


def overflow(arena, state):
    """Report a concrete over-width gather outside a staged iteration."""
    for plan in arena.constraint_groups:
        if plan.type == "alldifferent" and plan.cards[0] > MAX_WIDTH:
            rows = np.asarray(state.messages)[arena.message_indices(plan.gather, plan.cards[0])]
            live = log_support(rows) & ~np.isneginf(rows)
            if cuts(live, xp=np).sum(axis=1).max() > MAX_WIDTH:
                return plan.name
    return None


def check_width(arena, state):
    if (name := overflow(arena, state)) is not None:
        raise ValueError(f"{name!r}: {ASSIGNMENT_WIDTH_HINT}")


def width_failure(arena, result):
    """Distinguish unavailable exact work from a failed numerical iteration."""
    failure = result.failure
    if failure is None or failure.reason != "assignment_width":
        # An update can widen a downstream cavity before its next message pass.
        if (failure is None or failure.reason != "nonfinite_objective"
                or (owner := overflow(arena, result.state)) is None):
            return result
        failure = FailureDiagnostic("assignment_width", owner, "ledger", result.iterations)
    return replace(result, status=RunStatus.UNSUPPORTED, inner_status=RunStatus.UNSUPPORTED,
                   failure=failure)


def _private_options(logs, private, maximum):
    """Reduce row-local labels, excluding each possible forbidden column."""
    values = jnp.where(private, logs, -jnp.inf)
    initial = jnp.full(values.shape[0], -jnp.inf, logs.dtype)
    def combine(a, b):
        if maximum:
            return jnp.maximum(a, b)
        empty = jnp.isneginf(a) & jnp.isneginf(b)
        return jnp.where(empty, -jnp.inf, jnp.logaddexp(jnp.where(empty, 0., a), b))

    def extend(state, row):
        return combine(state, row), state

    _, prefix = jax.lax.scan(extend, initial, values.T)
    _, suffix = jax.lax.scan(extend, initial, values.T, reverse=True)
    return combine(prefix, suffix)


def _scatter(values, indices, size, maximum):
    """Segmented max or logsumexp with exact empty segments."""
    peak = jnp.full(size, -jnp.inf, values.dtype).at[indices].max(values)
    if maximum:
        return peak
    shift = jax.lax.stop_gradient(jnp.where(jnp.isneginf(peak), 0., peak))
    mass = jnp.zeros_like(shift).at[indices].add(jnp.exp(values - shift[indices]))
    return jnp.where(mass == 0, -jnp.inf, shift + jnp.log(jnp.where(mass == 0, 1., mass)))


def _scan(logs, after, private, maximum):
    """For each deleted column a single forward/backward pass omits every row."""
    _, k = logs.shape
    w = after.shape[1]
    before = jnp.concatenate((jnp.full_like(after[:1], k), after[:-1]))
    bits = 1 << jnp.arange(w, dtype=jnp.int32)
    states = jnp.arange(1 << w, dtype=jnp.int32)
    occupied = (states[:, None] & bits) != 0
    def reduce(value, axis=None):
        if maximum:
            return jnp.max(value, axis=axis)
        # Empty partial assignments must have zero tangent on a fixed support face.
        empty = jnp.isneginf(value).all(axis=axis, keepdims=True)
        z = logsumexp(jnp.where(empty, 0., value), axis=axis)
        return jnp.where(empty.squeeze(axis=axis), -jnp.inf, z)

    local = _private_options(logs, private, maximum)
    # A choice occurs on the left, is newly active on the right, or is private.
    same = (before[:, :, None] == after[:, None, :]) & (before[:, :, None] < k)
    retained = (same * bits).sum(axis=2, dtype=jnp.int32)
    labels = jnp.concatenate((before, jnp.where(same.any(axis=1), k, after)), axis=1)
    values = jnp.take_along_axis(jnp.pad(logs, ((0, 0), (0, 1)), constant_values=-jnp.inf),
                                 labels, axis=1)

    def moves(row):
        shared, cost = row
        carried = (occupied * shared).sum(axis=1, dtype=jnp.int32)
        add = jnp.concatenate((shared, bits, jnp.zeros(1, jnp.int32)))
        dest = carried[:, None] | add
        weight = jnp.broadcast_to(cost, dest.shape)
        weight = weight.at[:, :w].set(jnp.where(occupied, -jnp.inf, cost[:w]))
        return carried, dest, weight

    def forward(prefix, row):
        _, dest, weight = moves(row)
        return _scatter(prefix[:, None] + weight, dest, len(states), maximum), prefix

    def backward(suffix, row):
        *data, prefix = row
        carried, dest, weight = moves(data)
        # Omitting this row transfers shared occupancy without choosing a label.
        minor = reduce(prefix + suffix[carried])
        return reduce(weight + suffix[dest], axis=1), minor

    def omit(column):
        choices = jnp.where(labels == column, -jnp.inf, values)
        rows = (retained, jnp.concatenate((choices, local[column, :, None]), axis=1))
        initial = jnp.full(len(states), -jnp.inf, logs.dtype).at[0].set(0.)
        _, prefix = jax.lax.scan(forward, initial, rows)
        _, minors = jax.lax.scan(backward, jnp.zeros_like(initial), (*rows, prefix), reverse=True)
        return minors

    return jax.lax.map(omit, jnp.arange(k)).T


def _bounded(logs, support, maximum):
    k = logs.shape[1]
    active = cuts(support)
    private = support & (support.sum(axis=0) == 1)

    def compute(size):
        def run(_):
            indices = jax.vmap(lambda row: jnp.nonzero(row, size=size, fill_value=k)[0])(active)
            return _scan(logs, indices, private, maximum)
        return run

    if k <= 10:
        return compute(k)(None)
    width = active.sum(axis=1).max()
    return jax.lax.cond(
        width <= MAX_WIDTH,
        lambda _: jax.lax.cond(width <= 4, compute(4), compute(min(k, MAX_WIDTH)), None),
        lambda _: jnp.full_like(logs, jnp.nan),
        None,
    )


@partial(jax.jit, static_argnames=("maximum", "center"))
def minors(messages, *, maximum=False, center=False):
    """Exact cofactors. Keep the width check local to each mapped instance."""
    support = log_support(messages) & ~jnp.isneginf(messages)
    logs = jnp.where(support, messages, -jnp.inf)
    if center:
        shift = logs.max(axis=1, keepdims=True)
        logs -= jnp.where(jnp.isneginf(shift), 0., shift)

    # A batched cond would allocate and evaluate the widest branch for every member.
    def direct(weights, live):
        return _bounded(weights, live, maximum)

    solve = jax.custom_jvp(jax.custom_batching.sequential_vmap(direct))

    @solve.defjvp
    def derivative(primals, tangents):
        # Linearize the same scalar program before applying any batching rule.
        return jax.jvp(direct, primals, tangents)

    raw = solve(logs, support)
    return (raw, logs) if center else raw
