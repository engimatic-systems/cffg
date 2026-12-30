"""Pure device support checks over the current state of an ordinary iteration."""

import jax.numpy as jnp
from jax.scipy.special import logsumexp

from cffg.compiler.compiled import Arena
from cffg.vm.execution.support import log_support
from cffg.vm.execution.owners import SCHEDULED_EXECUTORS
from cffg.vm.schedule_program import make_support_check


def make_iteration_support(arena: Arena, executors=SCHEDULED_EXECUTORS):
    """Build the shared exact-support predicate with the ordinary State interface."""
    check = make_support_check(arena, executors)

    def bad_support(state):
        return check(state.messages, state.params)

    return bad_support


def fixed_point_error(tables, before, proposal):
    """Compare categorical log probabilities modulo gauge and other natural parameters directly."""
    arena = tables.unpack()
    error = jnp.zeros((), dtype=before.messages.dtype)
    agrees = jnp.asarray(True)
    for group in arena.support_slot_groups:
        card, pairs = group
        indices = arena.message_indices(pairs, card)
        left, right = before.messages[indices], proposal.messages[indices]
        live, next_live = log_support(left), log_support(right)
        active = getattr(group, "active", None)
        if active is not None:
            live &= active.astype(bool)[:, None, None]
            next_live &= active.astype(bool)[:, None, None]
        agrees &= jnp.all(live == next_live)

        def normalized(x, mask):
            values = jnp.where(mask, x, -jnp.inf)
            return jnp.where(mask, x - logsumexp(values, axis=-1, keepdims=True), 0)

        difference = normalized(left, live) - normalized(right, next_live)
        error = jnp.maximum(error, jnp.max(jnp.abs(difference)))
    # Only concentration and count slots lack a categorical gauge. Include
    # every alias of a shared goal, ignoring reserved discard addresses.
    parameters = [(g, g.param_size) for g in arena.dirichlet_groups]
    parameters.extend((p, p.cardinality) for p in (*arena.goal_parameter_plans, *arena.dirichlet_ties))
    for plan, width in parameters:
        for slots in (plan.prior_scatter, plan.count_scatter):
            indices = arena.message_indices(slots, width)
            left = before.messages.at[indices].get(mode="fill", fill_value=0.)
            right = proposal.messages.at[indices].get(mode="fill", fill_value=0.)
            error = jnp.maximum(error, jnp.max(jnp.abs(right - left)))
    for field in ("g_eta", "g_lam", "ef_eta"):
        old = getattr(before, field)
        if old.size:
            error = jnp.maximum(error, jnp.max(jnp.abs(getattr(proposal, field) - old)))
    return error, agrees
