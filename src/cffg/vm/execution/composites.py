"""Explicit Dirichlet and P-substitution local message owners."""

import jax
import jax.numpy as jnp

from cffg.kernels import efrules, gaussian_preference, hybrid_gfe, interior_gfe, predictive_discrete, rules
from cffg.compiler.compiled import NEG, DirichletGroupPlan, GfePlan, GfeTmPlan, HybridGfePlan
from cffg.kernels.contracts import (
    DirichletMessages,
    ExecutionDelta,
    GaussianMessage,
    GfeMessages,
    HybridMessages,
    TransitionMessages,
)
from cffg.vm.execution.parameters import GfeParameters, HybridParameters
from cffg.vm.execution.transport import _disc_both, _disc_rows
from cffg.compiler.goal_parameters import pooled_prediction


def dirichlet_statistics(arena, messages):
    """Gather old structural beliefs once, then pool counts across all readers.

    A reader owns its structural entropy. Only the first reader of each tree
    also owns the parameter term, even away from a coordinate fixed point.
    """
    incoming, raw, beliefs, owners = {}, {}, {}, {}
    for g in arena.dirichlet_groups:
        both = _disc_both(arena, messages, g.gather_both, g.cards)
        incoming[g.name] = both
        local, beliefs[g.name] = rules.dirichlet_counts(g.type, both, g.cards)
        raw[g.name] = local.reshape(len(g.members), g.param_size)
        owners[g.name] = jnp.ones(len(g.members), dtype=bool)
    counts = dict(raw)
    for pool in arena.dirichlet_ties:
        pooled = pooled_prediction(pool, raw)
        for group in pool.group_rows:
            name, rows = group
            rows = jnp.asarray(rows)
            if getattr(group, "active", None) is not None:
                rows = jnp.where(group.active, rows, len(counts[name]))
            counts[name] = counts[name].at[rows].set(pooled)
            owners[name] = owners[name].at[rows].set(False)
        first, rows = pool.group_rows[0]
        owners[first] = owners[first].at[rows[0]].set(True)
    for g in arena.dirichlet_groups:
        table = counts[g.name].reshape(len(g.members), *g.param_shape)
        yield g, incoming[g.name], table, beliefs[g.name], owners[g.name]


def execute_dirichlet(
    plan: DirichletGroupPlan, incoming_both: jax.Array, prior: jax.Array, counts=None
) -> ExecutionDelta[DirichletMessages]:
    outgoing, counts = rules.dirichlet_vmp_update(
        plan.type, incoming_both, prior, plan.cards, max(plan.cards), counts=counts
    )
    return ExecutionDelta(DirichletMessages(outgoing, prior, counts))


def gfe_inputs(arena, plan, messages):
    """Gather all local cavities in declaration order for updates and energy."""
    ko, ki = plan.cards[:2]
    incoming = (_disc_rows(arena, messages, plan.gather_z, plan.cards[1:]) if plan.channel_keys
                else messages[arena.message_indices(plan.gather_z, ki)])
    counts = messages[arena.message_indices(plan.goal_count_scatter, ko)] if plan.goal_learned else None
    parent = messages[arena.message_indices(plan.gather_w, plan.parent_card)] if plan.parent_card else None
    return incoming, counts, parent


def joint_prediction(plan, incoming, params, goal_counts, parent):
    """Evaluate the same predictive law for transport and the composite ledger."""
    if plan.channel_keys:
        log_goal = params.log_goal
        if plan.goal_learned:
            counts = efrules.DIRICHLET.posterior(params.goal_prior, goal_counts)
            log_goal = rules.dirichlet_expected_log(counts)
        return predictive_discrete.batch_stats(incoming, params.channel, log_goal, parent, plan.cards[1:])
    return interior_gfe.batch_stats(params.channel, params.log_goal, incoming, parent)


def execute_gfe(
    plan: GfePlan,
    incoming: jax.Array,
    params: GfeParameters,
    goal_counts: jax.Array | None = None,
    *, widths=None, parent=None,
) -> ExecutionDelta[GfeMessages]:
    """One composite's messages and fresh contribution to a shared goal.

    The caller pools contributions across all groups before damping. A local
    executor must not finalize a parameter shared with another composite.
    """
    if plan.parent_card or plan.channel_keys:
        result = joint_prediction(plan, incoming, params, goal_counts, parent)
        return ExecutionDelta(
            GfeMessages(result.to_state, result.prediction, params.goal_prior,
                        jnp.exp(result.prediction) if plan.goal_learned else None,
                        result.to_parent if plan.parent_card else None),
            result.solve.residual, result.solve.status,
        )
    if plan.goal_learned:
        if plan.mu3:
            support = jnp.any(params.mean > 0, axis=2)
        elif plan.learned:
            support = jnp.any(params.channel > 0, axis=2)
        else:
            support = jnp.any(params.channel != NEG, axis=2)
        posterior = efrules.DIRICHLET.posterior(params.goal_prior, goal_counts)
        # Excluded rows must not form zero times trigamma(tiny) in reverse mode.
        safe = jnp.where(support, posterior, 1.0)
        log_goal = jnp.where(support, rules.dirichlet_expected_log(safe), 0.0)
    else:
        log_goal = params.log_goal
    if plan.mu3:
        latent, prediction, residual, status = rules.gfe_update_stats(
            incoming,
            params.mean,
            params.column_entropy,
            log_goal,
            max(plan.cards),
            return_diagnostics=True,
        )
    else:
        latent, prediction, residual, status = rules.gfe_update(
            incoming,
            params.channel,
            log_goal,
            max(plan.cards),
            learned=plan.learned,
            return_diagnostics=True, widths=widths,
        )
    goal_prediction = (
        jnp.exp(prediction[..., : plan.cards[0]]) if plan.goal_learned else None
    )
    return ExecutionDelta(
        GfeMessages(latent, prediction, params.goal_prior, goal_prediction),
        residual,
        status,
    )


def execute_transition_gfe(
    plan: GfeTmPlan,
    destination: jax.Array,
    source: jax.Array,
    selector: jax.Array,
    channel: jax.Array,
) -> ExecutionDelta[TransitionMessages]:
    to_out, to_in, to_selector, residual, status = rules.gfe_tm_update(
        source,
        selector,
        destination,
        channel,
        max(plan.cards),
        learned=plan.learned,
        return_diagnostics=True,
    )
    return ExecutionDelta(
        TransitionMessages(to_out, to_in, to_selector), residual, status
    )


def hybrid_inputs(plan, selector, eta, precision, params):
    """One shape and role contract for the sweep, ledger and bounds."""
    def row(index):
        d = plan.dims[index]
        return eta[:, index, :d], precision[:, index, :d, :d]

    channel = params.channel
    if plan.type == "gaussian_mixture_linear":
        sensor = (*row(1), channel.matrix, channel.offset)
    else:
        sensor = (channel.mean,)
    parent = None
    if plan.preference != "fixed":
        previous = row(0) if plan.preference == "factorized" else None
        parent = gaussian_preference.Parent(params.goal_matrix, *row(-1), previous)
    return selector, *sensor, channel.precision, params.goal_mean, params.goal_precision, parent


def execute_hybrid_gfe(
    plan: HybridGfePlan,
    selector: jax.Array,
    eta: jax.Array,
    precision: jax.Array,
    params: HybridParameters,
) -> ExecutionDelta[HybridMessages]:
    args = hybrid_inputs(plan, selector, eta, precision, params)
    if plan.type == "gaussian_mixture_linear":
        to_selector, *messages, residual, status = hybrid_gfe.linear_update(*args)
    else:
        to_selector, *messages, residual, status = hybrid_gfe.prior_update(*args)
    gaussian = tuple(GaussianMessage(e, l) for e, l in zip(messages[::2], messages[1::2], strict=True))
    return ExecutionDelta(HybridMessages(to_selector, gaussian), residual, status)
