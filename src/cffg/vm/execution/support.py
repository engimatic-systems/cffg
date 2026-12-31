"""The exact log-zero predicate shared by local rules and support checks."""

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiler.compiled import ConstraintPlan, GroupPlan
from cffg.kernels.ef import log_support
from cffg.kernels.interior_gfe import compatible
from cffg.kernels.predictive_discrete import possible
from cffg.vm.execution.parameters import ConstraintParameters
from cffg.vm.matching import has_injection
from cffg.kernels.runtime import discrete_potential


def host_log_support(values: np.ndarray) -> np.ndarray:
    """Recognize the sentinel before widening or summing native log values."""
    values = np.asarray(values)
    return log_support(values) & ~np.isneginf(values)


def discrete_zero_support(
    plan: GroupPlan,
    incoming: tuple[jax.Array, ...],
    params: dict[str, jax.Array],
) -> jax.Array:
    """Whether any local factor belief has empty exact support."""
    def empty(rows):
        if getattr(plan, "reserved", False):
            rows = rows | (plan.members < 0)
        return ~jnp.all(rows)

    if plan.type == "equality":
        joint = incoming[0]
        for support in incoming[1:]:
            joint = joint & support
        return empty(jnp.any(joint, axis=-1))
    if plan.kernel.binding.supported is not None:
        return empty(plan.kernel.binding.supported(incoming, params, plan.cards))
    n = len(plan.members)
    # Registered potentials also admit literal log zero.
    potential = discrete_potential(plan, params)
    support = log_support(potential) & ~jnp.isneginf(potential)
    for role, card in enumerate(plan.cards):
        shape = [n] + [1] * len(plan.cards)
        shape[1 + role] = card
        support = support & incoming[role].reshape(shape)
    return empty(jnp.any(support.reshape(n, -1), axis=-1))


def selector_zero_support(arena, messages, params, *, xp=jnp):
    """A zero-volume or universal event can rule out an entire selector label."""
    bad = xp.asarray(False)
    for group in arena.gauss_groups:
        if group.s_gather is None:
            continue
        incoming = messages[arena.message_indices(group.s_gather, 2)]
        local = {key: xp.asarray(params[path]) for key, path in group.parameter_paths}
        supported = group.kernel.binding.selector_support(local, xp)
        live = xp.any(supported & log_support(incoming) & ~xp.isneginf(incoming), axis=-1)
        if getattr(group, "reserved", False):
            live |= group.members < 0
        bad |= ~xp.all(live)
    return bad


def gfe_zero_support(arena, plan, messages, params, *, xp=jnp, model_only=False):
    """Distinguish a disjoint joint from failure of the substituted expectation."""
    if plan.channel_keys:
        inputs = [log_support(messages[arena.message_indices(plan.gather_z[:, i], k)])
                  for i, k in enumerate(plan.cards[1:])]
        channel = {key: xp.asarray(params[f"{plan.name}:{key}"]) for key in plan.channel_keys}
        if plan.goal_learned:
            allowed = xp.ones((len(inputs[0]), plan.cards[0], 1), dtype=bool)
        else:
            allowed = log_support(xp.asarray(params[plan.name + ":c"]))
            if plan.parent_card:
                e = messages[arena.message_indices(plan.gather_w, plan.parent_card)]
                allowed = allowed & log_support(e)[:, None, :]
            else:
                allowed = allowed[..., None]
        live = possible(inputs, channel, allowed, xp=xp, model_only=model_only)
        if getattr(plan, "reserved", False):
            live |= plan.members < 0
        return ~xp.all(live)
    if not plan.parent_card:
        if plan.goal_learned or not plan.learned or plan.mu3:
            return False
        # Proper Dirichlet columns give every outcome positive predictive
        # mass. A zero preference rules out every finite substituted belief,
        # even when the underlying factors share a possible outcome.
        allowed = log_support(xp.asarray(params[plan.name + ":c"]))
        live = (xp.any if model_only else xp.all)(allowed, axis=1)
        if getattr(plan, "reserved", False):
            live |= plan.members < 0
        return ~xp.all(live)
    d = messages[arena.message_indices(plan.gather_z, plan.cards[1])]
    e = messages[arena.message_indices(plan.gather_w, plan.parent_card)]
    a, c = xp.asarray(params[plan.name + ":A"]), xp.asarray(params[plan.name + ":c"])
    if model_only:
        # The original factors merely need one common outcome.
        za = xp.any(log_support(a) & log_support(d)[:, None], axis=2)
        wc = xp.any(log_support(c) & log_support(e)[:, None], axis=2)
        live = xp.any(za & wc, axis=1)
    else:
        live = xp.any(compatible(a, c, d, e, xp=xp), axis=(1, 2))
    if getattr(plan, "reserved", False):
        live |= plan.members < 0
    return ~xp.all(live)


def constraint_zero_support(
    plan: ConstraintPlan,
    incoming: tuple[jax.Array, ...],
    params: ConstraintParameters,
) -> jax.Array:
    """Whether no legal tuple has an exactly supported value on every port."""
    if plan.type in ("exactly_k", "at_most_k"):
        # Binary choices give a contiguous interval of feasible counts.
        rows = jnp.stack(incoming)
        lower = jnp.sum(~rows[:, 0])
        enough = lower <= params.threshold
        if plan.type == "exactly_k":
            enough &= params.threshold <= jnp.sum(rows[:, 1])
        return ~enough | ~jnp.any(rows, axis=1).all()

    if plan.type == "table":
        allowed = jnp.ones(params.table.shape[0], dtype=bool)
        for role, support in enumerate(incoming):
            values = params.table[:, role]
            allowed &= (values >= 0) & (values < plan.cards[role]) & support[values]
        return ~allowed.any()

    return ~has_injection(jnp.stack(incoming))


def damp_messages(old, proposal, damp):
    """Interpolate log weights on common support and adopt changed support exactly."""
    common = log_support(old) & log_support(proposal)
    mixed = damp * old + (1.0 - damp) * proposal
    return jnp.where(common & jnp.isfinite(old) & jnp.isfinite(proposal), mixed, proposal)
