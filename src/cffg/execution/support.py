"""The exact log-zero predicate shared by local rules and support checks."""

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiled import NEG, ConstraintPlan, GroupPlan
from cffg.execution.parameters import ConstraintParameters


def host_log_support(values: np.ndarray) -> np.ndarray:
    """Recognize the sentinel before widening or summing native log values."""
    values = np.asarray(values)
    return (values != np.asarray(NEG, dtype=values.dtype)) & ~np.isneginf(values)


def log_support(values: jax.Array) -> jax.Array:
    """Message storage uses the finite sentinel. Finiteness is checked separately."""
    return values != jnp.asarray(NEG, dtype=values.dtype)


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
    from cffg.kernel_runtime import discrete_potential

    potential = discrete_potential(plan, params)
    support = log_support(potential) & ~jnp.isneginf(potential)
    for role, card in enumerate(plan.cards):
        shape = [n] + [1] * len(plan.cards)
        shape[1 + role] = card
        support = support & incoming[role].reshape(shape)
    return empty(jnp.any(support.reshape(n, -1), axis=-1))


def constraint_zero_support(
    plan: ConstraintPlan,
    incoming: tuple[jax.Array, ...],
    params: ConstraintParameters,
) -> jax.Array:
    """Whether no legal tuple has an exactly supported value on every port."""
    return ~constraint_supported(plan.type, plan.cards, incoming, params)


def constraint_supported(kind, cards, incoming, params):
    """Local feasibility under live domains, shared with the host evidence proof."""
    if kind in ("exactly_k", "at_most_k"):
        # Binary choices give a contiguous interval of feasible counts.
        rows = jnp.stack(incoming)
        lower = jnp.sum(~rows[:, 0])
        enough = lower <= params.threshold
        if kind == "exactly_k":
            enough &= params.threshold <= jnp.sum(rows[:, 1])
        return enough & jnp.any(rows, axis=1).all()

    if kind == "table":
        allowed = jnp.ones(params.table.shape[0], dtype=bool)
        for role, support in enumerate(incoming):
            values = params.table[:, role]
            allowed &= (values >= 0) & (values < cards[role]) & support[values]
        return allowed.any()

    # Compiler admission bounds the shared cardinality to ten. Reachability
    # tracks precisely which subsets can be assigned to successive ports.
    card = cards[0]
    subsets = jnp.arange(1 << card, dtype=jnp.int32)
    bits = 1 << jnp.arange(card, dtype=jnp.int32)
    contains = (bits[:, None] & subsets) != 0
    previous = bits[:, None] ^ subsets

    def include(reachable, support):
        assigned = contains & reachable[previous] & support[:, None]
        return assigned.any(axis=0), None

    empty = subsets == 0
    reachable, _ = jax.lax.scan(include, empty, jnp.stack(incoming))
    return reachable.any()


def damp_messages(old, proposal, damp):
    """Interpolate log weights on common support and adopt changed support exactly."""
    common = log_support(old) & log_support(proposal)
    mixed = damp * old + (1.0 - damp) * proposal
    return jnp.where(common & jnp.isfinite(old) & jnp.isfinite(proposal), mixed, proposal)
