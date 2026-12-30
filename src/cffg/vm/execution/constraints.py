"""Hard-constraint updates from explicit numerical threshold/table inputs."""

from collections.abc import Callable

import jax

import jax.numpy as jnp

from cffg.vm import assignment, csp
from cffg.kernels.ef import log_support
from cffg.kernels.failure_facts import FailureReason
from cffg.compiler.compiled import ConstraintPlan
from cffg.kernels.contracts import ExecutionDelta
from cffg.vm.execution.parameters import ConstraintParameters


def execute_constraint(
    plan: ConstraintPlan,
    incoming: jax.Array,
    params: ConstraintParameters,
    reduction: Callable[..., jax.Array],
) -> ExecutionDelta[jax.Array]:
    rule = csp.CONSTRAINT_MESSAGES[plan.type]
    if plan.type in ("exactly_k", "at_most_k"):
        outgoing = rule(
            incoming, plan.cards, max(plan.cards), reduction, k=params.threshold
        )
    elif plan.type == "table":
        outgoing = rule(
            incoming, plan.cards, max(plan.cards), reduction, table=params.table
        )
    else:
        outgoing = rule(incoming, plan.cards, max(plan.cards), reduction)
        if plan.cards[0] > assignment.MAX_WIDTH:
            support = log_support(incoming) & ~jnp.isneginf(incoming)
            wide = (assignment.cuts(support).sum(axis=1) > assignment.MAX_WIDTH).any()
            return ExecutionDelta(
                jnp.where(wide, jnp.zeros_like(outgoing), outgoing),
                status=jnp.where(wide, 2, 0).astype(jnp.int32)[None],
                failure_reason=jnp.asarray([FailureReason.ASSIGNMENT_WIDTH], jnp.int32),
            )
    return ExecutionDelta(outgoing)
