"""Registered local updates shared by flat and register-carried transport."""

from collections.abc import Callable, Mapping

import jax
import numpy as np

from cffg.kernels import efrules, runtime as kernel_runtime, registry as kernels
from cffg.kernels._immutable import FrozenArray
from cffg.compiler.compiled import EfGroupPlan, GaussGroupPlan, GroupPlan
from cffg.kernels.contracts import ExecutionDelta, GaussianMessage, HybridMessages

type Parameters = Mapping[str, jax.Array]
type Rows = jax.Array | np.ndarray | FrozenArray | None
type GaussianMessages = tuple[GaussianMessage, ...]


def execute_discrete(
    plan: GroupPlan,
    incoming: jax.Array,
    params: Parameters,
    reduction: Callable[..., jax.Array],
) -> ExecutionDelta[jax.Array]:
    return kernel_runtime.discrete_update(plan, incoming, params, reduction)


def execute_gaussian(
    plan: GaussGroupPlan,
    eta: jax.Array,
    precision: jax.Array,
    params: Parameters,
    observation: jax.Array | None = None,
    mask: jax.Array | None = None,
) -> ExecutionDelta[GaussianMessages | HybridMessages]:
    delta = kernel_runtime.gaussian_update(
        plan, eta, precision, params, observation, mask
    )
    if isinstance(delta.outgoing, HybridMessages):
        return delta
    return ExecutionDelta(
        tuple(GaussianMessage(e, p) for e, p in delta.outgoing),
        delta.residual, delta.status, delta.failure_reason,
    )


def ef_parameters(
    plan: EfGroupPlan, params: Parameters, rows: Rows = None
) -> dict[str, jax.Array]:
    if plan.type == "equality":
        return {}
    kernel = kernels.KERNELS[plan.type]
    return {
        key: params[f"{plan.name}:{key}"]
        if rows is None
        else params[f"{plan.name}:{key}"][rows]
        for key in kernel.param_keys
    }


def execute_ef(
    plan: EfGroupPlan,
    incoming: jax.Array,
    params: Parameters,
    observation: jax.Array | None = None,
    mask: jax.Array | None = None,
) -> ExecutionDelta[jax.Array]:
    if plan.type == "equality":
        outgoing = efrules.equality_messages(incoming)
    else:
        outgoing = kernels.KERNELS[plan.type].message(
            incoming, params, observation, mask
        )
    return ExecutionDelta(outgoing)
