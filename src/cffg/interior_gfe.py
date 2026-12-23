"""Categorical P-substitution on a live edge, including its exact support face."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from cffg import rules
from cffg.compiled import NEG
from cffg.execution.support import log_support


class InteriorTerms(NamedTuple):
    latent: jax.Array
    outgoing: jax.Array
    structural: jax.Array
    epistemic: jax.Array
    state_negative_entropy: jax.Array
    residual: jax.Array
    status: jax.Array


def _normalized(logits, support):
    values = jnp.where(support, logits, -jnp.inf)
    values = jnp.where(support.any(), values, 0.)
    return jnp.where(support, jax.nn.log_softmax(values), NEG)


def _one(incoming, channel, entropy, downstream):
    outcomes = log_support(downstream) & ~jnp.isneginf(downstream)
    feasible = ~jnp.any((channel > 0) & ~outcomes[:, None], axis=0)
    live = feasible & log_support(incoming) & ~jnp.isneginf(incoming)
    # The reduced simplex chart uses a contiguous live prefix.
    order = jnp.argsort(~live, stable=True)
    width = jnp.maximum(live.sum(), 1)
    log_goal = jnp.where(outcomes, downstream, 0.)
    solved = rules._gfe_solve_result(
        channel[:, order], entropy[order], log_goal,
        jnp.where(live, incoming, 0.)[order], width=width,
    )
    q = jnp.zeros_like(incoming).at[order].set(solved.solution)
    y = channel @ q
    log_y = rules._safe_log(y)
    latent = _normalized(channel.T @ (log_goal - log_y) - entropy, feasible)
    outgoing = _normalized(log_y - log_goal, outcomes & (y > 0))
    info = y @ log_y + q @ entropy
    negative_h = q @ rules._safe_log(q)
    valid = live.any() & jnp.isfinite(info + negative_h)
    return InteriorTerms(latent, outgoing, jnp.where(valid, info + negative_h, jnp.inf),
                         info, negative_h, jnp.where(valid, solved.residual, jnp.inf),
                         jnp.where(valid, solved.status, 2))


evaluate = jax.vmap(_one)
