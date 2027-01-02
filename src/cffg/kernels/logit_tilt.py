"""Conditional shifted-Jensen bound for a softmax of additive discrete inputs.

For child y use q(x|y) = product_j d_j(x_j) exp(u_j(x_j)), with each
factor normalized. The optimum over shifts and conditional beliefs obeys
the same stationarity equations as minimizing

    G_y(u) = log sum_x d(x) exp(2 sum_j u_j(x_j)) / p(y|x).

In particular exp(-G_y) <= E_d p(y|x) by Cauchy-Schwarz. The denominator
of the softmax is a sum of products, so every coordinate and all the
conditional marginals cost polynomial space. See D19 for the node energy,
descent bound, implicit derivatives and support convention.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.kernels.contracts import ExecutionDelta
from cffg.kernels.ef import NEG


class Conditional(NamedTuple):
    tilt: jax.Array
    cost: jax.Array
    residual: jax.Array
    status: jax.Array


def _linear_solve(linear, rhs):
    return jnp.linalg.solve(jax.jacfwd(linear)(jnp.zeros_like(rhs)), rhs)


def conditional(d, shifts, offset, *, max_iters=None):
    """Solve one child label with [parent, level, competing label] offsets.

    Gauge fixing makes every active d_j exp(u_j) a probability vector.
    Missing levels have identity equations. Their outgoing message is the
    analytic continuation of the unnormalized coordinate, never q / 0.
    """
    parents = d.shape[0]
    active = jnp.isfinite(d)
    eps = jnp.finfo(d.dtype).eps
    budget = 512 + 16*parents if max_iters is None else max_iters

    def normalize(u):
        return u - logsumexp(d + u, axis=1, keepdims=True)

    def masked(u):
        return jnp.where(active, u, 0.)

    def evaluate(u):
        moments = logsumexp((d + 2*u)[..., None] + shifts, axis=1)
        logits = offset + moments.sum(axis=0)
        # Remove this parent before optimizing its entire probability vector.
        target = -logsumexp(shifts + (logits - moments)[:, None, :], axis=-1)
        return logsumexp(logits), normalize(target)

    def norm(u):
        return jnp.max(jnp.abs(u))

    def tolerance(u):
        # Gauge normalization loses absolute accuracy with log-odds amplitude.
        return 64 * eps * (1 + norm(u))

    def residual(u):
        return u - masked(evaluate(u)[1])

    # The pointwise Hölder minorant is a feasible starting conditional.
    start = masked(normalize(-logsumexp(offset + parents * shifts, axis=-1) / parents))
    score, target = evaluate(start)
    delta = masked(target) - start
    floor = 1 / (2 * parents)  # Guaranteed parallel descent by Hölder.
    zero = jnp.zeros_like(start)

    def running(state):
        i, u, cost, step, _, _ = state
        error = norm(step)
        return (i < budget) & jnp.isfinite(cost + error) & (error > tolerance(u))

    def update(state):
        i, u, cost, step, last, change = state
        # A secant estimate accelerates well-scaled rows. Always check the
        # actual bound, halving an unsafe estimate down to the proven step.
        curvature = jnp.vdot(last, change)
        scale = jnp.vdot(last, last) / jnp.where(curvature > 0, curvature, 1.)
        # Do not amplify the uncertainty of a near-flat secant beyond
        # half the working precision. Backtracking still tests the score.
        length = jnp.where(curvature > 0, jnp.clip(scale, floor, 1/jnp.sqrt(eps)), 1.)

        def trial(rate):
            next_u = masked(normalize(u + rate * step))
            value, aim = evaluate(next_u)
            return rate, next_u, value, masked(aim) - next_u

        def backtrack(candidate):
            rate, _, value, _ = candidate
            # Roundoff in the sum of parent log moments is not progress.
            slack = 4 * eps * (parents + jnp.abs(cost))
            return (rate > floor) & (~jnp.isfinite(value) | (value > cost + slack))

        _, v, new_cost, new_step = jax.lax.while_loop(
            backtrack, lambda candidate: trial(jnp.maximum(floor, .5 * candidate[0])),
            trial(length),
        )
        return i+1, v, new_cost, new_step, v-u, step-new_step

    _, u, *_ = jax.lax.while_loop(
        running, update, (jnp.int32(0), start, score, delta, zero, zero)
    )
    # Differentiate a stationary branch rather than the line search.
    u = jax.lax.custom_root(lambda a: residual(a.reshape(d.shape)).ravel(),
                            jax.lax.stop_gradient(u.ravel()),
                            lambda _, a: a, _linear_solve).reshape(d.shape)
    cost, target = evaluate(u)
    error = norm(u - masked(target))
    finite = jnp.isfinite(cost) & jnp.isfinite(error) & jnp.isfinite(target).all()
    status = jnp.where(~finite, 2, jnp.where(error <= tolerance(u), 0, 1))
    return Conditional(jnp.where(active, u, target), cost, error, status)


def _fit(incoming, params, cards, max_iters=None):
    """Return child log beliefs and all normalized conditional tilts."""
    size, widths = cards[0], cards[1:]
    width = max(widths)
    valid = np.arange(width)[None, :] < np.asarray(widths)[:, None]
    columns = np.cumsum((0, *widths[:-1]))[:, None] + np.arange(width)
    weights = params["weights"][:, :, np.where(valid, columns, 0)]
    offsets = params["bias"]
    d = incoming[:, 1:, :width]
    d = jnp.where((d == NEG) | ~valid, -jnp.inf, d)
    d = jax.nn.log_softmax(d, axis=-1)
    evidence = incoming[:, 0, :size]
    evidence = jnp.where(evidence == NEG, -jnp.inf, evidence)

    def member(prior, w, b):
        def child(wy, by):
            return conditional(prior, jnp.moveaxis(w - wy, 0, -1), b - by, max_iters=max_iters)
        return jax.vmap(child)(w, b)

    result = jax.vmap(member)(d, weights, offsets)
    child = jax.nn.log_softmax(evidence - result.cost, axis=-1)
    return child, d, result


def update(incoming, params, cards, width, reduction, *, max_iters=None):
    """The same tilted evidence gives both parent and child messages."""
    child, _, fit = _fit(incoming, params, cards, max_iters)
    parents = logsumexp(child[..., None, None] + fit.tilt, axis=1)
    mask = np.arange(parents.shape[-1])[None, :] < np.asarray(cards[1:])[:, None]
    parents = jax.nn.log_softmax(jnp.where(mask, parents, -jnp.inf), axis=-1)
    out = jax.nn.log_softmax(-fit.cost, axis=-1)[:, None, :]

    def pad(value):
        return jnp.pad(value, ((0, 0), (0, 0), (0, width-value.shape[-1])), constant_values=NEG)

    values = jnp.concatenate((pad(out), pad(jnp.where(mask, parents, NEG))), axis=1)
    return ExecutionDelta(values, fit.residual.max(axis=1), fit.status.max(axis=1))


def energy(incoming, params, cards):
    """Local upper bound including all negative node entropies, before edge corrections."""
    child, d, fit = _fit(incoming, params, cards)
    q = jnp.exp(d[:, None] + fit.tilt)
    cavity = (q * jnp.where(jnp.isneginf(d), 0., d)[:, None]).sum(axis=(-1, -2))
    return (jnp.exp(child) * (jnp.where(jnp.isneginf(child), 0., child) + fit.cost + cavity)).sum(1)


def log_joint(incoming, params, cards, roles=None):
    """Expand only requested marginals. Pair reads never build the full joint."""
    child, d, fit = _fit(incoming, params, cards)
    roles = tuple(range(len(cards))) if roles is None else roles
    table = child
    for role in roles:
        if role:
            i, k = role-1, cards[role]
            logq = d[:, None, i, :k] + fit.tilt[:, :, i, :k]
            table = table[..., None] + logq.reshape(child.shape + (1,)*(table.ndim-2) + (k,))
    if 0 not in roles:
        return logsumexp(table, axis=1)
    return jnp.moveaxis(table, 1, 1 + roles.index(0))
