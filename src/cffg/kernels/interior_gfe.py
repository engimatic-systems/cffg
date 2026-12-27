"""Expectation substitution with a factorized categorical preference parent.

The interior observation edge is absorbed once. The two neighboring
marginals remain separate, including when both inputs have exact zeros.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from cffg.kernels.ef import NEG, log_support
from cffg.kernels.rules import GfeSolveResult, _fixed_stats


class InteriorStats(NamedTuple):
    solve: GfeSolveResult
    parent: jax.Array
    to_state: jax.Array
    to_parent: jax.Array
    prediction: jax.Array
    terms: jax.Array
    feasible: jax.Array


def compatible(log_a, log_c, d, e, *, xp=jnp):
    """All outcomes of a supported channel column must survive under a preference."""
    live = log_support(log_a).astype(xp.int32)
    excluded = (~log_support(log_c)).astype(xp.int32)
    conflict = xp.swapaxes(live, -1, -2) @ excluded
    return (conflict == 0) & log_support(d)[..., :, None] & log_support(e)[..., None, :]


def _normalize(values, mask):
    live = jnp.where(mask, values, -jnp.inf)
    centered = live - jnp.max(live)
    return jnp.where(mask, centered - logsumexp(centered), NEG)


def _center(values, mask):
    return jnp.where(mask, values - jnp.where(mask, values, 0).sum() / mask.sum(), 0)


def _linear_solve(linear, rhs):
    return jnp.linalg.solve(jax.jacfwd(linear)(jnp.zeros_like(rhs)), rhs)


def interior_stats(log_a, log_c, log_d, log_e, max_iters=512):
    """Minimize on compatible support faces, differentiating a stationary branch.

    Eliminate w analytically. In the z coordinates the entropy and predictive
    entropy together are 2-smooth relative to negative entropy by data
    processing, and the eliminated log partition enters with negative sign.
    A half mirror step therefore descends even without local convexity.
    """
    ok = compatible(log_a, log_c, log_d, log_e)
    feasible = ok.any()
    # Keep the arithmetic defined on an empty lane of a batched solve. The
    # caller receives empty masks and handles support separately from status.
    ok = ok.at[0, 0].set(ok[0, 0] | ~feasible)
    first = jnp.argmax(ok.any(axis=0))
    d = _normalize(jnp.where(feasible, log_d, 0.), ok.any(axis=1))
    e = _normalize(jnp.where(feasible, log_e, 0.), ok.any(axis=0))
    a, h = _fixed_stats(log_a)
    c = jnp.where(log_support(log_c), log_c, 0.)
    eps = jnp.finfo(d.dtype).eps
    ns, nw = ok.shape

    def evaluate(u, rows, cols):
        lz = _normalize(d + u, rows)
        # Keep finite rare log predictions even if the probability underflows.
        support = log_support(log_a) & rows[None, :]
        active = support.any(axis=1)
        joint = jnp.where(support, log_a + lz[None, :], -jnp.inf)
        lr = logsumexp(jnp.where(active[:, None], joint, 0.), axis=1)
        lr = jnp.where(active, lr, NEG)
        z, r = jnp.exp(lz), jnp.exp(lr)
        to_w = c.T @ r
        lw = _normalize(e + to_w, cols)
        w = jnp.exp(lw)
        to_z = a.T @ (c @ w - jnp.where(active, lr, 0.)) - h
        terms = jnp.stack((-w @ to_w, z @ h + r @ lr, z @ lz, w @ lw))
        return u - _center(to_z, rows), z, w, to_z, to_w, lr, terms

    def candidate(seed):
        # Each seed closes one row or column to a maximal compatible rectangle.
        # Dense problems only need contrasting preference starts.
        j = jnp.clip(seed - 1, 0, nw-1)
        i = jnp.clip(seed - nw - 1, 0, ns-1)
        j = jnp.where((seed == 0) | ~ok[:, j].any(), first, j)
        by_row = (seed > nw) & ok[i].any()
        rows = jnp.where(by_row, jnp.all(~ok[i] | ok, axis=1), ok[:, j])
        cols = jnp.where(by_row, ok[i], jnp.all(~rows[:, None] | ok, axis=0))
        tilt = a.T @ c[:, j] - h
        u0 = jnp.where((seed == 0) | by_row, 0., _center(tilt, rows))

        def residual(u):
            return evaluate(u, rows, cols)[0]

        def running(state):
            n, u, delta = state
            norm = jnp.max(jnp.abs(delta))
            # Centering a log ratio loses precision relative to its amplitude.
            tol = 64 * eps * (1 + jnp.max(jnp.abs(u)))
            return (n < max_iters) & jnp.isfinite(norm) & (norm > tol)

        def step(state):
            n, u, delta = state
            u = u - .5 * delta
            return n + 1, u, residual(u)

        count, u, delta = jax.lax.while_loop(running, step, (jnp.int32(0), u0, residual(u0)))
        _, z, w, _, _, _, parts = evaluate(u, rows, cols)
        energy = parts.sum() - z @ d - w @ e
        score = jnp.where(jnp.isfinite(energy) & jnp.isfinite(delta).all(), energy, jnp.inf)
        return score, u, rows, cols, count

    def prefer(seed, best):
        trial = candidate(seed)
        return jax.tree.map(lambda x, y: jnp.where(trial[0] < best[0], x, y), trial, best)

    rectangular = jnp.all(ok == (ok.any(axis=0)[None, :] & ok.any(axis=1)[:, None]))
    starts = 1 + nw + jnp.where(rectangular, 0, ns)
    chosen = jax.lax.fori_loop(1, starts, prefer, candidate(0))
    _, root, rows, cols, n = jax.tree.map(jax.lax.stop_gradient, chosen)

    def stationarity(u):
        return evaluate(u, rows, cols)[0]

    # The centered correction has an identity equation in the gauge and on
    # inactive coordinates. No ridge or derivative through the search path.
    root = jax.lax.custom_root(stationarity, root, lambda _, u: u, _linear_solve)
    delta, z, w, rho, parent, lr, terms = evaluate(root, rows, cols)
    residual = jnp.max(jnp.abs(delta))
    tol = 64 * eps * (1 + jnp.max(jnp.abs(root)))
    finite = jnp.isfinite(residual) & jnp.isfinite(terms.sum())
    for value in (log_d, log_e, log_a, log_c):
        finite &= jnp.isfinite(value).all()
    status = jnp.where(~finite, 2, jnp.where(residual <= tol, 0, 1))
    solve = GfeSolveResult(jnp.where(feasible, z, 0.), status, n, residual)
    return InteriorStats(solve, jnp.where(feasible, w, 0.), jnp.where(feasible, _normalize(rho, rows), NEG),
                         jnp.where(feasible, _normalize(parent, cols), NEG), jnp.where(feasible, lr, NEG),
                         terms, feasible)


batch_stats = jax.vmap(interior_stats)
