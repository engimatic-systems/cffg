"""D05 expectation substitution through compact D19 conditionals.

The common natural parameter b has one coordinate per outcome, irrespective
of parent count. For a column a(X) and cavities d the joint stationary family
is q_b(X) proportional to d(X) exp(a(X) . b - H(a(X))). Two contractions
suffice: prediction during the solve and one final marginalization. Stream
over disjoint blocks of input coordinates without storing their outer product.
"""

from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.kernels.ef import NEG, log_support
from cffg.kernels.interior_gfe import InteriorStats, _center, _linear_solve, _normalize
from cffg.kernels.multiparent_discrete import _add_logs, _cdf, _extend_max, _logs, _noisy_supported, _sum_logs
from cffg.kernels.rules import GfeSolveResult


class _Block(NamedTuple):
    labels: np.ndarray
    log_d: jax.Array
    scores: jax.Array
    cumulative: jax.Array | None


def possible(inputs, params, allowed, *, xp=jnp, model_only=False):
    """Existence of one supported column and one compatible preference.

    For a maximum, fix a threshold t. Each selected source must avoid
    forbidden levels at or above t, and one must never go below t. These
    conditions are necessary at the greatest selected source minimum and
    sufficient at any t. Original-model overlap only needs one common level.
    """
    if "leak" not in params:
        valid = xp.stack([row.any(axis=1) for row in inputs]).all(axis=0)
        ok = (xp.any if model_only else xp.all)(allowed, axis=1)
        return valid & ok.any(axis=1)

    if model_only:
        supports = [allowed.any(axis=2), *inputs]
        return _noisy_supported(supports, params, tuple(x.shape[1] for x in supports), xp=xp)
    leak = log_support(params["leak"])
    causes = log_support(params["causes"])
    possible = xp.ones_like(allowed, dtype=bool)
    witness = xp.zeros_like(allowed, dtype=bool)
    offset = 0
    for row in (None, *inputs):
        if row is None:
            table = leak[:, :, None]
        else:
            table = causes[:, :, offset:offset+row.shape[1]]
            offset += row.shape[1]
        forbidden = table[..., None] & ~allowed[:, :, None, :]
        safe = xp.cumsum(forbidden[:, ::-1], axis=1)[:, ::-1] == 0
        if row is not None:
            safe &= row[:, None, :, None]
        above = xp.cumsum(table, axis=1) == table
        possible &= safe.any(axis=2)
        witness |= (safe & above[..., None]).any(axis=2)
    return (possible & witness).any(axis=(1, 2))


def _partition(widths):
    """Keep the final axis vectorized. No block contains every input."""
    end = len(widths)
    reverse = []
    while end:
        start = end - 1
        # Split even a small likelihood across at least two blocks. A single
        # large role occupies its own block without a padded size limit.
        minimum = 0 if reverse else 1
        while start > minimum and prod(widths[start-1:end]) <= 256:
            start -= 1
        reverse.append((start, end))
        end = start
    return reversed(reverse)


def _blocks(d, params, widths):
    offsets = np.cumsum((0, *widths[:-1]))
    ordinal = "leak" in params
    if ordinal:
        inputs = _logs(params["causes"]).T
        initial = _logs(params["leak"])
    else:
        inputs = params["weights"].T
        inputs = inputs - inputs[:, :1]
        initial = params["bias"] - params["bias"][0]
    result = []
    for start, end in _partition(widths):
        shape = widths[start:end]
        labels = np.indices(shape, dtype=np.int32).reshape(len(shape), -1)
        ld = d[np.arange(start, end)[:, None], labels].sum(0)
        values = inputs[labels + offsets[start:end, None]]
        if ordinal:
            if start == 0:
                seed = jnp.broadcast_to(initial, values.shape[1:])
            else:
                seed, values = values[0], values[1:]
            scores = jax.lax.scan(_extend_max, seed, values)[0]
            cumulative = _cdf(scores)
        else:
            scores = values.sum(0) + (initial if start == 0 else 0)
            cumulative = None
        result.append(_Block(labels, ld, scores, cumulative))
    return result


def _join(left, a, b, values):
    if left is None:
        return a, b
    if b is None:
        return left + a, None
    # Both partial maxima must be below the threshold. Assign ties to
    # the left PMF, preserving tiny probabilities without CDF differences.
    below = jnp.concatenate((jnp.full_like(values[..., :1], -jnp.inf), values[..., :-1]), -1)
    return _add_logs(left + b, below + a), values + b


def _contract(blocks, b, allowed, *, log_z=None):
    """Log predictive masses and, on the final pass, input masses and ambiguity."""
    final = log_z is not None
    empty = jnp.full_like(b, -jnp.inf)

    def visit(level, left, cdf, prior):
        block = blocks[level]
        if level == len(blocks)-1:
            mass, _ = _join(left, block.scores, block.cumulative, cdf)
            log_a = jax.nn.log_softmax(mass, axis=1)
            live = ~jnp.isneginf(log_a)
            a = jnp.exp(log_a)
            h = -(a * jnp.where(live, log_a, 0.)).sum(1)
            score = prior + block.log_d + a @ b - h
            q = jnp.where(jnp.all(~live | allowed, axis=1), score, -jnp.inf)
            log_r = _sum_logs(log_a + q[:, None], axis=0)
            return (log_r, (q,), jnp.exp(q-log_z) @ h) if final else log_r

        def accumulate(i, carry):
            values = block.cumulative[i] if block.cumulative is not None else None
            x, prefix = _join(left, block.scores[i], values, cdf)
            row = visit(level+1, x, prefix, prior + block.log_d[i])
            if not final:
                return _add_logs(carry, row)
            r, marginals, ambiguity = carry
            lr, suffix, entropy = row
            current = marginals[0].at[i].set(_sum_logs(lr, axis=0))
            tail = tuple(map(_add_logs, marginals[1:], suffix))
            return _add_logs(r, lr), (current, *tail), ambiguity + entropy

        if final:
            marginals = tuple(jnp.full_like(part.log_d, -jnp.inf) for part in blocks[level:])
            init = (empty, marginals, jnp.zeros((), b.dtype))
        else:
            init = empty
        return jax.lax.fori_loop(0, len(block.log_d), jax.checkpoint(accumulate), init)

    return visit(0, None, None, 0.)


def _backward(blocks, masses, d, widths):
    """Contract out the other inputs on the chosen face, removing each cavity once."""
    rows = []
    for block, values in zip(blocks, masses, strict=True):
        shape = widths[len(rows):len(rows)+len(block.labels)]
        for axis, width in enumerate(shape):
            matrix = jnp.moveaxis(values.reshape(shape), axis, 0).reshape(width, -1)
            q = _sum_logs(matrix, axis=1)
            rows.append(jnp.pad(q, (0, d.shape[1]-width), constant_values=-jnp.inf))
    q = jnp.stack(rows)
    live = ~jnp.isneginf(q)
    rho = jnp.where(live, q - jnp.where(live, d, 0.), -jnp.inf)
    msg = jnp.where(live, rho - _sum_logs(rho, axis=1, keepdims=True), NEG)
    return jnp.exp(q), msg


def predictive_stats(log_d, params, log_c, log_e, widths, *, max_iters=512):
    """Stationary joint over inputs, factorized from the live preference parent.

    The D05 half mirror step in log q is affine in b. Eliminating the
    preference belief leaves the same data-processing descent guarantee.
    Diagnose the original centered fixed point, including the derivative
    of the preference response on a regular support face.
    """
    valid = np.arange(log_d.shape[1]) < np.asarray(widths)[:, None]
    d = jnp.where(valid, _logs(log_d), -jnp.inf)
    live = jnp.isfinite(d).any(axis=1, keepdims=True)
    d = jnp.where(live, jax.nn.log_softmax(jnp.where(live, d, 0.), axis=1), -jnp.inf)
    blocks = _blocks(d, params, widths)
    e = _logs(log_e)
    e = e - jnp.where(jnp.isfinite(e).any(), jnp.max(e), 0.)
    support = log_support(log_c)
    c = jnp.where(support, log_c, 0.)
    eps = jnp.finfo(d.dtype).eps

    def evaluate(b, allowed):
        raw = _contract(blocks, b, allowed)
        active = ~jnp.isneginf(raw)
        feasible = active.any()
        # Inactive lanes of a vmapped solve must retain finite arithmetic.
        log_z = logsumexp(jnp.where(feasible, raw, 0.))
        lr = jnp.where(active, raw-log_z, NEG)
        r = jnp.exp(lr)
        cols = jnp.all(~active[:, None] | support, axis=0) & jnp.isfinite(e)
        cols = cols.at[0].set(cols[0] | ~feasible)
        to_w = c.T @ r
        lw = _normalize(jnp.where(feasible, e, 0.) + to_w, cols)
        w = jnp.exp(lw)
        target = c @ w - jnp.where(active, lr, 0.)
        centered = _center(target, active.at[0].set(active[0] | ~feasible))
        delta = b - jnp.where(feasible, centered, 0.)
        score = r @ (b + lr) - log_z - logsumexp(jnp.where(cols, e + to_w, -jnp.inf))
        return delta, jnp.where(feasible, score, jnp.inf), log_z, lr, lw, to_w, cols, feasible

    def tolerance(b):
        # Subtracting the categorical gauge loses precision with log odds.
        return 64 * eps * (1 + jnp.max(jnp.abs(b)))

    def candidate(seed):
        j = jnp.maximum(0, seed-1)
        common = jnp.all(~jnp.isfinite(e)[None, :] | support, axis=1)
        allowed = jnp.where(seed == 0, common, support[:, j])
        allowed &= jnp.where(seed == 0, jnp.isfinite(e).any(), jnp.isfinite(e[j]))
        initial = jnp.where(seed == 0, 0., c[:, j])

        def running(state):
            n, b, delta, score = state
            error = jnp.max(jnp.abs(delta))
            return (n < max_iters) & jnp.isfinite(error + score) & (error > tolerance(b))

        def step(state):
            n, b, delta, _ = state
            b = b - .5 * delta
            change, cost = evaluate(b, allowed)[:2]
            return n + 1, b, change, cost

        change, cost = evaluate(initial, allowed)[:2]
        n, b, _, energy = jax.lax.while_loop(running, step, (jnp.int32(0), initial, change, cost))
        return jnp.where(jnp.isfinite(energy), energy, jnp.inf), b, allowed, n

    def prefer(seed, best):
        trial = candidate(seed)
        return jax.tree.map(lambda u, v: jnp.where(trial[0] < best[0], u, v), trial, best)

    count = len(e)+1 if len(e)>1 else 1
    chosen = jax.lax.fori_loop(1, count, prefer, candidate(0))
    _, root, allowed, n = jax.tree.map(jax.lax.stop_gradient, chosen)
    root = jax.lax.custom_root(lambda b: evaluate(b, allowed)[0], root, lambda _, u: u, _linear_solve)
    delta, _, log_z, lr, lw, to_w, cols, feasible = evaluate(root, allowed)
    _, masses, h = _contract(blocks, root, allowed, log_z=log_z)
    q, to_state = _backward(blocks, tuple(v-log_z for v in masses), d, widths)
    r, w = jnp.exp(lr), jnp.exp(lw)
    entropy = (q * jnp.where(jnp.isfinite(d), d, 0.)).sum() + r @ root - h - log_z
    terms = jnp.stack((-w @ to_w, h + r @ lr, entropy, w @ lw))
    error = jnp.max(jnp.abs(delta))
    finite = jnp.isfinite(error) & jnp.isfinite(terms).all()
    for value in (log_d, log_c, log_e, *params.values()):
        finite &= jnp.isfinite(value).all()
    status = jnp.where(~finite, 2, jnp.where(error <= tolerance(root), 0, 1))
    solve = GfeSolveResult(q, status, n, error)
    return InteriorStats(solve, jnp.where(feasible, w, 0.), to_state,
                         jnp.where(feasible, _normalize(to_w, cols), NEG), lr, terms, feasible)


def batch_stats(log_d, params, log_c, log_e, widths):
    if log_e is None:
        log_c = log_c[..., None]
        log_e = jnp.zeros((len(log_d), 1), dtype=log_d.dtype)
    return jax.vmap(lambda d, p, c, e: predictive_stats(d, p, c, e, widths))(log_d, params, log_c, log_e)
