"""Fixed-capacity, mode-preserving Gaussian mixture reduction in JAX."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

NEG = -jnp.inf


class Bank(NamedTuple):
    logw: jax.Array  # -inf means exactly inactive
    mode: jax.Array
    mean: jax.Array  # (n,d)
    cov: jax.Array  # (n,d,d)


class Reduction(NamedTuple):
    bank: Bank
    local_cost_sum: jax.Array
    valid: jax.Array


def _logdet(v):
    if v.shape[-1] == 1:
        return jnp.log(v[..., 0, 0])
    l = jnp.linalg.cholesky(v)
    return 2 * jnp.log(jnp.diagonal(l, axis1=-2, axis2=-1)).sum(-1)


def _pairs(bank, i, j):
    w, mode, m, v = bank
    eligible = (mode[i] == mode[j]) & jnp.isfinite(w[i]) & jnp.isfinite(w[j])
    mass = jnp.logaddexp(w[i], w[j])
    # Only subtract finite masses, even in padded lanes.
    normal = jnp.where(eligible, mass, 0.0)
    alpha = jnp.where(eligible, jnp.exp(w[i] - normal), 0.0)
    beta = jnp.where(eligible, jnp.exp(w[j] - normal), 0.0)
    mean = alpha[:, None] * m[i] + beta[:, None] * m[j]
    delta = m[i] - m[j]
    spread = delta[:, :, None] * delta[:, None, :]
    cov = (
        alpha[:, None, None] * v[i]
        + beta[:, None, None] * v[j]
        + (alpha * beta)[:, None, None] * spread
    )
    cov = jnp.where(eligible[:, None, None], cov, jnp.eye(m.shape[-1], dtype=m.dtype))
    ld = _logdet(v)
    gap = _logdet(cov) - alpha * ld[i] - beta * ld[j]
    # A negative beyond cancellation error invalidates Jensen's inequality.
    eps = jnp.finfo(m.dtype).eps
    tol = 32 * eps * m.shape[-1] * (1 + jnp.abs(ld[i]) + jnp.abs(ld[j]))
    ok = jnp.all(~eligible | (jnp.isfinite(gap) & (gap >= -tol)))
    cost = jnp.where(eligible, 0.5 * jnp.exp(mass) * jnp.maximum(gap, 0), jnp.inf)
    k = jnp.argmin(cost)
    a, b = i[k], j[k]
    merged = Bank(
        w.at[a].set(mass[k]).at[b].set(NEG),
        mode,
        m.at[a].set(mean[k]),
        v.at[a].set(cov[k]),
    )
    return merged, cost[k], ok & jnp.isfinite(cost[k])


def reduce_bank(bank, capacity):
    """Pure JIT kernel. Check valid before using any returned payload."""
    w, mode, m, v = bank
    n, d = m.shape
    if (
        not 1 <= capacity <= n
        or w.shape != (n,)
        or mode.shape != (n,)
        or v.shape != (n, d, d)
    ):
        raise ValueError("bad capacity or bank dimensions")
    if not (
        w.dtype == m.dtype == v.dtype
        and jnp.issubdtype(w.dtype, jnp.floating)
        and jnp.issubdtype(mode.dtype, jnp.integer)
    ):
        raise TypeError("expected matched floating arrays and integer modes")
    active = jnp.isfinite(w)
    ok = jnp.all(active | jnp.isneginf(w)) & jnp.any(active)
    v = jnp.where(active[:, None, None], v, jnp.eye(d, dtype=v.dtype))
    m = jnp.where(active[:, None], m, 0.0)
    ok &= (
        jnp.all(jnp.isfinite(m))
        & jnp.all(v == v.swapaxes(-1, -2))
        & jnp.all(jnp.isfinite(_logdet(v)))
    )
    # Normalize after shifting to preserve common large offsets.
    shifted = w - jnp.where(ok, w.max(), 0.0)
    bank = Bank(shifted - jax.scipy.special.logsumexp(shifted), mode, m, v)
    ij = tuple(jnp.asarray(a) for a in np.triu_indices(n, 1))

    def step(_, state):
        b, total, good = state

        def merge():
            updated, cost, valid = _pairs(b, *ij)
            return updated, total + cost, valid

        return jax.lax.cond(
            good & (jnp.isfinite(b.logw).sum() > capacity), merge, lambda: state
        )

    total = jnp.zeros((), dtype=w.dtype)
    if capacity < n:
        bank, total, ok = jax.lax.fori_loop(0, n - capacity, step, (bank, total, ok))
    # Stable compaction. Never delete an entire live mode to meet capacity.
    index = jnp.argsort(~jnp.isfinite(bank.logw))[:capacity]
    result = Bank(*(a[index] for a in bank))
    ok &= (
        jnp.isfinite(total)
        & jnp.all(jnp.isfinite(result.mean))
        & jnp.all(jnp.isfinite(_logdet(result.cov)))
        & (
            jnp.abs(jax.scipy.special.logsumexp(result.logw))
            <= 32 * n * jnp.finfo(w.dtype).eps
        )
    )
    return Reduction(result, total, ok)


def checked(bank, capacity):
    result = reduce_bank(bank, capacity)
    if not bool(result.valid):
        raise ValueError("impossible support, insufficient capacity or invalid moments")
    return result
