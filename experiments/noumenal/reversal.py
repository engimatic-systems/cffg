"""Reversible tide benchmark. Every seed uses the same open-loop actions."""

import sys
from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import softmax

from .bank import Bank, reduce_bank
from .sensors import write

F = np.array([0.25, 0.85, 1.0])
DRIFT = np.array([0.0, 1.1, 2.2])
SD = np.array([0.2, 0.2, 0.3])
T = np.array([[0.9975, 0.0025], [0.0025, 0.9975]])
R = 0.3**2
ACTIONS = np.array([1, 0, 1, 0, 1, 1, 0, 2, 1, 0, 1, 0])
MODES = np.array([1] * 4 + [0] * 4 + [1] * 4)


def tape(seed):
    a, b = jax.random.split(jax.random.PRNGKey(seed))
    q, r = [np.asarray(jax.random.normal(k, ACTIONS.shape)) for k in (a, b)]
    x = [0.0]
    for u, s, e in zip(ACTIONS[:-1], MODES[:-1], q[:-1], strict=True):
        x.append(F[u] * x[-1] + DRIFT[u] * (2 * s - 1) + SD[u] * e)
    return np.array(x), np.array(x) + 0.3 * r


def reference(y, actions=ACTIONS):
    """Independent unpruned NumPy path tree. Move, measure, then switch."""
    w, m, v, s = np.array([0.5, 0.5]), np.zeros(2), np.full(2, 0.25), np.arange(2)
    values = []
    for i, z in enumerate(y):
        if i:
            u = actions[i - 1]
            m = F[u] * m + DRIFT[u] * (2 * s - 1)
            v = F[u] ** 2 * v + SD[u] ** 2
        w = softmax(np.log(w) - 0.5 * (np.log(v + R) + (m - z) ** 2 / (v + R)))
        m = (R * m + v * z) / (v + R)
        v = v * R / (v + R)
        if i:
            w = (w[:, None] * T[:, s].T).reshape(-1)
            m, v = m.repeat(2), v.repeat(2)
            s = np.tile(np.arange(2), len(m) // 2)
        values.append([w @ s, w @ m])
    return np.asarray(values)


def replay(y, k):
    dtype = y.dtype
    at = lambda x: jnp.asarray(x, dtype)
    w = jnp.full((k,), -jnp.inf, dtype).at[:2].set(-jnp.log(at(2)))
    v0 = at(0.25) * at(R) / (at(0.25) + at(R))
    m0 = at(0.25) * y[0] / at(0.25 + R)
    first = Bank(w, jnp.arange(k) % 2, jnp.full((k, 1), m0), jnp.full((k, 1, 1), v0))

    def advance(b, item):
        u, z = item
        w, s, m, v = b
        mu = at(F)[u] * m[:, 0] + at(DRIFT)[u] * (2 * s - 1)
        p = at(F)[u] ** 2 * v[:, 0, 0] + at(SD)[u] ** 2
        l = w - 0.5 * (jnp.log(p + R) + (mu - z) ** 2 / (p + R))
        l = (l[:, None] + jnp.log(at(T)[:, s].T)).reshape(-1)
        a = ((R * mu + p * z) / (p + R)).repeat(2)
        c = (R * p / (p + R)).repeat(2)
        out = reduce_bank(
            Bank(l, jnp.arange(2 * k) % 2, a[:, None], c[:, None, None]), k
        )
        w, s, m, _ = out.bank
        return out.bank, (
            jnp.stack([jnp.exp(w) @ s.astype(dtype), jnp.exp(w) @ m[:, 0]]),
            out.valid,
        )

    _, (pairs, ok) = jax.lax.scan(advance, first, (jnp.asarray(ACTIONS[:-1]), y[1:]))
    return jnp.vstack([jnp.array([0.5, m0]), pairs]), jnp.all(ok) & jnp.isfinite(m0)


def measure():
    truth, y = map(np.array, zip(*(tape(i) for i in range(20, 36)), strict=True))
    exact = np.stack([reference(z) for z in y])
    rows = []
    for k in range(2, 17):
        run = jax.jit(jax.vmap(lambda x: replay(x, k)))
        batch = jnp.asarray(y)
        t = perf_counter()
        compiled = run.lower(batch).compile()
        compile_s = perf_counter() - t
        predictions, ok = jax.block_until_ready(compiled(batch))
        if not bool(ok.all()):
            raise ArithmeticError(k)
        warm = []
        for _ in range(7):
            t = perf_counter()
            jax.block_until_ready(compiled(batch))
            warm.append(perf_counter() - t)
        error = np.abs(np.asarray(predictions) - exact)
        row = dict(
            k=k,
            compile_s=compile_s,
            warm_s=warm,
            mae=error.mean((0, 1)),
            worst=error.max((0, 1)),
            predictions=predictions,
        )
        print(k, row["mae"], np.median(warm), flush=True)
        rows.append(row)
    return dict(truth=truth, y=y, exact=exact, actions=ACTIONS, modes=MODES, rows=rows)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    write(sys.argv[1], "banks", measure())
