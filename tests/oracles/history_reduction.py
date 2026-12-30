"""Standalone D23 prototype. All likelihoods and mode weights travel together."""

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from cffg.kernels.gauss import is_proper_precision


class Status(IntEnum):
    OK = 0
    EMPTY = 1
    INVALID = 2
    CAPACITY = 3
    NUMERIC = 4


class Histories(NamedTuple):
    log_mass: jax.Array
    mode: jax.Array
    mean: jax.Array
    cov: jax.Array


class Reduction(NamedTuple):
    bank: Histories
    status: jax.Array
    pairs: jax.Array
    costs: jax.Array

    @property
    def bound(self):
        return jnp.where(self.status == Status.OK, self.costs.sum(-1), jnp.nan)


class Motion(NamedTuple):
    """One affine map per source. Log transition indexed [destination, source]."""

    matrix: jax.Array
    offset: jax.Array
    noise: jax.Array
    log_transition: jax.Array


class Sensor(NamedTuple):
    matrix: jax.Array
    noise: jax.Array


class Trace(NamedTuple):
    reductions: Reduction
    log_evidence: jax.Array


def _fail(status, invalid, code):
    return jnp.where((status == Status.OK) & invalid, jnp.int32(code), status)


def _transpose(matrix):
    return matrix.swapaxes(-1, -2)


def _sym(matrix):
    return matrix + (_transpose(matrix) - matrix) * .5


def _proper(matrix):
    if matrix.shape[-1] == 1:
        v = matrix[..., 0, 0]
        return (v > 0) & jnp.isfinite(v)
    return is_proper_precision(matrix)


def _logdet(matrix):
    if matrix.shape[-1] == 1:
        return jnp.log(matrix[..., 0, 0])
    factor = jnp.linalg.cholesky(matrix)
    return 2 * jnp.log(jnp.diagonal(factor, axis1=-2, axis2=-1)).sum(-1)


def _normalize(logits):
    # Center first so a large common offset cannot erase relative mass.
    shift = jnp.max(logits)
    centered = logits - jnp.where(jnp.isfinite(shift), shift, 0)
    total = logsumexp(centered)
    return centered - jnp.where(jnp.isfinite(total), total, 0), total + shift


def _prepare(bank):
    w, mode, mean, cov = bank
    n, d = mean.shape
    if not n or not d or w.shape != (n,) or mode.shape != (n,) or cov.shape != (n, d, d):
        raise ValueError("inconsistent history dimensions")
    if not (w.dtype == mean.dtype == cov.dtype and w.dtype in (jnp.float32, jnp.float64)
            and jnp.issubdtype(mode.dtype, jnp.signedinteger)):
        raise TypeError("use matched f32/f64 moments and signed integer mode IDs")

    active = jnp.isfinite(w)
    mode = jnp.where(active, mode, 0)
    mean = jnp.where(active[:, None], mean, 0)
    cov = jnp.where(active[:, None, None], cov, jnp.eye(d, dtype=w.dtype))
    valid = (jnp.all(active | jnp.isneginf(w)) & jnp.all(mode >= 0)
             & jnp.isfinite(mean).all() & _proper(cov).all())
    status = _fail(jnp.int32(Status.OK), ~valid, Status.INVALID)
    status = _fail(status, ~active.any(), Status.EMPTY)
    normalized, _ = _normalize(jnp.where(active, w, -jnp.inf))
    status = _fail(status, (active != jnp.isfinite(normalized)).any(), Status.NUMERIC)
    return Histories(normalized, mode, mean, _sym(cov)), status


def _merge(bank, left, right):
    w, s, m, v = bank
    d = m.shape[1]
    eligible = (s[left] == s[right]) & jnp.isfinite(w[left]) & jnp.isfinite(w[right])
    # Work relative to this pair, even if both have tiny unconditional mass.
    scale = jnp.where(eligible, jnp.maximum(w[left], w[right]), 0)
    x = jnp.where(eligible, jnp.exp(w[left] - scale), 0)
    y = jnp.where(eligible, jnp.exp(w[right] - scale), 0)
    total = jnp.where(eligible, x + y, 1)
    mass = scale + jnp.log(total)
    a, b = x / total, y / total
    center = a[:, None] * m[left] + b[:, None] * m[right]
    offset = (jnp.sqrt(a) * jnp.sqrt(b))[:, None] * (m[left] - m[right])
    cov = (a[:, None, None] * v[left] + b[:, None, None] * v[right]
           + offset[:, :, None] * offset[:, None, :])
    cov = jnp.where(eligible[:, None, None], cov, jnp.eye(d, dtype=w.dtype))
    ld = _logdet(v)
    gap = _logdet(cov) - a * ld[left] - b * ld[right]
    # Only tolerate cancellation in this difference of log determinants.
    tol = 32 * d * jnp.finfo(w.dtype).eps * (1 + abs(ld[left]) + abs(ld[right]))
    resolved = (jnp.isfinite(gap) & (gap >= -tol) & jnp.isfinite(center).all(-1))
    # Compare log costs before converting to the reporting precision.
    score = jnp.where(eligible, mass + jnp.log(jnp.maximum(gap, 0)) - jnp.log(2.), jnp.inf)
    k = jnp.argmin(score)
    i, j = left[k], right[k]
    cost = jnp.exp(score[k])
    status = _fail(jnp.int32(Status.OK), ~eligible.any(), Status.CAPACITY)
    status = _fail(status, (eligible & ~resolved).any() | ~jnp.isfinite(cost), Status.NUMERIC)
    merged = Histories(w.at[i].set(mass[k]).at[j].set(-jnp.inf), s,
                       m.at[i].set(center[k]), v.at[i].set(cov[k]))
    return merged, status, jnp.stack((i, j)), cost


def reduce_history(bank, capacity, *, width):
    """Greedy same-mode reduction. Width is static storage, capacity can be traced.

    With capacity=None, retain exactly one Gaussian per live physical mode.
    Pairs address original slots before stable compaction. The first slot wins
    a merge. A failed member has no live payload or usable bound.
    """
    bank, status = _prepare(bank)
    n = len(bank.log_mass)
    if not 1 <= width <= n:
        raise ValueError("storage width must lie between one and the input size")
    if capacity is None:
        ids = jnp.sort(jnp.where(jnp.isfinite(bank.log_mass), bank.mode, -1))
        earlier = jnp.concatenate((jnp.full_like(ids[:1], -1), ids[:-1]))
        capacity = (ids != earlier).sum(dtype=jnp.int32)
    capacity = jnp.asarray(capacity)
    if capacity.ndim or not jnp.issubdtype(capacity.dtype, jnp.integer):
        raise TypeError("capacity must be one integer")
    status = _fail(status, (capacity < 1) | (capacity > width), Status.CAPACITY)
    pairs = jnp.full((n - 1, 2), -1, jnp.int32)
    costs = jnp.zeros((n - 1,), bank.mean.dtype)
    count = jnp.isfinite(bank.log_mass).sum(dtype=jnp.int32)

    if n > 1:
        left, right = (jnp.asarray(x, jnp.int32) for x in np.triu_indices(n, 1))

        def needed(state):
            i, report = state
            return (report.status == Status.OK) & (count - i > capacity)

        def step(state):
            i, report = state
            merged, code, pair, cost = _merge(report.bank, left, right)
            return i + 1, Reduction(merged, code, report.pairs.at[i].set(pair),
                                    report.costs.at[i].set(cost))

        _, (bank, status, pairs, costs) = jax.lax.while_loop(
            needed, step, (jnp.int32(0), Reduction(bank, status, pairs, costs)))

    order = jnp.argsort(~jnp.isfinite(bank.log_mass), stable=True)[:width]
    out = Histories(*(array[order] for array in bank))
    live = jnp.isfinite(out.log_mass)
    # Check the output mass before doing any further normalization.
    tolerance = 32 * n * jnp.finfo(out.mean.dtype).eps
    valid = (jnp.isfinite(out.mean).all() & _proper(out.cov).all()
             & (abs(logsumexp(out.log_mass)) <= tolerance) & jnp.isfinite(costs.sum()))
    status = _fail(status, ~valid, Status.NUMERIC)
    active = live & (status == Status.OK)
    result = Histories(jnp.where(active, out.log_mass, -jnp.inf),
                       jnp.where(active, out.mode, -1),
                       jnp.where(active[:, None], out.mean, 0),
                       jnp.where(active[:, None, None], out.cov,
                                 jnp.eye(out.mean.shape[1], dtype=out.mean.dtype)))
    return Reduction(result, status, jnp.where(status == Status.OK, pairs, -1),
                     jnp.where(status == Status.OK, costs, jnp.nan))


def _apply(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _condition(bank, sensor, value, observed, status):
    w, mode, mean, cov = bank
    h, noise = sensor
    active = jnp.isfinite(w)
    value = jnp.where(observed, value, 0)
    valid = _proper(noise) & jnp.isfinite(h).all() & jnp.isfinite(value).all()
    status = _fail(status, ~valid, Status.INVALID)
    r = _sym(noise)
    innovation = h @ cov @ h.T + r
    residual = value - _apply(h, mean)
    if len(value) == 1:
        gain = (cov @ h.T) / innovation
        distance = residual[:, 0] ** 2 / innovation[:, 0, 0]
    else:
        chol = jnp.linalg.cholesky(innovation)
        whitened = jax.lax.linalg.triangular_solve(
            chol, residual[..., None], left_side=True, lower=True)
        distance = (whitened ** 2).sum((-1, -2))
        gain = _transpose(jax.scipy.linalg.cho_solve((chol, True), h @ cov))
    cost = (len(value) * jnp.log(2 * jnp.pi) + _logdet(innovation) + distance) / 2
    # Common surprise can dwarf the prior odds, even in double precision.
    baseline = jnp.min(jnp.where(active, cost, jnp.inf))
    posterior, relative = _normalize(jnp.where(active, w - (cost - baseline), -jnp.inf))
    evidence = relative - baseline
    updated = mean + _apply(gain, residual)
    # Joseph form avoids subtracting nearly equal covariances after a precise fix.
    left = jnp.eye(mean.shape[1], dtype=w.dtype) - gain @ h
    variance = left @ cov @ _transpose(left) + gain @ r @ _transpose(gain)
    good = (_proper(innovation) & jnp.isfinite(posterior) & jnp.isfinite(updated).all(-1)
            & _proper(variance))
    status = _fail(status, observed & ((active & ~good).any() | ~jnp.isfinite(evidence)),
                   Status.NUMERIC)
    use = active & observed
    out = Histories(jnp.where(use, posterior, w), mode,
                    jnp.where(use[:, None], updated, mean),
                    jnp.where(use[:, None, None], _sym(variance), cov))
    return out, jnp.where(observed, evidence, 0), status


def _advance(bank, step, sensor, value, observed, capacity, status):
    f, b, q, transition = step
    n = len(transition)
    width = len(bank.mode)
    active = jnp.isfinite(bank.log_mass)
    source = jnp.where(active, bank.mode, 0)
    # A forbidden edge is -inf. A wholly empty column cannot be renormalized.
    finite = jnp.isfinite(transition)
    valid = (jnp.all(finite | jnp.isneginf(transition)) & jnp.isfinite(f).all()
             & jnp.isfinite(b).all() & _proper(q).all() & jnp.all(source < n))
    status = _fail(status, ~valid, Status.INVALID)
    status = _fail(status, ~finite.any(0).all(), Status.EMPTY)
    error = abs(logsumexp(transition, axis=0))
    status = _fail(status, (error > 32 * n * jnp.finfo(f.dtype).eps).any(), Status.INVALID)

    matrix = f[source]
    mean = _apply(matrix, bank.mean) + b[source]
    cov = matrix @ bank.cov @ _transpose(matrix) + _sym(q[source])
    valid_prediction = jnp.isfinite(mean).all(-1) & _proper(cov)
    status = _fail(status, (active & ~valid_prediction).any(), Status.NUMERIC)
    predicted = Histories(bank.log_mass, bank.mode, mean, _sym(cov))
    fixed, evidence, status = _condition(predicted, sensor, value, observed, status)

    edges = transition[:, source].T
    children = fixed.log_mass[:, None] + edges
    lost = active[:, None] & jnp.isfinite(edges) & ~jnp.isfinite(children)
    status = _fail(status, lost.any(), Status.NUMERIC)
    branches = Histories(children.reshape(-1),
                         jnp.tile(jnp.arange(n, dtype=bank.mode.dtype), width),
                         jnp.repeat(fixed.mean, n, axis=0),
                         jnp.repeat(fixed.cov, n, axis=0))
    reduced = reduce_history(branches, capacity, width=width)
    return _record(reduced, evidence, status)


def _record(report, evidence, prior_status):
    status = jnp.where(prior_status != Status.OK, prior_status, report.status)
    ok = status == Status.OK
    bank = report.bank._replace(log_mass=jnp.where(ok, report.bank.log_mass, -jnp.inf))
    return Trace(Reduction(bank, status, jnp.where(ok, report.pairs, -1),
                           jnp.where(ok, report.costs, jnp.nan)),
                 jnp.where(ok, evidence, jnp.nan))


def replay(prior, motion, sensor, values, observed, capacity):
    """Reduce the prior, read once, then move, read, branch and reduce.

    Leading axis of motion indexes transitions. A false observation mask skips
    the entire likelihood. Each failure invalidates this member's suffix.
    """
    width, d = prior.mean.shape
    t, p = values.shape
    n = motion.log_transition.shape[-1]
    if (not t or not p or not n or observed.shape != (t,) or sensor.matrix.shape != (p, d)
            or sensor.noise.shape != (p, p) or motion.matrix.shape != (t-1, n, d, d)
            or motion.offset.shape != (t-1, n, d) or motion.noise.shape != (t-1, n, d, d)
            or motion.log_transition.shape != (t-1, n, n)):
        raise ValueError("inconsistent motion, sensor or time dimensions")
    if observed.dtype != jnp.bool_ or any(
            x.dtype != prior.mean.dtype for x in (*motion, *sensor, values)):
        raise TypeError("use a boolean mask and the prior floating dtype throughout")

    initial = reduce_history(prior, capacity, width=width)
    status = _fail(initial.status, ((prior.mode >= n) & jnp.isfinite(prior.log_mass)).any(),
                   Status.INVALID)
    fixed, evidence, status = _condition(initial.bank, sensor, values[0], observed[0], status)
    # Initial reduction has only width candidates. Align the trace with later branches.
    extra = width * (n - 1)
    first = _record(Reduction(fixed, status,
                              jnp.pad(initial.pairs, ((0, extra), (0, 0)), constant_values=-1),
                              jnp.pad(initial.costs, (0, extra))), evidence, status)

    def advance(carry, inputs):
        bank, previous = carry
        step, value, present = inputs
        trace = _advance(bank, step, sensor, value, present, capacity, previous)
        return (trace.reductions.bank, trace.reductions.status), trace

    if t == 1:
        return jax.tree.map(lambda x: x[None], first)
    _, rest = jax.lax.scan(advance, (first.reductions.bank, first.reductions.status),
                           (motion, values[1:], observed[1:]))
    return jax.tree.map(lambda x, y: jnp.concatenate([x[None], y]), first, rest)


def summarize(bank, modes):
    """Log mass, retained count per physical mode and overall first two moments."""
    ids = jnp.arange(modes, dtype=bank.mode.dtype)
    alive = jnp.isfinite(bank.log_mass)
    match = (bank.mode[..., None] == ids) & alive[..., None]
    mass = logsumexp(jnp.where(match, bank.log_mass[..., None], -jnp.inf), axis=-2)
    w = jnp.exp(bank.log_mass)
    mean = (w[..., None] * bank.mean).sum(-2)
    x = bank.mean - mean[..., None, :]
    centered = bank.cov + x[..., :, None] * x[..., None, :]
    return mass, match.sum(-2), mean, (w[..., None, None] * centered).sum(-3)
