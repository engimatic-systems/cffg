"""Expectation-consistent hybrid chains with destination-selected dynamics.

Pair axes are [source, destination]. Each pair carries a Gaussian over
[x_t, x_{t+1}]. D12 derives the objective and the two endpoint projections.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from cffg.kernels.hybrid_separator import (
    Moments, Natural, _dot, _face, _mv, _valid, affine_channel, canonical, center,
    endpoint, normalize, pair_tilt, plus, quotient,
)
from cffg.kernels.structured_recurrence import _pg_mean


class Gate(NamedTuple):
    """Logistic sticks [transition, source, gate, drive] with separate intercepts."""

    weights: jax.Array
    offsets: jax.Array


class HybridChain(NamedTuple):
    """H+1 hybrid sites, H affine channels and additive log pair potentials."""

    sites: Natural
    matrix: jax.Array
    bias: jax.Array
    covariance: jax.Array
    log_transition: jax.Array
    gate: Gate | None = None

    def active(self, steps, regimes, width):
        """Select the declared leading coordinates before any arithmetic on storage."""
        h, k, d = self.bias.shape
        if not (0 < steps <= h and 0 < regimes <= k and 0 < width <= d):
            raise ValueError("active coordinates outside hybrid storage")
        t, z, x = slice(steps), slice(regimes), slice(width)
        a, b, j = self.sites
        nodes = slice(steps + 1)
        sites = Natural(a[nodes, z], b[nodes, z, x], j[nodes, z, x, x])
        gate = None
        if self.gate is not None:
            g = slice(regimes - 1)
            gate = Gate(self.gate.weights[t, z, g, x], self.gate.offsets[t, z, g])
        return HybridChain(sites, self.matrix[t, z, x, x], self.bias[t, z, x],
                           self.covariance[t, z, x, x], self.log_transition[t, z, z], gate)

    def validate(self):
        h, k, d = self.bias.shape
        if not h or not k or not d or (self.gate is not None and k < 2):
            raise ValueError("empty hybrid dimension or insufficient regimes for a gate")
        shape = (h + 1, k)
        expected = [shape, (*shape, d), (*shape, d, d), (h, k, d, d), (h, k, d),
                    (h, k, d, d), (h, k, k)]
        if self.gate is not None:
            expected.extend(((h, k, k - 1, d), (h, k, k - 1)))
        leaves = jax.tree.leaves(self)
        if [v.shape for v in leaves] != expected:
            raise ValueError("incompatible hybrid chain shapes")
        dtype = self.bias.dtype
        if dtype not in (jnp.float32, jnp.float64) or any(v.dtype != dtype for v in leaves):
            raise ValueError("one common float32 or float64 dtype required")


def _prefix(success, failure):
    """Accumulate preceding failures and the current success, including the last leaf."""
    zero = jnp.zeros_like(success[:, :, :1])
    return (jnp.concatenate((zero, jnp.cumsum(failure, axis=2)), 2)
            + jnp.concatenate((success, zero), 2))


def gate_potential(chain, xi):
    """Quadratic lower bound for each stick path. xi is the squared PG argument."""
    base = chain.log_transition
    if chain.gate is None:
        d = chain.bias.shape[-1]
        return Natural(base, jnp.zeros((*base.shape, d), base.dtype),
                       jnp.zeros((*base.shape, d, d), base.dtype))
    weights, offset = chain.gate
    c = jnp.sqrt(xi)
    omega = _pg_mean(c)
    common = .5 * omega * (xi - offset**2) - jnp.logaddexp(.5 * c, -.5 * c)
    a = _prefix(common + .5 * offset, common - .5 * offset)
    h = -omega * offset
    linear = _prefix((h + .5)[..., None] * weights, (h - .5)[..., None] * weights)
    kernel = omega[..., None, None] * weights[..., :, None] * weights[..., None, :]
    return Natural(base + a, linear, _prefix(kernel, kernel))


def stick_moments(pair):
    """Accumulate conditional source moments down suffixes in O(H K² d²).

    Log weights keep the exposed subpopulation resolved even when its
    absolute probability is smaller than the smallest representable value.
    """
    d = pair.mean.shape[-1] // 2
    source = Moments(pair.log_mass, pair.mean[..., :d], pair.covariance[..., :d, :d])
    labels = jax.tree.map(lambda x: jnp.moveaxis(x, 2, 0), source)

    def merge(left, right):
        mass = jnp.logaddexp(left.log_mass, right.log_mass)
        active = jnp.isfinite(mass)
        diff = _face(active, left.log_mass) - _face(active, right.log_mass)
        p, q = jax.nn.sigmoid(diff), jax.nn.sigmoid(-diff)
        mean = p[..., None] * left.mean + q[..., None] * right.mean
        diff = left.mean - right.mean
        cov = (p[..., None, None] * left.covariance + q[..., None, None] * right.covariance
               + (p * q)[..., None, None] * diff[..., :, None] * diff[..., None, :])
        merged = Moments(mass, mean, cov)
        return merged, merged

    initial = jax.tree.map(lambda x: x[-1], labels)
    _, result = jax.lax.scan(merge, initial, jax.tree.map(lambda x: x[:-1], labels), reverse=True)
    return jax.tree.map(lambda x: jnp.moveaxis(x, 0, 2), result)


def auxiliary_target(pair, gate):
    """Exposure-conditioned squared logit. An inactive stick has target zero."""
    exposed = stick_moments(pair)
    w = gate.weights
    second = ((_dot(w, exposed.mean) + gate.offsets)**2
              + _dot(w, _mv(exposed.covariance, w)))
    return jnp.where(jnp.isfinite(exposed.log_mass), second, 0.)


def _support(chain):
    """Remove impossible paths in both directions before any Gaussian solve."""
    active, links = jnp.isfinite(chain.sites.constant), jnp.isfinite(chain.log_transition)

    def step(prev, values):
        adjacent, live = values
        nxt = live & jnp.any(prev[:, None] & adjacent, axis=0)
        return nxt, nxt

    _, f = jax.lax.scan(step, active[0], (links, active[1:]))
    _, b = jax.lax.scan(step, active[-1], (links.swapaxes(-1, -2), active[:-1]), reverse=True)
    return jnp.concatenate((active[:1], f)) & jnp.concatenate((b, active[-1:]))


class Point(NamedTuple):
    left: Natural
    right: Natural
    xi: jax.Array


def _initial(sites, channel, gate, xi):
    """A causal scan initializes even entirely vacuous interior/terminal sites."""
    def step(left, inputs):
        motion, transition, site = inputs
        region = pair_tilt(motion, transition, left, site)
        p, ok = canonical(endpoint(region.belief, right=False))
        q, valid = canonical(endpoint(region.belief, right=True))
        to_left = quotient(p, left)
        to_right = quotient(q, site)
        return plus(site, to_right), (to_left, to_right, region.proper & ok & valid)

    prior = jax.tree.map(lambda x: x[0], sites)
    following = jax.tree.map(lambda x: x[1:], sites)
    _, (left, right, valid) = jax.lax.scan(step, prior, (channel, gate, following))
    return Point(left, right, xi), jnp.all(valid)


class Terms(NamedTuple):
    region_entropy: jax.Array
    gate: jax.Array
    dynamics: jax.Array
    separator: jax.Array
    site: jax.Array

    @property
    def total(self):
        return sum(jnp.sum(x) for x in self)


class Evaluation(NamedTuple):
    regions: Moments
    separators: Moments
    target: Point
    terms: Terms
    dual: jax.Array
    residual: jax.Array
    incidence: jax.Array
    auxiliary: jax.Array
    proper: jax.Array


def _expectation(q, n, labels=1):
    """Per-slice expected log quadratic, zero on absent labels."""
    mean, cov = q.mean, q.covariance
    active = jnp.isfinite(q.log_mass)
    log = (_face(active, n.constant) + _dot(n.linear, mean)
           - .5 * (_dot(mean, _mv(n.precision, mean))
                   + jnp.sum(n.precision * cov, axis=(-1, -2))))
    return jnp.sum(q.probability * log, axis=tuple(range(-labels, 0)))


def _relative(a, b):
    return jnp.max(jnp.abs(a - b) / (1 + jnp.abs(a)), initial=0.)


def _distance(current, target):
    """Never let tiny regime mass hide a conditional moment or message residual."""
    def error(x, y):
        return _relative(jnp.where(jnp.isneginf(x), 0., x), jnp.where(jnp.isneginf(y), 0., y))

    values = jax.tree.leaves(jax.tree.map(error, current, target))
    return jnp.max(jnp.stack(values))


def _incidence(q, projected):
    # Scale each conditional covariance in its own units, even for rare labels.
    def norm(x):
        return jnp.max(jnp.abs(x), axis=(-2, -1))

    scale = norm(q.covariance)
    error = norm(projected.covariance - q.covariance) / jnp.where(scale > 0, scale, 1.)
    support = jnp.isfinite(q.log_mass) == jnp.isfinite(projected.log_mass)
    return jnp.where(support.all(), jnp.maximum(_distance(q, projected), error.max()), jnp.inf)


def evaluate(chain, channel, point, *, fit):
    sites = chain.sites
    gate = gate_potential(chain, point.xi)
    left = jax.tree.map(lambda s, r: jnp.concatenate((s[:1], s[1:-1] + r[:-1])), sites, point.right)
    right = jax.tree.map(lambda s, l: jnp.concatenate((s[1:-1] + l[1:], s[-1:])), sites, point.left)
    pair = pair_tilt(channel, gate, left, right)
    totals = jax.tree.map(lambda l, r, t: jnp.concatenate((l + t, r[-1:])), left,
                          plus(right, point.right), point.left)
    separator = normalize(totals)
    x, y = endpoint(pair.belief, right=False), endpoint(pair.belief, right=True)
    nx, ok_x = canonical(x)
    ny, ok_y = canonical(y)
    optimum = auxiliary_target(pair.belief, chain.gate) if chain.gate else point.xi
    target = Point(quotient(nx, left), quotient(ny, right), optimum if fit else point.xi)
    q = separator.belief
    incidence = jnp.maximum(_incidence(jax.tree.map(lambda v: v[:-1], q), x),
                            _incidence(jax.tree.map(lambda v: v[1:], q), y))
    auxiliary = _relative(point.xi, optimum)
    residual = jnp.maximum(_distance(point, target), incidence)

    d = chain.bias.shape[-1]
    b = pair.belief
    source = Moments(b.log_mass, b.mean[..., :d], b.covariance[..., :d, :d])
    terms = Terms(-pair.entropy, -_expectation(source, gate, 2),
                  -_expectation(b, jax.tree.map(lambda v: v[:, None], channel), 2),
                  separator.entropy[1:-1], -_expectation(q, sites))
    dual = -pair.log_normalizer.sum() + separator.log_normalizer[1:-1].sum()
    proper = (pair.proper & separator.proper & ok_x & ok_y & jnp.isfinite(residual)
              & jnp.isfinite(auxiliary) & jnp.all(optimum >= 0)
              & jnp.isfinite(terms.total) & jnp.isfinite(dual)
              & _valid(target.left) & _valid(target.right))
    return Evaluation(b, q, target, terms, dual, residual, incidence, auxiliary, proper)


class Solution(NamedTuple):
    point: Point
    evaluation: Evaluation
    iterations: jax.Array
    backtracks: jax.Array
    energy_delta: jax.Array
    status: jax.Array  # 0 converged, 1 exhausted, 2 diverged, 3 empty support


class _Search(NamedTuple):
    point: Point
    value: Evaluation
    accepted: jax.Array
    rejected: jax.Array
    halvings: jax.Array
    delta: jax.Array
    converged: jax.Array
    failed: jax.Array
    reference: jax.Array


def _advance(point, target, fraction):
    def interpolate(x, y):
        # Keep the active face fixed. Never subtract two log zeros.
        zero = jnp.isneginf(x)
        old = jnp.where(zero, 0., x)
        return jnp.where(zero, x, old + fraction * (jnp.where(zero, 0., y) - old))

    return jax.tree.map(interpolate, point, target)


def solve(chain, *, fixed_xi=None, max_iterations=256, max_backtracks=24, tolerance=None):
    """Solve D12 by residual-backtracked EC updates with an FE stopping test.

    Set fixed_xi to hold the JJ bound fixed. By default each accepted
    iteration also fits the squared PG arguments. No time-step tracing.
    """
    chain.validate()
    dtype = chain.bias.dtype
    fit = chain.gate is not None and fixed_xi is None
    if tolerance is None:
        tolerance = 64 * jnp.finfo(dtype).eps ** .75
    if fixed_xi is not None:
        if (chain.gate is None or fixed_xi.shape != chain.gate.offsets.shape
                or fixed_xi.dtype != dtype):
            raise ValueError("fixed squared PG arguments must match gate offsets")
        xi = fixed_xi
    elif fit:
        xi = chain.gate.offsets**2
    else:
        xi = jnp.empty((0,), dtype=dtype)
    supported = _support(chain)
    active = chain.sites._replace(constant=jnp.where(supported, chain.sites.constant, -jnp.inf))
    valid = (_valid(chain.sites) & jnp.all(jnp.isfinite(xi) & (xi >= 0))
             & jnp.all(jnp.isfinite(chain.log_transition) | jnp.isneginf(chain.log_transition))
             & jnp.isfinite(tolerance) & (tolerance >= 0))
    # Remove additive log gauges before multiplying incoming messages.
    # Keep the shifts separately so the signed objective retains their cost.
    scales, site_shift = center(active.constant, -1)
    active = active._replace(constant=scales)
    transitions, pair_shift = center(chain.log_transition, (-1, -2))
    chain = chain._replace(sites=active, log_transition=transitions)
    channel, ok = jax.vmap(affine_channel)(chain.matrix, chain.bias, chain.covariance, supported[1:])
    initial, proper = _initial(active, channel, gate_potential(chain, xi), xi)

    def inspect(point):
        return evaluate(chain, channel, point, fit=fit)

    # The first iteration evaluates the causal initialization. A shape-only
    # seed keeps exactly one compiled copy of the EC evaluation.
    shape = jax.eval_shape(inspect, initial)
    seed = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shape)._replace(target=initial)
    start = _Search(initial, seed, 0, 0, 0, jnp.array(jnp.inf, dtype), False,
                    ~(valid & proper & jnp.all(ok)), jnp.array(0., dtype))

    def running(s):
        return (~s.converged & ~s.failed & (s.accepted < max_iterations)
                & (s.halvings < max_backtracks))

    def trial(s):
        point = _advance(s.point, s.value.target, jnp.exp2(-jnp.asarray(s.halvings, dtype)))
        value = inspect(point)
        first = s.accepted == 0
        small = jnp.maximum(s.value.residual, value.residual) <= tolerance
        # A backwards message can temporarily raise the largest local
        # residual as it travels. Backtrack against a decreasing envelope
        # with one chain traversal as its averaging time.
        # Prefer strict descent. A damped trial may use the envelope after
        # the undamped step fails, with no change to either stopping test.
        ceiling = jnp.where(s.halvings == 0, s.value.residual, s.reference)
        accept = value.proper & (first | (value.residual < ceiling) | small)
        transit = chain.bias.shape[0]
        reference = jnp.where(first, value.residual,
                              s.reference + (value.residual - s.reference) / transit)
        delta = _relative(s.value.terms.total, value.terms.total)
        done = accept & ~first & (delta <= tolerance) & (value.residual <= tolerance)
        selected = jax.lax.cond(accept, lambda: (point, value), lambda: (s.point, s.value))
        return _Search(*selected, s.accepted + accept, s.rejected + ~accept,
                       jnp.where(accept, 0, s.halvings + 1), jnp.where(accept, delta, s.delta),
                       done, (first & ~value.proper) | (accept & ~jnp.isfinite(delta)),
                       jnp.where(accept, reference, s.reference))

    result = jax.lax.while_loop(running, trial, start)
    status = jnp.where(result.converged, 0, jnp.where(result.failed, 2, 1))
    status = jnp.where(valid & ~jnp.any(supported), 3, status)
    terms = result.value.terms
    terms = terms._replace(site=terms.site - site_shift, gate=terms.gate - pair_shift)
    dual = result.value.dual - site_shift.sum() - pair_shift.sum()
    status = jnp.where(jnp.isfinite(terms.total) & jnp.isfinite(dual), status, 2)
    value = result.value._replace(terms=terms, dual=dual)
    return Solution(result.point, value, result.accepted, result.rejected, result.delta, status)


def predict(chain):
    """Forward EC cavities before each continuous reading, retaining the selector.

    Refit the local bound without the output. Using smoothed PG auxiliaries
    here would leak the withheld observation back into its prediction.
    """
    def step(carry, data):
        left, valid = carry
        site, *params = data
        right = Natural(site.constant, jnp.zeros_like(site.linear), jnp.zeros_like(site.precision))
        sites = jax.tree.map(lambda l, r: jnp.stack((l, r)), left, right)
        window = HybridChain(sites, *jax.tree.map(lambda x: x[None], params))
        forecast = solve(window)
        q = jax.tree.map(lambda x: x[-1], forecast.evaluation.separators)
        valid &= forecast.status == 0
        # Project on the destination label before the next likelihood.
        after = plus(jax.tree.map(lambda x: x[0], forecast.point.right), site)
        return (after, valid), (q, valid)

    first = jax.tree.map(lambda x: x[0], chain.sites)
    sites = jax.tree.map(lambda x: x[1:], chain.sites)
    return jax.lax.scan(step, (first, jnp.asarray(True)), (sites, *chain[1:]))[1]
