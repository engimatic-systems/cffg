"""D12 labeled Gaussian separators and their ordinary identity adapters.

A finite log coefficient marks an active label, even if exp(log_mass)
rounds to zero. No individual message has a positivity requirement.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from cffg.kernels import efrules
from cffg.kernels.mixture_evidence import joint_blocks
from cffg.kernels.mixg import _collapsed_moments


class Natural(NamedTuple):
    """Unnormalized log density a + h'x - x'Jx/2. Structural zeros use -inf."""

    constant: jax.Array
    linear: jax.Array
    precision: jax.Array


class Moments(NamedTuple):
    """One Gaussian conditional per label, or per source/destination pair."""

    log_mass: jax.Array
    mean: jax.Array
    covariance: jax.Array

    @property
    def probability(self):
        return jnp.exp(self.log_mass)


class Tilt(NamedTuple):
    belief: Moments
    log_normalizer: jax.Array
    entropy: jax.Array
    proper: jax.Array


class Adapter(NamedTuple):
    tilt: Tilt
    to_hybrid: Natural
    outgoing: Natural | jax.Array
    proper: jax.Array


def plus(a, b):
    return jax.tree.map(jnp.add, a, b)


def _mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _symmetric(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) * .5


def _dot(x, y):
    return jnp.sum(x * y, axis=-1)


def _inverse(matrix, active):
    """D11 spectral admission and volume on the active face, in one decomposition."""
    n = matrix.shape[-1]
    identity = jnp.eye(n, dtype=matrix.dtype)
    finite = jnp.all(jnp.isfinite(matrix), axis=(-2, -1))
    safe = jnp.where((active & finite)[..., None, None], matrix, identity)
    values, basis = jnp.linalg.eigh(safe)
    # Bound the loss of precision in the inverse relative to spectral scale.
    resolved = values[..., 0] > 32 * n * jnp.finfo(matrix.dtype).eps * values[..., -1]
    ok = finite & efrules._symmetry_ok(safe) & resolved & jnp.isfinite(values).all(-1)
    values = jnp.where(ok[..., None], values, 1.)
    inverse = (basis / values[..., None, :]) @ basis.swapaxes(-1, -2)
    return _symmetric(inverse), jnp.log(values).sum(-1), (~active | ok)


def _face(active, value):
    return jnp.where(active.reshape(active.shape + (1,) * (value.ndim - active.ndim)), value, 0.)


def _valid(n):
    return (jnp.all(jnp.isfinite(n.constant) | jnp.isneginf(n.constant))
            & jnp.all(jnp.isfinite(n.linear)) & jnp.all(jnp.isfinite(n.precision))
            & jnp.all(efrules._symmetry_ok(n.precision)))


def center(logits, axes):
    """Remove a common shift before small score or normalizer increments."""
    peak = jnp.max(logits, axis=axes, keepdims=True)
    offset = jnp.where(jnp.isfinite(peak), peak, 0.)
    return logits - offset, jnp.squeeze(offset, axis=axes)


def _log_weights(scores, axes):
    shifted, offset = center(scores, axes)
    z = logsumexp(shifted, axis=axes, keepdims=True)
    return shifted - jnp.where(jnp.isfinite(z), z, 0.), offset + jnp.squeeze(z, axis=axes)


def normalize(natural, labels=1):
    """Normalize a hybrid potential jointly over its trailing label axes."""
    a, h, j = natural
    active = jnp.isfinite(a)
    axes = tuple(range(-labels, 0))
    d = h.shape[-1]
    covariance, logdet, ok = _inverse(j, active)
    mean = _mv(covariance, _face(active, h))
    volume = d * jnp.log(2 * jnp.pi) - logdet
    relative, shift = center(a, axes)
    logs, z = _log_weights(relative + .5 * (volume + _dot(h, mean)), axes)
    z = z + shift
    entropy = jnp.sum(jnp.exp(logs) * (.5 * (volume + d) - _face(active, logs)), axis=axes)
    proper = (_valid(natural) & jnp.all(ok) & jnp.all(jnp.isfinite(z))
              & jnp.all(~active | jnp.isfinite(logs)) & jnp.isfinite(entropy).all())
    return Tilt(Moments(logs, mean, _face(active, covariance)), z, entropy, proper)


def canonical(belief):
    """Normalized labeled density, including each conditional's volume."""
    logs, mean, covariance = belief
    active = jnp.isfinite(logs)
    j, logdet, ok = _inverse(covariance, active)
    h = _mv(j, mean)
    a = logs - .5 * (mean.shape[-1] * jnp.log(2 * jnp.pi) + logdet + _dot(mean, h))
    result = Natural(a, _face(active, h), _face(active, j))
    return result, jnp.all(ok) & _valid(result) & jnp.all(jnp.any(active, axis=-1))


def quotient(projected, cavity):
    """Divide on a fixed face and remove one common log scale per message."""
    active = jnp.isfinite(projected.constant)
    delta = jax.tree.map(lambda p, c: _face(active, p) - _face(active, c), projected, cavity)
    first = jnp.argmax(active, axis=-1, keepdims=True)
    origin = jnp.take_along_axis(delta.constant, first, axis=-1)
    return delta._replace(constant=jnp.where(active, delta.constant - origin, -jnp.inf))


def collapse(log_mass, mean, covariance):
    """Sum out the last label using conditional log weights and centered scatter."""
    conditional, mass = _log_weights(log_mass, -1)
    weights = jnp.exp(conditional)
    k, d = mean.shape[-2:]
    m, v = jax.vmap(_collapsed_moments)(
        weights.reshape(-1, k), mean.reshape(-1, k, d), covariance.reshape(-1, k, d, d))
    return Moments(mass, m.reshape(*mass.shape, d), _symmetric(v).reshape(*mass.shape, d, d))


def endpoint(pair, *, right):
    """Project a [source, destination] pair conditional on the retained label."""
    d = pair.mean.shape[-1] // 2
    if right:
        return collapse(pair.log_mass.swapaxes(-1, -2), pair.mean[..., d:].swapaxes(-2, -3),
                        pair.covariance[..., d:, d:].swapaxes(-3, -4))
    return collapse(pair.log_mass, pair.mean[..., :d], pair.covariance[..., :d, :d])


def gaussian_adapter(hybrid, ordinary):
    """Broadcast an ordinary cavity inward. Divide *after* projecting the full tilt."""
    if any(x.shape != y.shape[1:] or x.dtype != y.dtype for x, y in zip(ordinary, hybrid, strict=True)):
        raise ValueError("incompatible Gaussian port")
    incoming = jax.tree.map(lambda x, y: jnp.broadcast_to(x[None], y.shape), ordinary, hybrid)
    tilt = normalize(plus(hybrid, incoming))
    projected = collapse(*tilt.belief)
    marginal, proper = canonical(jax.tree.map(lambda x: x[None], projected))
    outgoing = jax.tree.map(lambda x: x[0], quotient(marginal, jax.tree.map(lambda x: x[None], ordinary)))
    return Adapter(tilt, incoming, outgoing, tilt.proper & proper & _valid(outgoing))


def categorical_adapter(hybrid, log_cavity):
    """Broadcast a categorical potential. The exterior message integrates out x."""
    if log_cavity.shape != hybrid.constant.shape or log_cavity.dtype != hybrid.constant.dtype:
        raise ValueError("incompatible categorical port")
    incoming = Natural(log_cavity, jnp.zeros_like(hybrid.linear), jnp.zeros_like(hybrid.precision))
    tilt = normalize(plus(hybrid, incoming))
    active = jnp.isfinite(tilt.belief.log_mass)
    logits = jnp.where(active, tilt.belief.log_mass - _face(active, log_cavity), -jnp.inf)
    return Adapter(tilt, incoming, _log_weights(logits, -1)[0], tilt.proper)


def affine_channel(matrix, bias, covariance, active):
    """One destination-selected Gaussian channel, indexed by destination [K,d,d]."""
    noise, logdet, ok = _inverse(covariance, active)
    h, j = joint_blocks(jnp.zeros_like(bias[0]), jnp.zeros_like(matrix[0]),
                        jnp.zeros_like(bias[0]), jnp.zeros_like(matrix[0]), matrix, bias, noise)
    d = bias.shape[-1]
    # joint_blocks is in [out,in] order. D12 owns [x_t,x_{t+1}].
    h = jnp.roll(h, d, axis=-1)
    j = jnp.roll(j, (d, d), axis=(-2, -1))
    a = -.5 * (_dot(bias, _mv(noise, bias)) + logdet + d * jnp.log(2 * jnp.pi))
    result = Natural(a, h, _symmetric(j))
    return result, jnp.all(ok) & _valid(result)


def pair_tilt(channel, gate, left, right):
    """Joint over [x,y] in an optional batch of transition regions."""
    a = (gate.constant + channel.constant[..., None, :]
         + left.constant[..., :, None] + right.constant[..., None, :])
    h = channel.linear[..., None, :, :]
    j = channel.precision[..., None, :, :, :]
    d = left.linear.shape[-1]
    x = gate.linear + left.linear[..., :, None, :]
    y = right.linear[..., None, :, :]
    hx = h[..., :d] + x
    hy = jnp.broadcast_to(h[..., d:] + y, hx.shape)
    xx = j[..., :d, :d] + gate.precision + left.precision[..., :, None, :, :]
    xy = jnp.broadcast_to(j[..., :d, d:], xx.shape)
    yy = jnp.broadcast_to(j[..., d:, d:] + right.precision[..., None, :, :, :], xx.shape)
    top = jnp.concatenate((xx, xy), -1)
    bottom = jnp.concatenate((xy.swapaxes(-1, -2), yy), -1)
    potential = Natural(a, jnp.concatenate((hx, hy), -1), jnp.concatenate((top, bottom), -2))
    return normalize(potential, labels=2)
