"""D3 point conditioning. A missing output integrates to one in every regime."""

import jax
import jax.numpy as jnp

from cffg import gauss, mixg
from cffg.gaussian_components import _column_evidence
from cffg.mixture_subspace import common_subspace
from cffg.mixture_evidence import node_constant


def _matvec(a, x):
    return (a @ x[..., None])[..., 0]


def _outer(x, y):
    return x[..., :, None] * y[..., None, :]


def _likelihood(y, a, b, w):
    atw = a.swapaxes(-1, -2) @ w
    return _matvec(atw, y - b), atw @ a


def _log_integral(eta, precision, y, a, b, w, incoming_eta, incoming_precision):
    """Gaussian integral in input coordinates, retaining the Jacobian.

    Evaluate both quadratics at the mode to avoid subtracting large constants.
    """
    mean = gauss._pd_solve(precision, eta[..., None])[..., 0]
    residual = y - b - _matvec(a, mean)
    value = node_constant(residual, w)
    value += (mean * (incoming_eta - .5 * _matvec(incoming_precision, mean))).sum(-1)
    return value + .5 * (mean.shape[-1] * mixg._LOG2PI - gauss._pd_logdet(precision))


def _backward(le, y, active, a, b, w):
    support, (a, b, w) = mixg._active_components(le, a, b, w)
    eta, precision = _likelihood(y, a, b, w)
    dim = a.shape[-1]
    identity = jnp.eye(dim, dtype=a.dtype)
    evidence = jax.vmap(
        lambda matrix: _column_evidence(jnp.eye(len(matrix), dtype=a.dtype), matrix, 0.)
    )(a)
    space = common_subspace(evidence)
    h, j = space.restrict(eta, precision)
    informative = space.common & space.resolved & (evidence.rank[0] > 0)
    safe = jnp.where(informative, j, identity)
    mass = _log_integral(h, safe, y, a @ space.embedding, b, w, 0., jnp.zeros_like(identity))
    collapsed = mixg._collapse(le + mass, h, safe, support=support)
    h, j = space.lift(collapsed.eta, collapsed.precision)
    # A single observed Gaussian likelihood is already in canonical form.
    first = jnp.argmax(support)
    single = support.sum() == 1
    valid = evidence.valid.all() & support.any() & jnp.isfinite(eta).all() & jnp.isfinite(precision).all()
    h = jnp.where(single, eta[first], jnp.where(informative, h, 0.))
    j = jnp.where(single, precision[first], jnp.where(informative, j, 0.))
    return (jnp.where(active, mixg._nan_unless(valid, h), 0.),
            jnp.where(active, mixg._nan_unless(valid, j), 0.))


def _condition(le, ei, li, y, active, p):
    supported = mixg._selector_support(le)
    w = p.precision
    if p.matrix is None:
        log_mass = node_constant(y - p.mean, w)
        mean = covariance = None
        cost = jnp.where(active, -log_mass, 0.)
        joint_ok = gauss._pd_ok(w)
    else:
        a, b = p.matrix, p.offset
        h, j = _likelihood(y, a, b, w)
        precision = li + jnp.where(active, j, 0.)
        eta = ei + jnp.where(active, h, 0.)
        identity = jnp.eye(len(ei), dtype=ei.dtype)
        joint_ok = gauss._pd_ok(precision)
        safe = jnp.where(joint_ok[:, None, None], precision, identity)
        covariance = gauss._pd_inverse(safe)
        mean = _matvec(covariance, eta)

        proper_input = gauss._pd_ok(li)
        prior_cov = gauss._pd_inverse(jnp.where(proper_input, li, identity))
        innovation = y - b - a @ (prior_cov @ ei)
        predictive = gauss._pd_inverse(w) + a @ prior_cov @ a.swapaxes(-1, -2)
        normalized = node_constant(innovation, gauss._pd_inverse(predictive))
        integral = _log_integral(eta, safe, y, a, b, w, ei, li)
        # Wait for all live tilts. A singular zero-weight branch has no
        # integral and must not erase the Jacobians of supported branches.
        ready = jnp.all(~supported | joint_ok)
        log_mass = jnp.where(proper_input, normalized, jnp.where(ready & joint_ok, integral, 0.))
        residual = y - b - _matvec(a, mean)
        expected = node_constant(residual, w) - .5 * jnp.einsum("kij,kji->k", j, covariance)
        cost = gauss._neg_entropy(safe) - jnp.where(active, expected, 0.)
    log_mass = jnp.where(active, log_mass, 0.)
    rho, valid = mixg._exact_probability(le, log_mass)
    valid &= jnp.all(~supported | (joint_ok & jnp.isfinite(cost)))
    neg_entropy = (rho * jnp.log(jnp.where(rho > 0, rho, 1.))).sum()
    energy = neg_entropy + (rho * jnp.where(supported, cost, 0.)).sum()
    return (log_mass, jnp.where(valid, energy, jnp.inf), jnp.where(active, rho, 0.),
            mean, covariance, valid)


def _inputs(selector, eta, precision, params, y, mask):
    active = mask != 0
    y = jnp.where(active[:, None], y, 0.)
    if params.matrix is None:
        ei = li = None
    else:
        dim = params.matrix.shape[-1]
        ei, li = eta[:, 1, :dim], precision[:, 1, :dim, :dim]
    return selector, ei, li, y, active, params


def messages(selector, eta, precision, params, y, mask):
    args = _inputs(selector, eta, precision, params, y, mask)
    _, ei, li, y, active, p = args
    evidence = jax.vmap(_condition)(*args)[0]
    to_selector = evidence - evidence.max(axis=-1, keepdims=True)
    if p.matrix is None:
        forward = mixg.mix_forward(selector, p.mean, p.precision)
        backward = ()
    else:
        forward = mixg.mixlin_forward(ei, li, selector, p.matrix, p.offset, p.precision)
        backward = (jax.vmap(_backward)(selector, y, active, p.matrix, p.offset, p.precision),)
    outgoing = (jnp.where(active[:, None], 0., forward[0]),
                jnp.where(active[:, None, None], 0., forward[1]))
    return to_selector, (outgoing, *backward)


def energy(*inputs):
    return jax.vmap(_condition)(*_inputs(*inputs))[1]


def statistics(*inputs, centered):
    args = _inputs(*inputs)
    y = args[3]
    evidence, _, rho, mean, covariance, valid = jax.vmap(_condition)(*args)
    result = dict(log_evidence=evidence, responsibility=rho, proper=valid)
    output = jnp.broadcast_to(y[:, None, :], (*rho.shape, y.shape[-1]))
    yy = _outer(output, output)
    if mean is None:
        if centered:
            result.update(component_mean=output, component_covariance=jnp.zeros_like(yy))
        else:
            result.update(weighted_mean=rho[..., None] * output,
                          weighted_second=rho[..., None, None] * yy)
    elif centered:
        result.update(mean=jnp.concatenate((output, mean), -1), cov_yy=jnp.zeros_like(yy),
                      cov_yx=jnp.zeros_like(_outer(output, mean)), cov_xx=covariance)
    else:
        x = jnp.concatenate((mean, jnp.ones_like(mean[..., :1])), -1)
        xx = _outer(x, x).at[..., :-1, :-1].add(covariance)
        weight = rho[..., None, None]
        result.update(Syy=weight * yy, Syx=weight * _outer(output, x), Sxx=weight * xx)
    return result
