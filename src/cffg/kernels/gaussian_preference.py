"""Eliminate one linear Gaussian preference parent at a predicted marginal.

The parent cavity is an unnormalized potential. Only the conditional
integral and projected marginal need positive definite precision.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from cffg.kernels import gauss


class Parent(NamedTuple):
    matrix: jax.Array
    eta: jax.Array
    precision: jax.Array
    # Factorized updates read the prior sweep's predictive coordinate.
    prediction: tuple[jax.Array, jax.Array] | None = None


class Conditional(NamedTuple):
    shift: jax.Array
    gain: jax.Array
    covariance: jax.Array
    curvature: jax.Array
    tilt: jax.Array
    proper: jax.Array
    waiting: jax.Array


def _sym(x):
    return x / 2 + x.T / 2


def conditional(parent, offset, precision):
    """Solve for E[w|y] = shift + gain (y-offset) and its effective cost."""
    B, h, L, prediction = parent
    cross = B.T @ precision
    T = L + _sym(cross @ B)
    # Scale before testing conditional rank. Never shift a singular integral.
    resolved = gauss._pd_ok(T) & gauss._resolved_precision(T)
    waiting = ~resolved & (L == 0).all() & (h == 0).all()
    identity = jnp.eye(len(h), dtype=T.dtype)
    scale = jnp.sqrt(jnp.where(jnp.diag(T) > 0, jnp.diag(T), 1.))
    system = T / scale[:, None] / scale[None, :]
    rhs = jnp.column_stack((h, cross, identity)) / scale[:, None]
    solved = gauss._pd_solve(system, rhs) / scale[:, None]
    n = len(offset)
    shift, gain = solved[:, 0], solved[:, 1:1+n]
    covariance = _sym(solved[:, 1+n:])
    proper = resolved & gauss._symmetry_ok(L) & gauss._pd_ok(covariance) & jnp.isfinite(solved).all()
    if prediction is None:
        # Congruence form of the Schur complement also retains weak signed
        # curvature when the conditional tracks y almost exactly.
        curvature = gauss.conditional_curvature(B, L, precision, gain)
        tilt = gain.T @ h
    else:
        e, P = prediction
        empty = (e == 0).all() & (P == 0).all()
        proper &= empty | gauss._pd_ok(P)
        # A vacuous first sweep initializes the mean at the offset. The
        # outer fixed point enforces agreement with the actual prediction.
        center = jnp.where(empty, 0., gauss._pd_solve(P, e) - offset)
        curvature = precision
        tilt = cross.T @ (shift + gain @ center)
    return Conditional(shift, gain, covariance, curvature, tilt, proper, waiting)


def feedback(parent, conditional, offset, precision, mean, covariance):
    """Return the parent site and actual preference risk, excluding cavity energy."""
    B, h, L, prediction = parent
    a, K, S = conditional.shift, conditional.gain, conditional.covariance
    u = a + K @ (mean - offset)
    error = mean - offset - B @ u
    residual = jnp.eye(len(mean), dtype=mean.dtype)
    if prediction is None:
        residual -= B @ K
        projected = _sym(S + K @ covariance @ K.T)
        # Factor the site quotient before subtracting. U^-1 - L loses
        # the entire message for a concentrated parent. I - S L = K B.
        weight = gauss._pd_solve(projected, K)
        eta = weight @ (mean - offset - covariance @ (K.T @ h))
        lam = _sym(weight @ (B - covariance @ (K.T @ L)))
        proper = gauss._pd_ok(projected) & gauss._pd_ok(L + lam)
    else:
        cross = B.T @ precision
        eta, lam = cross @ (mean - offset), _sym(cross @ B)
        proper = True
    variance = residual @ covariance @ residual.T + B @ S @ B.T
    cost = (error @ precision @ error + jnp.sum(precision * variance)) / 2
    ok = proper & jnp.isfinite(eta).all() & jnp.isfinite(lam).all()
    return (eta, lam), cost, ok
