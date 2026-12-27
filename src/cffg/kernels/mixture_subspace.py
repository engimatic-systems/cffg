"""Coordinate changes for D3 backward likelihoods sharing an informative range."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Subspace(NamedTuple):
    embedding: jax.Array
    dual: jax.Array
    padding: jax.Array
    common: jax.Array
    resolved: jax.Array

    def restrict(self, eta, precision):
        # The unused block integrates to the same constant for every branch.
        # Both maps have zero columns there, so it cannot reach the state.
        h = eta @ self.embedding
        j = self.embedding.T @ precision @ self.embedding + self.padding
        return h, .5 * j + .5 * j.swapaxes(-1, -2)

    def lift(self, eta, precision):
        h = self.dual @ eta
        j = self.dual @ precision @ self.dual.T
        return h, .5 * j + .5 * j.T


def common_subspace(evidence, support=None):
    """Choose coordinates from the union of live generators, then check every row.

    Column-pivoted QR gives independent input coordinates. In pivot order
    the row space is [I, inv(R11) R12]. Keeping the pivots as coordinates
    avoids mixing very different physical scales in the projected precision.
    """
    rows, ranks = jax.lax.stop_gradient(evidence.generator), evidence.rank
    d = rows.shape[-1]
    identity = jnp.eye(d, dtype=rows.dtype)
    if support is None:
        support = jnp.ones_like(ranks, dtype=bool)
    rows = jnp.where(support[:, None, None], rows, 0.)
    rank = jnp.where(support, ranks, 0).max()
    equal = (~support | (ranks == rank)).all()
    resolved = (~support | evidence.resolved).all()
    if d == 1:
        return Subspace(identity, identity, jnp.zeros_like(identity), equal, resolved)

    # Fix shared column units before row equilibration. Empty axes stay zero.
    scale = jnp.max(jnp.abs(rows), axis=(0, 1))
    scale = jnp.where(scale > 0, scale, 1.)
    rows = rows / scale
    norms = jnp.max(jnp.abs(rows), axis=-1, keepdims=True)
    rows = rows / jnp.where(norms > 0, norms, 1.)
    design = rows.reshape(-1, d)
    _, r, pivots = jax.lax.linalg.qr(design, full_matrices=False, pivoting=True)
    r = jnp.pad(r, ((0, d - len(r)), (0, 0)))
    keep = jnp.arange(d) < rank
    # A shared coordinate must have a resolved pivot. Check residuals per
    # row so adding more selectors cannot hide an incompatible direction.
    error = 16 * max(rows.shape[-2:]) * jnp.finfo(rows.dtype).eps
    usable = (~keep | (jnp.abs(jnp.diag(r)) > error * jnp.abs(r[0, 0]))).all()
    left = jnp.where(keep[:, None] & keep, r, identity)
    right = jnp.where(keep[:, None] & ~keep, r, 0.)
    coefficients = jax.lax.linalg.triangular_solve(
        jnp.where(usable, left, identity), right, left_side=True,
    )
    chart = coefficients + identity * keep
    ordered = rows[..., pivots]
    residual = ordered - (ordered * keep) @ chart
    same = (jnp.abs(residual) <= 2 * error).all()
    full = rank == d
    common = equal & (same | full)
    resolved &= ~equal | full | usable
    partial = common & resolved & ~full & (rank > 0)
    permutation = identity[:, pivots]
    embedding = (permutation * keep) / scale[:, None]
    dual = (permutation @ chart.T) * scale[:, None]
    return Subspace(jnp.where(partial, embedding, identity),
                    jnp.where(partial, dual, identity),
                    jnp.where(partial, jnp.diag((~keep).astype(rows.dtype)), 0.),
                    common, resolved)
