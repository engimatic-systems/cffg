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


def common_subspace(evidence):
    """Compare row spaces after shared equilibration, before Gram rounding.

    All inactive rows were replaced by the first live component. For x in
    physical units and z = V.T D x, use x = inv(D) V z on the quotient.
    The reverse map for canonical vectors is D V, including the units.
    """
    rows, ranks = jax.lax.stop_gradient(evidence.generator), evidence.rank
    d = rows.shape[-1]
    identity = jnp.eye(d, dtype=rows.dtype)
    equal = (ranks == ranks[0]).all()
    resolved = evidence.resolved.all()
    if d == 1:
        return Subspace(identity, identity, jnp.zeros_like(identity), equal, resolved)

    # Normalize rows before choosing shared column units. A zero generator
    # contributes no direction regardless of the divisor used to represent it.
    scales = jnp.max(jnp.abs(rows), axis=-1, keepdims=True)
    rows = rows / jnp.where(scales > 0, scales, 1.)
    scale = jnp.max(jnp.abs(rows), axis=(0, 1))
    scale = jnp.where(scale > 0, scale, 1.)
    rows = rows / scale
    _, singular, vt = jnp.linalg.svd(rows[0], full_matrices=True)
    keep = jnp.arange(d) < ranks[0]
    basis = vt.T * keep
    residual = rows - (rows @ basis) @ basis.T
    # The backward error of an orthogonal projection grows with its dimensions.
    error = 32 * max(rows.shape[-2:]) * jnp.finfo(rows.dtype).eps
    same = (jnp.max(jnp.abs(residual), axis=(-1, -2))
            <= error * jnp.max(jnp.abs(rows), axis=(-1, -2))).all()
    rank = (singular > error * singular[0]).sum()
    full = (ranks == d).all()
    common = equal & (same | full)
    resolved &= (rank == ranks[0]) | full
    # Leave full-rank arithmetic and its derivatives in the original coordinates.
    partial = common & ~full & (ranks[0] > 0)
    return Subspace(jnp.where(partial, basis / scale[:, None], identity),
                    jnp.where(partial, basis * scale[:, None], identity),
                    jnp.where(partial, jnp.diag((~keep).astype(rows.dtype)), 0.),
                    common, resolved)
