"""Shape-local gathers and scatters shared by runtime consumers."""

from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np

from cffg.compiler.compiled import NEG
from cffg.kernels.runtime import parameters


class MessageLayout(Protocol):
    def message_indices(self, slots: np.ndarray | int, card: int) -> np.ndarray: ...


class GaussianLayout(Protocol):
    def g_eta_indices(self, slots: np.ndarray | int, dim: int) -> np.ndarray: ...

    def g_lam_indices(self, slots: np.ndarray | int, dim: int) -> np.ndarray: ...


class ObservationLayout(Protocol):
    def g_obs_indices(self, rows: np.ndarray | int, dim: int) -> np.ndarray: ...


def _disc_rows(
    arena: MessageLayout,
    messages: jax.Array,
    slots: np.ndarray,
    cards: tuple[int, ...],
) -> jax.Array:
    """Gather logical discrete slots into one shape-local padded block.

    Padding exists only in this transient rule input and only to the maximum
    role cardinality of one homogeneous factor group. Persistent storage is
    exactly segmented, so an unrelated model-wide outlier cannot widen it.
    """
    width = max(cards)
    if len(cards) > 10 and min(cards) == width:
        return messages[arena.message_indices(slots, width)]
    blocks = []
    for role, card in enumerate(cards):
        block = messages[arena.message_indices(slots[..., role], card)]
        blocks.append(
            jnp.pad(
                block,
                [(0, 0)] * (block.ndim - 1) + [(0, width - card)],
                constant_values=NEG,
            )
        )
    return jnp.stack(blocks, axis=-2)


def _disc_both(
    arena: MessageLayout,
    messages: jax.Array,
    slots: np.ndarray,
    cards: tuple[int, ...],
) -> jax.Array:
    """Gather both logical slots per VMP edge as ``[M, R, 2, local_k]``."""
    width = max(cards)
    blocks = []
    for role, card in enumerate(cards):
        block = messages[arena.message_indices(slots[:, role, :], card)]
        blocks.append(
            jnp.pad(block, ((0, 0), (0, 0), (0, width - card)), constant_values=NEG)
        )
    return jnp.stack(blocks, axis=1)


def _set_disc_rows(
    arena: MessageLayout,
    messages: jax.Array,
    slots: np.ndarray,
    cards: tuple[int, ...],
    rows: jax.Array,
) -> jax.Array:
    """Scatter a shape-local ``[..., R, local_k]`` rule output exactly."""
    # Compiled tight batches fire disjoint directed outputs. Reserved rows
    # can share a discard address, which precludes the uniqueness promise.
    unique = getattr(arena, "unique_message_writes", False)
    if len(cards) > 10 and min(cards) == max(cards):
        indices = arena.message_indices(slots, cards[0])
        return messages.at[indices].set(rows[..., :cards[0]], unique_indices=unique)
    if len(cards) == 1:
        indices = arena.message_indices(slots[..., 0], cards[0])
        return messages.at[indices].set(rows[..., 0, :cards[0]], unique_indices=unique)
    indices, values = [], []
    for role, card in enumerate(cards):
        indices.append(arena.message_indices(slots[..., role], card).reshape(-1))
        values.append(rows[..., role, :card].reshape(-1))
    return messages.at[jnp.concatenate(indices)].set(jnp.concatenate(values), unique_indices=unique)


def _set_disc_block(
    arena: MessageLayout,
    messages: jax.Array,
    slots: np.ndarray,
    card: int,
    rows: jax.Array,
) -> jax.Array:
    return messages.at[arena.message_indices(slots, card)].set(rows[..., :card])


def gaussian_inputs(arena, group, params, messages, observations, masks):
    """Gather live selector and tap cavities from the same pre-update state."""
    local = parameters(group, params)
    if group.s_gather is not None:
        local["selector"] = messages[arena.message_indices(group.s_gather, 2)]
    return gaussian_tap_parameters(group, local, observations, masks)


def gaussian_tap_parameters(group, params, observations, masks, rows=None):
    """Gather observed values and active masks for the roles with compiled equality taps."""
    if not group.taps:
        return params
    local = dict(params)
    for tap in group.taps:
        indices, address = jnp.asarray(tap.indices), jnp.asarray(tap.rows)
        if rows is not None:
            indices, address = indices[rows], address[rows]
        local[f"point{tap.role}"] = observations[indices]
        local[f"bound{tap.role}"] = (address >= 0) & (masks[jnp.maximum(address, 0)] != 0)
    return local


def _gauss_rows(
    arena: GaussianLayout,
    eta: jax.Array,
    lam: jax.Array,
    slots: np.ndarray,
    dims: tuple[int, ...],
) -> tuple[jax.Array, jax.Array]:
    """Gather Gaussian segments into one shape-local padded rule block."""
    width = max(dims)
    eta_blocks, lam_blocks = [], []
    for role, dim in enumerate(dims):
        e = eta[arena.g_eta_indices(slots[..., role], dim)]
        l = lam[arena.g_lam_indices(slots[..., role], dim)]
        eta_blocks.append(jnp.pad(e, [(0, 0)] * (e.ndim - 1) + [(0, width - dim)]))
        lam_blocks.append(
            jnp.pad(l, [(0, 0)] * (l.ndim - 2) + [(0, width - dim), (0, width - dim)])
        )
    return jnp.stack(eta_blocks, axis=-2), jnp.stack(lam_blocks, axis=-3)


def _set_gauss_block(
    arena: GaussianLayout,
    eta: jax.Array,
    lam: jax.Array,
    slots: np.ndarray,
    dim: int,
    eta_rows: jax.Array,
    lam_rows: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return (
        eta.at[arena.g_eta_indices(slots, dim)].set(eta_rows[..., :dim]),
        lam.at[arena.g_lam_indices(slots, dim)].set(lam_rows[..., :dim, :dim]),
    )


def _obs_rows(
    arena: ObservationLayout, observations: jax.Array, rows: np.ndarray, dim: int
) -> jax.Array:
    return observations[arena.g_obs_indices(rows, dim)]
