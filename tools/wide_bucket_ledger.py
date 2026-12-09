"""Bucketed categorical node, interior-edge and fixed observation GFE ledger."""

import jax
import jax.numpy as jnp
import numpy as np

from cffg import efrules
from cffg.compiled import NEG
from cffg.ledger import make_belief_energy
from cffg.rules import gfe_energy
from wide_sparse_stages import _logsum, factor_tables, packed_values
from wide_stage_loop import capacity


@jax.jit
def _ledger(messages, values, nodes, edges, gfe):
    def terms(belief, log_factor, members, active, represented):
        logits = jnp.where(active, belief, -jnp.inf)
        sums = _logsum(logits, members, len(represented))
        normalized = logits - jnp.where(jnp.isfinite(sums[members]), sums[members], 0)
        probability = jnp.exp(normalized)
        expected = efrules.CATEGORICAL.negative_entropy_from_moments(
            probability, jnp.where(active, normalized - log_factor, 0), axis=None
        )
        return expected, jnp.all(~represented | jnp.isfinite(sums))

    reads, ids, owners, active, represented = nodes
    factor = values[ids]
    active &= (factor != NEG) & jnp.all(messages[reads] != NEG, axis=1)
    node_energy, nodes_ok = terms(
        factor + messages[reads].sum(axis=1), factor, owners, active, represented
    )
    left, right, owners, active, represented = edges
    active &= (messages[left] != NEG) & (messages[right] != NEG)
    edge_energy, edges_ok = terms(messages[left] + messages[right], 0, owners, active, represented)
    total = node_energy - edge_energy
    for addresses, current, channel, goal in gfe:
        incoming = jnp.where(current[:, None], messages[addresses], 0)
        ko = channel.shape[1]
        neutral = -jnp.log(jnp.asarray(ko, messages.dtype))
        channel = jnp.where(current[:, None, None], channel, neutral)
        goal = jnp.where(current[:, None], goal, neutral)
        local = gfe_energy(incoming, channel, goal)
        total += jnp.sum(jnp.where(current, local, 0))
    return jnp.where(nodes_ok & edges_ok, total, jnp.inf)


def _rows(rows, owners):
    n = max(owners, default=-1) + 1
    active = np.arange(capacity(len(owners))) < len(owners)
    represented = np.arange(capacity(max(n, 1))) < n
    padded = [
        np.pad(np.asarray(a), [(0, len(active) - len(a))] + [(0, 0)] * (np.ndim(a) - 1))
        for a in (*rows, owners)
    ]
    return tuple(map(jax.device_put, (*padded, active, represented)))


def bucket_ledger(arena, *, detailed=False):
    if (
        detailed
        or arena.semiring != "sum"
        or not arena.groups
        or arena.gfe_tm_groups
        or arena.gauss_groups
        or arena.dirichlet_groups
        or arena.constraint_groups
        or any(g.learned or g.goal_learned or g.mu3 for g in arena.gfe_groups)
        or any(
            g.mode != "bp"
            or g.type not in ("categorical", "equality", "matrix_cat", "transition_mixture")
            for g in arena.groups
        )
    ):
        return make_belief_energy(arena, detailed=detailed)
    count, nstates, _, _, _, tables, offsets = factor_tables(arena)
    groups = list(tables.values())
    owners = np.concatenate(
        [np.full(len(ids), i, np.int32) for i, (_, _, ids, _) in enumerate(groups)]
    )
    node = _rows(
        (np.concatenate([t[0] for t in groups]), np.concatenate([t[2] for t in groups])), owners
    )
    left, right, owners = [], [], []
    n = 0
    for card, pairs in arena.interior_slot_groups:
        pairs = np.asarray(pairs)
        left.extend(arena.message_indices(pairs[:, 0], card).ravel())
        right.extend(arena.message_indices(pairs[:, 1], card).ravel())
        owners.extend(np.repeat(np.arange(n, n + len(pairs)), card))
        n += len(pairs)
    edge = _rows(
        (np.asarray(left, dtype=np.int32), np.asarray(right, dtype=np.int32)),
        np.asarray(owners, dtype=np.int32),
    )
    composites = []
    for group in arena.gfe_groups:
        size = len(group.members)
        pad = capacity(size) - size
        addresses = np.pad(
            arena.message_indices(group.gather_z, group.cards[1]), ((0, pad), (0, 0))
        )
        composites.append(
            (
                group.name,
                pad,
                jax.device_put(addresses),
                jax.device_put(np.arange(size + pad) < size),
            )
        )

    def bfe(messages, g_eta, g_lam, g_obs, g_mask, ef_eta, ef_obs, ef_mask, params):
        data = []
        for name, pad, addresses, live in composites:
            data.append(
                (
                    addresses,
                    live,
                    jnp.pad(params[name + ":A"], ((0, pad), (0, 0), (0, 0))),
                    jnp.pad(params[name + ":c"], ((0, pad), (0, 0))),
                )
            )
        return _ledger(
            jnp.pad(messages, (0, nstates - count)),
            packed_values(params, offsets, messages.dtype),
            node,
            edge,
            tuple(data),
        )

    return bfe
