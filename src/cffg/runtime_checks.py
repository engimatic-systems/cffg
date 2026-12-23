"""Host runtime finiteness and exact-support checks over current State data."""

from dataclasses import dataclass, field
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from cffg._immutable import FrozenArray
from cffg.compiled import Arena
from cffg.execution.support import constraint_supported, host_log_support as _np_log_support
from cffg.execution import parameters as _parameters
from cffg.kernel_runtime import (
    KernelIdentity,
    discrete_potential as _disc_potential,
)
from cffg.kernel_runtime import (
    parameters as _kernel_params,
)
from cffg.runtime_types import State


def state_is_finite(state: State) -> bool:
    """All numeric runtime leaves must remain finite (NEG is finite)."""
    return all(
        bool(np.isfinite(np.asarray(leaf)).all())
        for leaf in jax.tree_util.tree_leaves(state)
    )


@dataclass(frozen=True)
class StateChecks:
    """Immutable support metadata; numerical parameters are read from State."""

    arena: Arena
    edge_groups: tuple[tuple[int, FrozenArray], ...] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "edge_groups", tuple(
            (card, FrozenArray(pairs)) for card, pairs in self.arena.support_slot_groups
        ))

    def has_zero_support(self, state: State) -> bool:
        """Whether an edge or ordinary factor belief has empty exact support.

        Support is tested in log space by exact comparison with the reserved
        NEG sentinel, never by exponentiating or applying a magnitude
        threshold. exp() underflows for legitimate small potentials, while a
        threshold only creates another false-zero boundary. For an edge, the
        two facing messages must each support a state; summing first would
        lose which operand (if either) carried NEG.

        Vectorized over each edge-cardinality bucket and each group's member
        stack: the check runs on every exact-path run, so a
        per-member Python loop would put an O(T) interpreter cost back into
        the O(E) schedule."""
        messages = np.asarray(state.messages)
        for card, pairs in self.edge_groups:
            support = _np_log_support(
                messages[self.arena.message_indices(pairs[:, 0], card)]
            ) & _np_log_support(messages[self.arena.message_indices(pairs[:, 1], card)])
            if not np.all(np.any(support, axis=-1)):
                return True

        for group in self.arena.groups:
            supports = [  # per role [M, card]: exact support of the incoming
                _np_log_support(
                    messages[self.arena.message_indices(group.gather[:, r], card)]
                )
                for r, card in enumerate(group.cards)
            ]
            n = len(group.members)
            if group.type == "equality":
                joint = np.logical_and.reduce(supports)  # [M, k]
                if not np.all(np.any(joint, axis=-1)):
                    return True
                continue
            if group.kernel.binding.supported is not None:
                live = group.kernel.binding.supported(
                    tuple(map(jnp.asarray, supports)), _kernel_params(group, state.params), group.cards
                )
                if not np.all(live):
                    return True
                continue
            factor_support = _np_log_support(
                _disc_potential(group, _kernel_params(group, state.params))
            )
            for role, card in enumerate(group.cards):
                shape = [n] + [1] * len(group.cards)
                shape[1 + role] = card
                factor_support = factor_support & supports[role].reshape(shape)
            if not np.all(np.any(factor_support.reshape(n, -1), axis=-1)):
                return True

        for constraint in self.arena.constraint_groups:
            parameters = _parameters.constraint_parameters(constraint, state.params)
            supports = [
                np.flatnonzero(
                    _np_log_support(
                        messages[self.arena.message_indices(constraint.gather[i], card)]
                    )
                ).tolist()
                for i, card in enumerate(constraint.cards)
            ]
            if any(not support for support in supports):
                return True
            if constraint.type == "exactly_k":
                possible = {0}
                for support in supports:
                    possible = {
                        total + value for total in possible for value in support
                    }
                feasible = int(np.asarray(parameters.threshold)) in possible
            elif constraint.type == "at_most_k":
                feasible = sum(min(support) for support in supports) <= int(
                    np.asarray(parameters.threshold)
                )
            elif constraint.type == "table":
                feasible = any(
                    all(int(row[i]) in supports[i] for i in range(len(supports)))
                    for row in np.asarray(parameters.table)
                )
            else:  # alldifferent, n/card <= 10 by compiler validation

                def match(i: int, used: set[int], *, supports=supports) -> bool:
                    if i == len(supports):
                        return True
                    return any(
                        value not in used and match(i + 1, used | {value})
                        for value in supports[i]
                    )

                feasible = match(0, set())
            if not feasible:
                return True
        return False


@lru_cache(maxsize=128)
def _domain_projector(cards, *, kernel=None, constraint=None):
    """Pin one role at a time, retaining labels with a supporting tuple.

    The last axis packs role domains end to end. A compact binding tests
    all group members together. The scan avoids a Cartesian potential or
    even a square array of all candidate masks.
    """
    offsets = np.cumsum(cards)[:-1].tolist()
    role = np.repeat(np.arange(len(cards)), cards)

    @jax.jit
    def project(domains, params):
        roles = jnp.asarray(role)
        positions = jnp.arange(sum(cards))

        def probe(i):
            pinned = domains & ((roles != roles[i]) | (positions == i))
            incoming = tuple(jnp.split(pinned, offsets, axis=-1))
            if kernel is not None:
                return kernel.binding.supported(incoming, params, cards)
            return constraint_supported(constraint, cards, incoming, params)

        return jax.lax.map(probe, positions).T

    return project


def evidence_contradiction(arena, state):
    """Prove emptiness by domain reduction, independent of variational messages.

    Every deletion lacks a supporting tuple even in a superset of feasible
    assignments. Each strict pass removes a label. A fixed point with live
    domains is inconclusive on loops.
    """
    from cffg.compiled import NEG
    from cffg.runtime_types import _replace

    mask = np.asarray(state.clamp_mask)
    live = ~mask | np.asarray(state.clamp_evidence)
    messages = np.asarray(state.messages)
    for port, slot in arena.data_slots.items():
        edge = arena.edges[arena.ports[port].variable]
        if not edge.dim and not edge.ef and not edge.param_shape:
            indices = arena.message_indices(slot, edge.card)
            live[indices] &= _np_log_support(messages[indices])

    pairs = [arena.message_indices(slots, card) for card, slots in arena.support_slot_groups]
    factors = []
    probes = []
    for group in arena.groups:
        roles = [arena.message_indices(group.gather[:, r], k) for r, k in enumerate(group.cards)]
        if group.type == "equality":
            factors.append((roles, None))
        elif group.kernel.binding.supported is not None:
            project = _domain_projector(group.cards, kernel=KernelIdentity(group.kernel))
            probes.append((np.concatenate(roles, axis=-1), project, _kernel_params(group, state.params)))
        else:
            value = _disc_potential(group, _kernel_params(group, state.params))
            if np.any(np.isnan(value) | np.isposinf(value)):
                raise ArithmeticError("nonfinite model potential")
            factors.append((roles, _np_log_support(value)))

    for plan in arena.constraint_groups:
        roles = [arena.message_indices(slot, k) for slot, k in zip(plan.gather, plan.cards, strict=True)]
        project = _domain_projector(plan.cards, constraint=plan.type)
        probes.append((np.concatenate(roles), project, _parameters.constraint_parameters(plan, state.params)))

    while True:
        before = live.sum()
        for indices in pairs:
            common = live[indices].all(axis=1)
            if not common.any(axis=-1).all():
                return True
            live[indices] = common[:, None, :]
        for roles, potential in factors:
            if potential is None:
                common = np.logical_and.reduce([live[idx] for idx in roles])
                for idx in roles:
                    np.logical_and.at(live, idx, common)
                continue
            possible = potential.copy()
            for r, idx in enumerate(roles):
                shape = [len(idx)] + [1] * len(roles)
                shape[r + 1] = idx.shape[-1]
                possible &= live[idx].reshape(shape)
            for r, idx in enumerate(roles):
                axes = tuple(i + 1 for i in range(len(roles)) if i != r)
                np.logical_and.at(live, idx, possible.any(axis=axes))
        for indices, project, params in probes:
            np.logical_and.at(live, indices, np.asarray(project(live[indices], params)))
        if live.sum() == before:
            break
    proof = _replace(state, messages=np.where(live, 0, NEG).astype(messages.dtype))
    return StateChecks(arena).has_zero_support(proof)
