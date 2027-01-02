"""Immutable structural inputs to outer charts, without runtime parameters."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cffg.kernels._immutable import FrozenArray, ImmutableRecord
from cffg.compiler.compiled import Arena, EdgeInfo, GoalParameterPlan, ParameterPool


@dataclass(frozen=True)
class OuterStructure(ImmutableRecord):
    edges: Mapping[str, EdgeInfo]
    goal_parameter_plans: tuple[GoalParameterPlan, ...]
    message_starts: FrozenArray
    g_eta_starts: FrozenArray
    g_lam_starts: FrozenArray

    reservation: object = None
    dirichlet_ties: tuple[ParameterPool, ...] = ()

    @classmethod
    def from_arena(cls, arena: Arena, mask=None) -> "OuterStructure":
        # Range ports carry interval endpoints, never Gaussian latent variables.
        # Their DATA rows stay in the state but have no density to whiten.
        ranges = {
            int(slot) for group in arena.gauss_groups
            if group.kernel is not None and group.kernel.binding.objective == "interval EP"
            and group.observed_role is not None
            for slot in group.scatter[:, group.observed_role]
        }
        # A conditioned mixture emits no density on the observed coordinate.
        # Missing readings retain the predictive edge and its residual.
        if mask is not None:
            rows = np.asarray(mask)
            for group in arena.mix_groups:
                if group.obs_rows is not None:
                    slots = group.g_scatter[:, group.observed_role]
                    ranges.update(int(slot) for slot in slots[rows[np.asarray(group.obs_rows)] != 0])
        edges = arena.edges
        if ranges:
            edges = {name: edge for name, edge in edges.items()
                     if not edge.dim or ranges.isdisjoint((edge.slot0, edge.slot1))}
        return cls(
            edges,
            arena.goal_parameter_plans,
            arena.message_starts,
            arena.g_eta_starts,
            arena.g_lam_starts,
            arena.reservation,
            arena.dirichlet_ties,
        )

    def message_indices(self, slots: np.ndarray | int, card: int) -> np.ndarray:
        base = self.message_starts[np.asarray(slots, dtype=np.int64)]
        return base[..., None] + np.arange(card, dtype=np.int64)

    def g_eta_indices(self, slots: np.ndarray | int, dim: int) -> np.ndarray:
        base = self.g_eta_starts[np.asarray(slots, dtype=np.int64)]
        return base[..., None] + np.arange(dim, dtype=np.int64)

    def g_lam_indices(self, slots: np.ndarray | int, dim: int) -> np.ndarray:
        base = self.g_lam_starts[np.asarray(slots, dtype=np.int64)]
        block = np.arange(dim * dim, dtype=np.int64).reshape(dim, dim)
        return base[..., None, None] + block
