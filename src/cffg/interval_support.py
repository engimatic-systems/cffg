"""Intersect scalar restrictions sharing an equality class before projecting."""

from collections import defaultdict
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from cffg.runtime_types import _replace


@dataclass(frozen=True)
class IntervalSupport:
    """Static row layout with no model values or cached observation history."""

    groups: tuple
    overlaps: tuple

    @classmethod
    def build(cls, arena):
        sites = [g for g in arena.gauss_groups
                 if g.kernel is not None and g.kernel.binding.objective == "interval EP"]
        if not sites:
            return None
        parents = {}

        def root(x):
            parents.setdefault(x, x)
            while parents[x] != x:
                parents[x] = parents[parents[x]]
                x = parents[x]
            return x

        for edge in arena.edges.values():
            if edge.dim:
                parents[root(edge.slot0)] = root(edge.slot1)
        for g in arena.gauss_groups:
            if g.type == "equality":
                for row in np.asarray(g.scatter):
                    for slot in row[1:]:
                        parents[root(slot)] = root(row[0])
        groups = []
        by_coordinate = defaultdict(list)
        for index, g in enumerate(sites):
            paths = dict(g.parameter_paths)
            rows = None
            if g.obs_rows is not None:
                rows = np.asarray(g.obs_rows)
            groups.append((paths, rows))
            axes = np.asarray(arena.log_params[paths["axis"]]).argmax(-1)
            for i, (axis, slot) in enumerate(zip(axes, np.asarray(g.scatter)[:, -1], strict=True)):
                by_coordinate[root(slot), axis].append((index, i))
        overlaps = tuple(tuple(block) for block in by_coordinate.values() if len(block) > 1)
        return cls(tuple(groups), overlaps)

    def _pairs(self, arena, state):
        for paths, rows in self.groups:
            raw = state.params[paths["bounds"]]
            if rows is not None:
                readings = state.g_obs[np.asarray(arena.g_obs_starts)[rows, None] + np.arange(2)]
                raw = jnp.where(state.g_mask[rows, None] != 0, readings, raw)
            yield raw

    def refresh(self, arena, state):
        """One active site per coordinate. Leave each density constant on its node."""
        if not self.overlaps:
            return state
        from cffg.reserved_parameters import ReservedParameters

        raw = list(self._pairs(arena, state))
        effective = list(raw)
        for first, *rest in self.overlaps:
            pairs = jnp.stack([raw[g][i] for g, i in (first, *rest)])
            g, i = first
            effective[g] = effective[g].at[i].set(jnp.stack([pairs[:, 0].max(), pairs[:, 1].min()]))
            for g, i in rest:
                limit = jnp.finfo(raw[g].dtype).max
                effective[g] = effective[g].at[i].set(jnp.array([-limit, limit], dtype=raw[g].dtype))
        params = dict(state.params)
        for (paths, _), pair in zip(self.groups, effective, strict=True):
            params[paths["intersection"]] = pair
            params[paths["combined"]] = jnp.ones_like(params[paths["combined"]])
        if isinstance(state.params, ReservedParameters):
            params = ReservedParameters.pack(params, state.params.rows)
        return _replace(state, params=params)

    def empty(self, arena, state):
        pairs = (state.params[paths["intersection"]] for paths, _ in self.groups) if self.overlaps else self._pairs(arena, state)
        return any(np.any(row[:, 0] >= row[:, 1]) for row in map(np.asarray, pairs))
