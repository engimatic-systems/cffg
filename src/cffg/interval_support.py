"""Intersect scalar restrictions sharing an equality class before projecting."""

from collections import defaultdict
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from cffg._immutable import FrozenMap
from cffg.runtime_types import RunStatus, _replace


@dataclass(frozen=True)
class IntervalSupport:
    """Static row layout with no model values or cached observation history."""

    groups: tuple
    overlaps: tuple
    edge_classes: FrozenMap
    coordinates: FrozenMap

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
        edge_classes = FrozenMap({edge.name: root(edge.slot0) for edge in arena.edges.values() if edge.dim})
        coordinates = FrozenMap({key: (sites[block[0][0]].members[block[0][1]], *block[0])
                                 for key, block in by_coordinate.items()})
        return cls(tuple(groups), overlaps, edge_classes, coordinates)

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

    def command(self, engine, result, edge, indices):
        """Return certified tilted means. Mask the complete command on any failed check."""
        state = result.state
        missing = np.full(len(indices), np.nan, dtype=state.g_eta.dtype)
        if (result.status is not RunStatus.CONVERGED or not result.free_energies
                or not np.isfinite(result.free_energies[-1])
                or not np.isfinite(result.outer_residual)):
            return missing
        mean, covariance = engine.gaussian_marginal(state, edge)
        values = mean[list(indices)].copy()
        owner = self.edge_classes[edge]
        sites = [self.coordinates.get((owner, i)) for i in indices]
        if not any(sites):
            return values if np.isfinite(values).all() else missing
        stats = engine.kernel_readouts(state)
        pairs = list(self._pairs(engine.arena, state))
        # Compare in the physical units of the first and second moments. The
        # root tolerance is measured in the whitened outer coordinates.
        tolerance = max(256 * np.finfo(values.dtype).eps, 8 * result.outer_residual)
        for position, (coordinate, site) in enumerate(zip(indices, sites, strict=True)):
            if site is None:
                continue
            member, group, row = site
            local = stats[member]
            if not local["proper"]:
                return missing
            m = local["tilted_mean"][coordinate]
            v = local["tilted_covariance"][coordinate, coordinate]
            if not (np.isfinite(m) and v > 0 and np.isfinite(v)):
                return missing
            if (abs(m - mean[coordinate]) > tolerance * (1 + abs(m))
                    or abs(v - covariance[coordinate, coordinate]) > tolerance * (1 + v)):
                return missing
            contributors = next((block for block in self.overlaps if block[0] == (group, row)),
                                ((group, row),))
            for g, i in contributors:
                lower, upper = np.asarray(pairs[g][i])
                if not lower <= m <= upper:
                    return missing
            values[position] = m
        return values if np.isfinite(values).all() else missing

    def empty(self, arena, state):
        pairs = (state.params[paths["intersection"]] for paths, _ in self.groups) if self.overlaps else self._pairs(arena, state)
        return any(np.any(row[:, 0] >= row[:, 1]) for row in map(np.asarray, pairs))
