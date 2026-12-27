"""Intersect scalar restrictions sharing an equality class before projecting."""

from collections import defaultdict
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from cffg.kernels._immutable import FrozenMap
from cffg.vm.runtime_types import RunStatus, _replace


@dataclass(frozen=True)
class _Site:
    member: str
    edge: str
    group: int
    row: int


def _matches(marginal, tilt, coordinate, tolerance):
    mean, covariance = marginal
    m = tilt["tilted_mean"][coordinate]
    v = tilt["tilted_covariance"][coordinate, coordinate]
    return (tilt["proper"] and np.isfinite(m) and np.isfinite(v) and v > 0
            and abs(m - mean[coordinate]) <= tolerance * (1 + abs(m))
            and abs(v - covariance[coordinate, coordinate]) <= tolerance * (1 + v))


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

        edge_by_slot = {}
        for edge in arena.edges.values():
            if edge.dim:
                edge_by_slot[edge.slot0] = edge_by_slot[edge.slot1] = edge.name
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
                site = _Site(g.members[i], edge_by_slot[slot], index, i)
                by_coordinate[root(slot), axis].append(site)
        overlaps = tuple(tuple(block) for block in by_coordinate.values() if len(block) > 1)
        edge_classes = FrozenMap({edge.name: root(edge.slot0) for edge in arena.edges.values() if edge.dim})
        return cls(tuple(groups), overlaps, edge_classes, FrozenMap(by_coordinate))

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
        from cffg.vm.reserved_parameters import ReservedParameters

        raw = list(self._pairs(arena, state))
        effective = list(raw)
        for first, *rest in self.overlaps:
            pairs = jnp.stack([raw[site.group][site.row] for site in (first, *rest)])
            g, i = first.group, first.row
            effective[g] = effective[g].at[i].set(jnp.stack([pairs[:, 0].max(), pairs[:, 1].min()]))
            for site in rest:
                g, i = site.group, site.row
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
        # The live ledger checks exact support, including empty intersections.
        energy = engine.bfe(state)
        # Allow for readout roundoff and the certified residual in the whitened chart.
        tolerance = max(256 * np.finfo(state.g_eta.dtype).eps, 8 * result.outer_residual)
        if (not np.isfinite(energy)
                or abs(energy - result.free_energies[-1]) > tolerance * (1 + abs(energy))):
            return missing

        # A downstream observation can invalidate an upstream action even
        # when the requested coordinate has no interval of its own.
        edges = [edge]
        edges.extend(site.edge for block in self.coordinates.values() for site in block)
        marginals = engine.gaussian_marginals(state, edges)
        stats = engine.kernel_readouts(state)
        pairs = tuple(map(np.asarray, self._pairs(engine.arena, state)))
        owner = self.edge_classes[edge]
        positions = {i: position for position, i in enumerate(indices)}
        values = marginals[edge][0][list(indices)]
        for (root, coordinate), block in self.coordinates.items():
            # The first site projects the intersection. All other branches
            # must agree with its moments and retain their own support.
            active = stats[block[0].member]
            m = active["tilted_mean"][coordinate]
            for site in block:
                lower, upper = pairs[site.group][site.row]
                marginal = marginals[site.edge]
                if not lower <= m <= upper or not _matches(marginal, active, coordinate, tolerance):
                    return missing
                if site != block[0] and not _matches(marginal, stats[site.member], coordinate, tolerance):
                    return missing
            if root == owner and coordinate in positions:
                if not _matches(marginals[edge], active, coordinate, tolerance):
                    return missing
                values[positions[coordinate]] = m
        return values if np.isfinite(values).all() else missing

    def empty(self, arena, state):
        pairs = (state.params[paths["intersection"]] for paths, _ in self.groups) if self.overlaps else self._pairs(arena, state)
        return any(np.any(row[:, 0] >= row[:, 1]) for row in map(np.asarray, pairs))
