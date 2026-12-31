"""Lossless changes of coordinates for serialized factor graphs.

An order contains the old index at every new position. Each physical array axis
consists of one or more contiguous variable blocks. A tied array is moved once,
after all occurrences agree on the same ordering.
"""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from cffg.core.equality_tree import dirichlet_trees
from cffg.core.gaussian_agent import GaussianFilterSpec, GaussianPlanSpec, HybridFilterSpec, HybridPlanSpec
from cffg.core.ir import GAUSSIAN_INTERVAL_TYPES, AgentSpec, Template
from cffg.core.plate_grid import PlateGrid
from cffg.core.plates import plate_prefix, expand_plates
from cffg.core.scoped_address import ScopedAddress


# Ordered variable roles on each axis of a serialized blob (before compiler packing).
PARAMETER_AXES = {
    "categorical": {"statistic": ("out",)},
    "matrix_cat": {"matrix": ("out", "in")},
    "transition_mixture": {"matrices": ("selector", "out", "in")},
    "gaussian": {"mean": ("out",), "cov": ("out", "out")},
    "gaussian_linear": {"matrix": ("out", "in"), "offset": ("out",), "cov": ("out", "out")},
    "gaussian_box_event": {"bounds": ("in", None)},
    "gaussian_mixture": {"mean": ("selector", "out"), "cov": ("selector", "out", "out")},
    "gaussian_mixture_linear": {
        "matrix": ("selector", "out", "in"), "offset": ("selector", "out"),
        "cov": ("selector", "out", "out"),
    },
    "gaussian_switched_affine": {
        "matrix": ("selector", "out", "parents"), "offset": ("selector", "out"),
        "cov": ("selector", "out", "out"),
    },
    "gaussian_affine": {"matrix": ("out", "parents"), "offset": ("out",), "cov": ("out", "out")},
    "noisy_max": {"leak": ("out",), "causes": ("out", "parents")},
    "additive_logit": {"bias": ("out",), "weights": ("out", "parents")},
}


@dataclass(frozen=True)
class PermutedGraph:
    template: Template
    arrays: dict
    priors: dict
    posteriors: dict
    observations: dict
    labels: dict
    affected_variables: frozenset[str]


def remap_gaussian_coordinates(template, names, order):
    """Move serialized coordinate references with retained Gaussian components.

    The order lists old indices at new positions. A new component (None)
    cannot take over an existing restriction or command.
    """
    positions = {old: new for new, old in enumerate(order) if old is not None}

    def position(old, owner):
        if old not in positions:
            raise ValueError(f"cannot remove coordinate {old} referenced by {owner!r}")
        return positions[old]

    def remap(t, prefix):
        factors = dict(t.factors)
        for name, factor in t.factors.items():
            if (factor.type == "gaussian_box_event" and prefix + factor.edges["selector"] in names
                    and tuple(order) != (0, 1)):
                raise ValueError(f"{prefix + name!r} requires fixed outside and inside labels")
            if factor.type not in GAUSSIAN_INTERVAL_TYPES:
                continue
            if (factor.type == "gaussian_range" and prefix + factor.edges["out"] in names
                    and tuple(order) != (0, 1)):
                raise ValueError(f"{prefix + name!r} requires fixed lower and upper DATA endpoints")
            if prefix + factor.edges["in"] in names:
                index = position(factor.interval_coordinate, prefix + name)
                factors[name] = replace(factor, interval_coordinate=index)
        plates = {}
        for name, plate in t.plates.items():
            # All copies of a compact variable share one coordinate convention.
            copy = prefix + plate_prefix(name, (0,) * len(plate.dims)) + "/"
            plates[name] = replace(plate, fragment=remap(plate.fragment, copy))
        return replace(t, factors=factors, plates=plates)

    result = remap(template, "")
    agent = result.agent
    if isinstance(agent, GaussianPlanSpec) and agent.action in names:
        indices = tuple(position(i, agent.action) for i in agent.indices)
        result.agent = replace(agent, indices=indices)
    return result


def permute_metadata(template, names, order, observations, labels):
    """Move bound DATA and display labels in the same frame as the factor axes."""
    data, labels = dict(observations or {}), dict(labels or {})
    inverse = np.argsort(order)
    for port, value in data.items():
        if port not in template.ports:
            raise ValueError(f"unknown observation port {port!r}")
        edge = template.ports[port].variable
        if edge not in names or value is None:
            continue
        if template.variables[edge].dim:
            data[port] = np.take(value, order, axis=-1)
        else:
            if type(value) is bool or not isinstance(value, (int, np.integer)) or not 0 <= value < len(order):
                raise ValueError(f"invalid categorical observation at {port!r}")
            data[port] = int(inverse[value])
    for key, values in labels.items():
        edge = key
        if key not in template.variables and key in template.ports:
            edge = template.ports[key].variable
        if edge in names:
            if len(values) != len(order):
                raise ValueError("label count disagrees with variable domain")
            labels[key] = [values[i] for i in order]
    return data, labels


def _size(variable):
    return variable.dim or variable.cardinality


def _take(value, orders):
    if value.ndim != len(orders):
        raise ValueError("parameter rank disagrees with the factor axis map")
    for axis, order in enumerate(orders):
        if order is not None:
            if len(order) != value.shape[axis]:
                raise ValueError("parameter extent disagrees with the factor axis map")
            value = np.take(value, order, axis=axis)
    return value


def _posterior(record, axes):
    """Transform the persistent conjugate statistics in their native coordinates."""
    if "alpha" in record:
        if set(record) != {"alpha"}:
            raise ValueError("unmapped categorical learning state")
        return {"alpha": _take(record["alpha"], next(iter(axes.values())))}
    center = axes.get("matrix", axes.get("mean"))
    if center is None:
        raise ValueError("unmapped learning state")
    if "matrix" in axes:
        leading = center[:-2]
        inputs = center[-1]
        augmented = None if inputs is None else (*inputs, len(inputs))
        shapes = {"m": (*center[:-1], augmented), "lam": (*leading, augmented, augmented),
                  "psi": (*leading, center[-2], center[-2]), "nu": leading}
    else:
        leading = center[:-1]
        shapes = {"mu": center, "psi": (*center, center[-1]), "nu": leading, "kappa": leading}
    result = {}
    for name, value in record.items():
        if name == "lam_root" and "lam" in shapes:
            root = _take(value, (*leading, None, augmented))
            if augmented is not None:
                # R.T R is the column precision. QR restores its canonical
                # positive-diagonal upper root without forming a Gram matrix.
                root = np.linalg.qr(root, mode="r")
                root *= np.sign(np.diagonal(root, axis1=-2, axis2=-1))[..., :, None]
            result[name] = root
        elif name in shapes:
            result[name] = _take(value, shapes[name])
        else:
            raise ValueError(f"unmapped learning parameter {name!r}")
    return result


class FactorAxisMap:
    """Collect every role, including repeated variables and tied parent slices."""

    def __init__(self, template: Template, recipe_axes=None):
        self.template = template
        self.uses = defaultdict(set)
        self.links = defaultdict(set)
        self.roles = {}
        self.readers = defaultdict(set)
        self.fragments = {}
        self.unsupported = {}
        # Plan against the canonical wiring and owner names. Only the compact
        # source template belongs in the edited document.
        t = self._flat = expand_plates(template)
        self._aliases = {}
        self._link_copies(template)
        self.link_recipe_axes(recipe_axes)
        self.carriers = defaultdict(set)
        counts = {}
        for prior, tree in dirichlet_trees(t.factors):
            blob = t.factors[prior].param_blobs.get("counts")
            if blob is not None:
                for var, _, _ in tree:
                    counts[var] = blob
                    self.carriers[blob].add(var)
        for factor in t.factors.values():
            if factor.type == "equality":
                self.links["equality", factor.name].update(factor.edges.values())
                continue
            if factor.type in GAUSSIAN_INTERVAL_TYPES:
                # Bounds have a fixed endpoint axis with no variable blocks.
                # A conflicting use of this same blob must still be detected.
                for blob in factor.param_blobs.values():
                    self.uses[blob].add(((),))
                continue
            if factor.type == "dirichlet":
                # Its counts take their axes from the consuming likelihood below.
                continue
            if factor.type not in PARAMETER_AXES:
                self.unsupported[factor.name] = set(factor.all_edges().values())
                continue
            parameters = dict(factor.param_blobs)
            for role, variable in factor.param_edges.items():
                if variable not in counts:
                    self.unsupported[factor.name] = set(factor.all_edges().values())
                else:
                    parameters[role] = counts[variable]
            for role, blob in parameters.items():
                axes = PARAMETER_AXES[factor.type].get(role)
                if axes is None:
                    self.unsupported[factor.name] = set(factor.all_edges().values())
                    continue
                blocks = []
                for axis in axes:
                    if axis is None:
                        blocks.append(())
                    elif axis == "parents":
                        count = len(factor.edges) - 1 - ("selector" in factor.edges)
                        blocks.append(tuple(factor.edges[f"x{i}"] for i in range(count)))
                    else:
                        blocks.append((factor.edges[axis],))
                self.readers[blob].add((factor.name, role))
                self._record(blob, role, tuple(blocks))
        for owner in t.learnables.values():
            if owner.family == "dirichlet":
                uses = [use for blob in owner.blobs for use in self.uses[blob]]
                for blob in owner.blobs:
                    for blocks in uses:
                        self._record(blob, "alpha", blocks)
        agent = t.agent
        if isinstance(agent, AgentSpec):
            for binding in agent.beliefs:
                self.links["belief", binding.name].update(
                    (t.factors[binding.prior].edges["out"], binding.posterior))
        elif isinstance(agent, (GaussianFilterSpec, HybridFilterSpec)):
            self.links["state", agent.prior].update(
                (t.factors[agent.prior].edges["out"], agent.posterior))
            regime = getattr(agent, "regime", None)
            if regime is not None and regime.transition:
                self.links["regime", regime.prior].update(
                    (t.factors[regime.prior].edges["out"], t.factors[regime.transition].edges["out"]))

    def _link_copies(self, template, prefix="", path=(), levels=()):
        """All copies of a compact variable use one coordinate convention."""
        for name, plate in template.plates.items():
            fragment = plate.fragment
            for index in PlateGrid(plate.dims):
                copy = prefix + plate_prefix(name, index) + "/"
                scope = (*path, name)
                chain = (*levels, (name, index))
                if scope not in self.fragments and fragment.factors:
                    anchor = ScopedAddress(chain, min(fragment.factors))
                    self.fragments[scope] = anchor, fragment
                # Chain and single-branch Broadcast can rename an edge. Its
                # factor role still identifies the actual edge after wiring.
                for factor in fragment.factors.values():
                    wired = self._flat.factors[copy + factor.name].all_edges()
                    for role, local in factor.all_edges().items():
                        edge = wired[role]
                        if edge != copy + local:
                            self._aliases[copy + local] = edge
                        self.links["plate", scope, local].add(edge)
                self._link_copies(fragment, copy, scope, chain)

    def link_recipe_axes(self, axes, prefix=""):
        for name, axis in (axes or {}).items():
            variable = self._aliases.get(prefix + name, prefix + name)
            if variable in self._flat.variables:
                self.links["recipe", prefix, axis].add(variable)

    def _record(self, blob, role, blocks):
        self.uses[blob].add(blocks)
        self.roles[blob] = role
        for index, names in enumerate(blocks):
            offset = 0
            for name in names:
                size = _size(self._flat.variables[name])
                self.links[blob, index, offset, size].add(name)
                offset += size

    def connected(self, variable):
        """Equality, tied tensor slices and rolling boundaries share a coordinate system."""
        adjacent = defaultdict(set)
        for group in self.links.values():
            if group:
                first = next(iter(group))
                adjacent[first].update(group)
                for name in group:
                    adjacent[name].add(first)
        seen = set()
        pending = [self._aliases.get(variable, variable)]
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(adjacent[name] - seen)
        return seen

    @property
    def flat(self):
        """Wired occurrences in the same namespace as the resolved arrays."""
        return self._flat

    def declarations(self, names):
        """Yield each compact declaration touched by expanded or aliased variables once."""
        for name in sorted(names & self.template.variables.keys()):
            yield None, self.template.variables[name], name
        for key, edges in self.links.items():
            if key[0] == "plate" and len(key) == 3 and not names.isdisjoint(edges):
                _, scope, local = key
                anchor, fragment = self.fragments[scope]
                if local in fragment.variables:
                    yield anchor, fragment.variables[local], min(edges)

    def block_starts(self, names, *, blobs=None):
        """Original offsets of each affected variable block, per axis of each blob."""
        def starts(block):
            result, offset = [], 0
            for name in block:
                if name in names:
                    result.append(offset)
                offset += _size(self._flat.variables[name])
            return tuple(result)
        return self.transforms(names, starts, blobs=blobs)

    def transforms(self, names, block_map, *, blobs=None):
        """Reconcile physical axis transforms before any tied reader changes."""
        for factor, edges in self.unsupported.items():
            if edges & names:
                raise ValueError(f"unmapped factor {factor!r} touches the edited domain")
        result = {}
        for blob, uses in self.uses.items():
            if blobs is not None and blob not in blobs:
                continue
            maps = {tuple(map(block_map, blocks)) for blocks in uses}
            if len(maps) > 1:
                raise ValueError(f"incompatible tied axis maps for {blob!r}")
            if maps and any(axes := maps.pop()):
                result[blob] = axes
        for factor in self.unsupported:
            if result.keys() & self._flat.factors[factor].param_blobs.values():
                raise ValueError(f"unmapped factor {factor!r} shares an edited parameter")
        return result

    def affected_learnables(self, variable):
        """Owners whose parameter axes move with this variable."""
        names = self.connected(variable)
        blobs = {blob for blob, uses in self.uses.items()
                 if any(not names.isdisjoint(block) for use in uses for block in use)}
        return {name for name, owner in self._flat.learnables.items()
                if not blobs.isdisjoint(owner.blobs)}

    def _agent(self, names, order, arrays):
        t, agent = self._flat, self.template.agent
        if agent is None or isinstance(agent, AgentSpec):
            return agent
        if t.factors[agent.prior].edges["out"] in names:
            agent = replace(agent, coordinates=tuple(agent.coordinates[i] for i in order))
        if isinstance(agent, GaussianFilterSpec):
            if agent.control_port is not None:
                if t.ports[agent.control_port].variable in names:
                    agent = replace(agent, commands=tuple(agent.commands[i] for i in order))
            elif t.factors[agent.transition].edges["out"] in names:
                arrays[agent.control_matrix] = np.take(arrays[agent.control_matrix], order, axis=0)
        if isinstance(agent, (HybridPlanSpec, HybridFilterSpec)):
            edge = agent.action if isinstance(agent, HybridPlanSpec) else t.ports[agent.selector_port].variable
            if edge in names:
                agent = replace(agent, commands=tuple(agent.commands[i] for i in order))
        return agent

    def permute(self, variable, order, arrays, *, priors=None, posteriors=None,
                observations=None, labels=None):
        """Return a staged lossless edit, including external DATA keyed by port.

        A scoped variable selects the coordinate convention of its whole plate
        fragment. Per-copy arrays keep their individual values in that frame.
        """
        t = self._flat
        variable = self._aliases.get(variable, variable)
        size = _size(t.variables[variable])
        order = tuple(order)
        if (not size or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                            for i in order) or sorted(order) != list(range(size))):
            raise ValueError("expected a bijection of the variable coordinates")
        names = self.connected(variable)
        for factor in t.factors.values():
            if factor.type == "noisy_max" and factor.edges["out"] in names:
                raise ValueError("noisy_max output is ordinal; only its parent states can be permuted")
        if any(_size(t.variables[name]) != size for name in names):
            raise ValueError("incompatible tied coordinate domains")

        def block_order(block):
            if names.isdisjoint(block):
                return None
            result = []
            for name in block:
                offset = len(result)
                indices = order if name in names else range(_size(t.variables[name]))
                result.extend(offset + i for i in indices)
            return tuple(result)

        staged = dict(arrays)
        changed = self.transforms(names, block_order)
        for blob, orders in changed.items():
            if blob not in arrays:
                raise ValueError(f"missing parameter {blob!r} on the permuted domain")
            staged[blob] = _take(arrays[blob], orders)
        agent = self._agent(names, order, staged)
        affected = names.union(alias for alias, edge in self._aliases.items() if edge in names)
        template = remap_gaussian_coordinates(replace(self.template, agent=agent), affected, order)
        data, labels = permute_metadata(t, affected, order, observations, labels)

        def learning(records):
            updated = dict(records or {})
            for name, record in updated.items():
                blobs = t.learnables[name].blobs
                axes = {self.roles[b]: changed[b] for b in blobs if b in changed}
                if axes:
                    if "matrix" not in axes and "mean" not in axes:
                        for b in blobs:
                            if self.roles.get(b) in ("matrix", "mean"):
                                axes[self.roles[b]] = (None,) * arrays[b].ndim
                    updated[name] = _posterior(record, axes)
            return updated

        return PermutedGraph(template, staged, learning(priors),
                             learning(posteriors), data, labels, frozenset(affected))
