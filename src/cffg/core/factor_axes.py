"""Lossless changes of coordinates for serialized factor graphs.

An order contains the old index at every new position. Each physical array axis
consists of one or more contiguous variable blocks. A tied array is moved once,
after all occurrences agree on the same ordering.
"""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from cffg.core.gaussian_agent import GaussianFilterSpec, GaussianPlanSpec, HybridFilterSpec, HybridPlanSpec
from cffg.core.ir import AgentSpec, Template


# Ordered variable roles on each axis of a serialized blob (before compiler packing).
PARAMETER_AXES = {
    "categorical": {"statistic": ("out",)},
    "matrix_cat": {"matrix": ("out", "in")},
    "transition_mixture": {"matrices": ("selector", "out", "in")},
    "gaussian": {"mean": ("out",), "cov": ("out", "out")},
    "gaussian_linear": {"matrix": ("out", "in"), "offset": ("out",), "cov": ("out", "out")},
    "gaussian_mixture": {"mean": ("selector", "out"), "cov": ("selector", "out", "out")},
    "gaussian_mixture_linear": {
        "matrix": ("selector", "out", "in"), "offset": ("selector", "out"),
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
        self.uses = defaultdict(list)
        self.links = defaultdict(set)
        self.roles = {}
        self.unsupported = {}
        t = template
        for name, axis in (recipe_axes or {}).items():
            if name in t.variables:
                self.links["recipe", axis].add(name)
        counts = {f.edges["out"]: f.param_blobs["counts"] for f in t.factors.values()
                  if f.type == "dirichlet" and "counts" in f.param_blobs}
        for factor in t.factors.values():
            if factor.type == "equality":
                self.links["equality", factor.name].update(factor.edges.values())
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
                    if axis == "parents":
                        blocks.append(tuple(factor.edges[f"x{i}"] for i in range(len(factor.edges) - 1)))
                    else:
                        blocks.append((factor.edges[axis],))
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

    def _record(self, blob, role, blocks):
        if blocks not in self.uses[blob]:
            self.uses[blob].append(blocks)
        self.roles[blob] = role
        for index, names in enumerate(blocks):
            offset = 0
            for name in names:
                size = _size(self.template.variables[name])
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
        pending = [variable]
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(adjacent[name] - seen)
        return seen

    def affected_learnables(self, variable):
        """Owners whose parameter axes move with this variable."""
        names = self.connected(variable)
        blobs = {blob for blob, uses in self.uses.items()
                 if any(not names.isdisjoint(block) for use in uses for block in use)}
        return {name for name, owner in self.template.learnables.items()
                if not blobs.isdisjoint(owner.blobs)}

    def _agent(self, names, order, inverse, arrays):
        t, agent = self.template, self.template.agent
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
        if isinstance(agent, GaussianPlanSpec) and agent.action in names:
            agent = replace(agent, indices=tuple(int(inverse[i]) for i in agent.indices))
        if isinstance(agent, (HybridPlanSpec, HybridFilterSpec)):
            edge = agent.action if isinstance(agent, HybridPlanSpec) else t.ports[agent.selector_port].variable
            if edge in names:
                agent = replace(agent, commands=tuple(agent.commands[i] for i in order))
        return agent

    def permute(self, variable, order, arrays, *, priors=None, posteriors=None,
                observations=None, labels=None):
        """Return a staged lossless edit, including external DATA keyed by port."""
        t = self.template
        size = _size(t.variables[variable])
        order = tuple(order)
        if (not size or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                            for i in order) or sorted(order) != list(range(size))):
            raise ValueError("expected a bijection of the variable coordinates")
        names = self.connected(variable)
        inverse = np.argsort(order)
        for factor, edges in self.unsupported.items():
            if edges & names:
                raise ValueError(f"unmapped factor {factor!r} touches the permuted domain")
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
        changed = {}
        for blob, uses in self.uses.items():
            maps = {tuple(map(block_order, blocks)) for blocks in uses}
            if len(maps) > 1:
                raise ValueError(f"incompatible tied axis maps for {blob!r}")
            if maps and any(orders := maps.pop()):
                changed[blob] = orders
                staged[blob] = _take(arrays[blob], orders)
        agent = self._agent(names, order, inverse, staged)
        data, labels = dict(observations or {}), dict(labels or {})
        for port, value in data.items():
            edge = t.ports[port].variable
            if edge not in names or value is None:
                continue
            if t.variables[edge].dim:
                data[port] = np.take(value, order, axis=-1)
            else:
                if type(value) is bool or not isinstance(value, (int, np.integer)) or not 0 <= value < size:
                    raise ValueError(f"invalid categorical observation at {port!r}")
                data[port] = int(inverse[value])
        for name in names.intersection(labels):
            if len(labels[name]) != size:
                raise ValueError("label count disagrees with variable domain")
            labels[name] = [labels[name][i] for i in order]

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

        return PermutedGraph(replace(t, agent=agent), staged, learning(priors),
                             learning(posteriors), data, labels)
