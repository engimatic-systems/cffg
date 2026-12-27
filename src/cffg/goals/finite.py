"""Ordinary finite sample goals on the joint categorical assignments of a graph."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np

from cffg.core.edits import _attach_branches
from cffg.core.ir import BlobRef, ConstraintKind, FactorSpec, PortRole, VariableSpec
from cffg.kernels.registry import kernel_for

from .authoring import _Region, _Value, _integer, _ordered_labels
from .lowering import _require_builtin
from .numeric_units import validate_numeric_units
from .numeric_values import _Expression, exact, number


class FiniteGraph:
    """Add normalized categorical factors and copy a live value through equality."""

    def __init__(self, template, points, dtype, *, namespace="finite_goal"):
        self.template = template
        self.points = points
        self.dtype = dtype
        occupied = set(template.variables) | set(template.factors) | set(template.ports)
        occupied.update(template.blobs)
        occupied.update(points)
        occupied.update(b.path for b in template.blobs.values())
        i = 0
        while any(name.startswith(f"{namespace}_{i}_") for name in occupied):
            i += 1
        self.prefix = f"{namespace}_{i}_"
        self.serial = 0

    def name(self, label):
        self.serial += 1
        return f"{self.prefix}{label}_{self.serial}"

    def tap(self, edge):
        t = self.template
        ports = t.ports_of(edge)
        if ports and ports[0].role == PortRole.GOAL:
            del t.ports[ports[0].name]
            return edge
        prefix = self.name("tap")
        branch = f"{prefix}/sample"
        _attach_branches(t, edge, (branch,), PortRole.GLUE, prefix)
        return t.ports.pop(branch).variable

    def factor(self, kind, edges, role, array, name):
        _require_builtin(kind)
        self.points[name] = array
        self.template.blobs[name] = BlobRef(name, f"{name}.npy")
        self.template.factors[name] = FactorSpec(name, kind, edges, param_blobs={role: name})

    def deterministic(self, inputs, destinations, size, label):
        """A function of one or two categorical arguments with one unit per column."""
        target = self.name(label)
        self.template.variables[target] = VariableSpec(target, size)
        ids = np.asarray(destinations, dtype=np.intp)
        if len(inputs) == 1:
            matrix = np.zeros((size, ids.size), self.dtype)
            matrix[ids, np.arange(ids.size)] = 1
            self.factor("matrix_cat", {"in": inputs[0], "out": target}, "matrix", matrix, target)
        else:
            # Stored transition_mixture axes are selector, destination, source.
            selectors, sources = np.indices(ids.shape, sparse=True)
            matrix = np.zeros((ids.shape[0], size, ids.shape[1]), self.dtype)
            matrix[selectors, ids, sources] = 1
            self.factor("transition_mixture", {"selector": inputs[0], "in": inputs[1], "out": target},
                        "matrices", matrix, target)
        return target


@dataclass(frozen=True)
class _Domain:
    edge: str
    labels: tuple
    values: tuple
    explicit_labels: bool


def _variables(node):
    if isinstance(node, _Value):
        yield node
    elif isinstance(node, _Expression):
        for child in node.inputs:
            yield from _variables(child)
    elif getattr(node, "children", ()):
        for child in node.children:
            yield from _variables(child)
    else:
        yield from _variables(node.value)


def _domain(t, logical, binding, declared):
    if not isinstance(binding, Mapping) or set(binding) - {"edge", "role", "labels", "values", "units", "generator"}:
        raise ValueError(f"invalid finite input binding for {logical!r}")
    edge = binding.get("edge")
    variable = t.variables.get(edge) if isinstance(edge, str) else None
    if variable is None or variable.family != "discrete":
        raise ValueError(f"derived finite goal needs a categorical edge for {logical!r}")
    if binding.get("role") not in ("action", "state", "predicted_observation"):
        raise ValueError(f"invalid role for {logical!r}")
    ends = [(f, r) for f in t.factors.values() for r, e in f.all_edges().items() if e == edge]
    if any(p.role is PortRole.DATA for p in t.ports_of(edge)):
        raise ValueError(f"cannot consume DATA at {edge!r}")
    if any(r in f.param_edges or f.type == "dirichlet" for f, r in ends):
        raise ValueError(f"cannot branch parameter carrier {edge!r}")
    if any(c.kind is ConstraintKind.P_SUBSTITUTION and any(
        c.target == f.name and c.detail_dict().get("substituted_role") == r for f, r in ends
    ) for c in t.constraints):
        raise ValueError(f"cannot branch the P-substituted output {edge!r}")
    if binding["role"] == "predicted_observation":
        outputs = [(f.name, r) for f, r in ends if r == "out"
                   and (len(ends) == 1 or f.type != "categorical")]
        generator = binding.get("generator")
        if ((generator is None and (len(outputs) != 1 or len(ends) != 1))
                or (generator is not None and (not isinstance(generator, (tuple, list))
                                              or tuple(generator) not in outputs))):
            raise ValueError(f"expected an incident observation generator at {edge!r}")
    elif "generator" in binding:
        raise ValueError("only a predicted observation names its generator")
    if "labels" in binding:
        declared.add(_ordered_labels(binding["labels"]))
    labels = next(iter(declared)) if declared else tuple(range(variable.cardinality))
    if len(declared) > 1 or len(labels) != variable.cardinality:
        raise ValueError(f"label maps disagree with the bound domain of {logical!r}")
    values = labels
    if "values" in binding:
        data = np.asarray(binding["values"], dtype=object)
        if data.shape != (len(labels),):
            raise ValueError(f"provide one numeric coordinate per category of {logical!r}")
        values = tuple(number(item, "finite category coordinate") for item in data)
    return _Domain(edge, labels, values, bool(declared))


def _resolve(node, domains):
    """Membership reads labels; arithmetic reads physical coordinates at the same index."""
    if isinstance(node, _Region):
        name = node.value.name
        if not domains[name].explicit_labels:
            for member in node.members:
                _integer(member, "outcome index without a label map")
        if any(m not in domains[name].labels for m in node.members):
            raise ValueError(f"out-of-domain label for {name!r}")
        return replace(node, value=replace(node.value, name=("label", name), labels=None))
    if isinstance(node, _Value):
        for value in domains[node.name].values:
            number(value, f"numeric coordinate for {node.name!r}")
        return replace(node, labels=None)
    if isinstance(node, _Expression):
        if node.kind == "delta":
            raise ValueError("delta requires previous evidence outside this single slice")
        return replace(node, inputs=tuple(_resolve(child, domains) for child in node.inputs))
    if node.children:
        return replace(node, children=tuple(_resolve(child, domains) for child in node.children))
    if node.kind == "whole" and isinstance(node.value, _Value):
        return replace(node, value=replace(node.value, name=("label", node.value.name), labels=None))
    return replace(node, value=_resolve(node.value, domains))


def _utility(rule, value):
    """Keep scalar costs exact until normalization removes any common offset."""
    if rule.kind in ("minimize", "maximize"):
        if len(value) != 1:
            raise ValueError("a scalar goal requires one coordinate")
        score = value[0] * exact(rule.parameter)
        return score if rule.kind == "maximize" else -score

    if len(value) != 1:
        if rule.kind == "quadratic" and rule.region.kind == "near":
            diff = rule.region._point_differences(value)
            return -Fraction(sum(d*d for d in diff), 2) / exact(rule.parameter)**2
        raise ValueError("a finite vector distance likelihood requires an isotropic quadratic point goal")
    distances = rule.region._distances(value)
    distance = min(map(abs, distances))
    if rule.kind == "linear_distance":
        return -distance * exact(rule.parameter)
    if rule.kind == "mahalanobis":
        return -Fraction(distance**2, 2) / exact(rule.parameter[0][0])
    scale = rule.parameter
    if rule.kind == "asymmetric":
        scale = max(scale[int(d > 0)] for d in distances if abs(d) == distance)
    return -Fraction(distance**2, 2) / exact(scale)**2


def _outcomes(rule, samples):
    if rule.truth_scores is not None:
        column = [rule.region.truth(sample) for sample in samples]
        if any(value is None for value in column):
            raise ValueError("unresolved finite verdict")
        inside, outside = rule.truth_scores
        return tuple(map(int, column)), (outside, inside)
    value = rule.region._distance_value() if rule.region is not None else rule.value
    indices, column, utilities = {}, [], []
    for sample in samples:
        result = value.sample_values(sample)
        if result not in indices:
            indices[result] = len(indices)
            utilities.append(_utility(rule, result))
        column.append(indices[result])
    return tuple(column), tuple(utilities)


def _install_group(graph, domains, entries):
    from .lowering import _combined_prior

    names = tuple(dict.fromkeys(n for _, rule in entries for n in rule.names))
    edges = tuple(dict.fromkeys(domains[n].edge for n in names))
    cards = tuple(graph.template.variables[e].cardinality for e in edges)
    if prod(cards) >= 100_000:
        raise ValueError("finite joint goal exceeds native table limit of 99,999 assignments")
    rows = list(product(*(range(k) for k in cards)))
    samples = []
    for row in rows:
        indices = dict(zip(edges, row, strict=True))
        sample = {}
        for name in names:
            domain = domains[name]
            i = indices[domain.edge]
            sample["label", name] = domain.labels[i]
            sample[name] = domain.values[i]
        samples.append(sample)

    outputs = {}
    for _, original in entries:
        rule = (replace(original, region=_resolve(original.region, domains)) if original.region is not None
                else replace(original, value=_resolve(original.value, domains)))
        column, utilities = _outcomes(rule, samples)
        target = (("verdict", rule.region) if rule.truth_scores is not None else
                  ("value", rule.region._distance_value() if rule.region is not None else rule.value))
        if target not in outputs:
            outputs[target] = column, []
        outputs[target][1].append(utilities)
    feasible = np.ones(len(rows), dtype=bool)
    inputs = [graph.tap(edge) for edge in edges]
    columns = []
    for column, terms in outputs.values():
        weights = _combined_prior(np.ones(len(terms[0])), terms, graph.dtype)
        indices = np.asarray(column, dtype=np.int32)
        feasible &= weights[indices] > 0
        target = graph.name("outcome")
        graph.template.variables[target] = VariableSpec(target, len(weights))
        graph.factor("categorical", {"out": target}, "statistic", weights, graph.name("preference"))
        inputs.append(target)
        columns.append(indices)
    if not feasible.any():
        raise ValueError("finite goals have empty joint support")
    name = graph.name("table")
    if kernel_for("table") is not None:
        raise ValueError("finite goals require the native table constraint")
    graph.template.blobs[name] = BlobRef(name, f"{name}.npy")
    graph.points[name] = np.column_stack((np.asarray(rows, dtype=np.int32), *columns))
    graph.template.factors[name] = FactorSpec(name, "table", {f"x{i}": e for i, e in enumerate(inputs)},
                                              param_blobs={"table": name})


def install_finite(t, points, bindings, goals, dtype):
    """Attach discrete derived goals and return rules for the continuous backends.

    A Boolean preference is normalized on False/True. A numeric preference
    is normalized over distinct attainable values, counting each once. Rules
    on one derived target add their utilities before this normalization.
    Connected goal inputs share one deterministic table. Correlations in the
    source graph are retained; cycles still have ordinary loopy BP semantics.
    """
    rest, domains, groups = {}, {}, []
    declared = {}
    selected = []
    for name, rule in goals.items():
        fields = [bindings.get(n) for n in rule.names]
        families = [t.variables[b["edge"]].family for b in fields if isinstance(b, Mapping)
                    and isinstance(b.get("edge"), str) and b["edge"] in t.variables]
        if "discrete" not in families:
            rest[name] = rule
            continue
        if not isinstance(name, str) or not name:
            raise ValueError("each finite goal needs a nonempty string ID")
        if rule.objective == "gfe":
            raise ValueError(f"goal {name!r}: a derived verdict has no qualified GFE observation generator")
        selected.append((name, rule))
        for var in _variables(rule.region if rule.region is not None else rule.value):
            orders = declared.setdefault(var.name, set())
            if var.labels is not None:
                orders.add(var.labels)
    if not selected:
        return rest
    roles_by_edge = {}
    labels_by_edge = {}
    for logical, labels in declared.items():
        domain = _domain(t, logical, bindings.get(logical), labels)
        role = bindings[logical]["role"]
        if roles_by_edge.setdefault(domain.edge, role) != role:
            raise ValueError(f"inconsistent roles on edge {domain.edge!r}")
        if domain.explicit_labels and labels_by_edge.setdefault(domain.edge, domain.labels) != domain.labels:
            raise ValueError(f"inconsistent label orders on edge {domain.edge!r}")
        domains[logical] = domain
    for name, rule in selected:
        validate_numeric_units(rule, {n: {**bindings[n], "dim": 1} for n in rule.names})
        scope = {domains[n].edge for n in rule.names}
        entries = [(name, rule)]
        separate = []
        for edges, prior in groups:
            if edges.isdisjoint(scope):
                separate.append((edges, prior))
            else:
                scope.update(edges)
                entries.extend(prior)
        groups = [*separate, (scope, entries)]
    graph = FiniteGraph(t, points, dtype)
    for _, entries in groups:
        try:
            _install_group(graph, domains, entries)
        except (ArithmeticError, ValueError) as exc:
            raise ValueError(f"finite goals {[name for name, _ in entries]}: {exc}") from exc
    return rest
