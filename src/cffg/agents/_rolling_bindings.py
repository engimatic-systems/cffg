"""Resolve the public names of a rolling program against its two native windows."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, is_dataclass
from operator import index

import numpy as np

from cffg.core.ir import PortRole


def observation_sources(template, port_name):
    """Return observation-generating factors connected to DATA through equality wires."""
    return _generating_sources(_incidence(template), template.ports[port_name].variable)


def _incidence(template):
    adjacency = defaultdict(list)
    for factor in template.factors.values():
        for role, variable in factor.edges.items():
            adjacency[variable].append((factor, role))
    return adjacency


def _generating_sources(adjacency, edge):
    pending, seen, sources = [edge], set(), set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for factor, role in adjacency[current]:
            if factor.type == "equality":
                pending.extend(factor.edges.values())
            elif role == "out":
                sources.add(factor.name)
    return frozenset(sources)


def _discrete(value, size, name):
    try:
        number = index(value)
    except TypeError:
        raise ValueError(f"{name!r} needs a categorical index") from None
    if not 0 <= number < size:
        raise ValueError(f"{name!r}: categorical index {number} outside [0,{size})")
    return number


def _authored_labels(values):
    """Find label orders on sample rules and on regions nested inside windows."""
    from cffg.goals.authoring import _Value

    result = {}

    def visit(value):
        if isinstance(value, _Value):
            if (
                value.labels is not None
                and result.setdefault(value.name, value.labels) != value.labels
            ):
                raise ValueError(f"conflicting authored labels for {value.name!r}")
        elif is_dataclass(value):
            for f in fields(value):
                visit(getattr(value, f.name))
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for value in values:
        visit(value)
    return result


class RollingBindings:
    def __init__(self, plan, filt, declarations, horizon, rules=()):
        if not isinstance(declarations, Mapping):
            raise TypeError(
                "rolling bindings must map logical field names to declarations"
            )
        self.fields = {}
        self.domains = {}
        self.labels = {}
        self.ports = {}
        self.actions = set()
        self.host = set()
        action_port = filt.agent.action_port
        data_ports = {n: p for n, p in filt.ports.items() if p.role == PortRole.DATA}
        incidence = _incidence(filt)
        plan_incidence = _incidence(plan)
        self.sources = {
            name: _generating_sources(incidence, port.variable)
            for name, port in data_ports.items()
            if name != action_port
        }
        declarations = dict(declarations)
        authored = _authored_labels(rules) if rules else {}
        named_ports = {
            f.get("data") for f in declarations.values() if isinstance(f, Mapping)
        }
        for port in self.sources.keys() - named_ports:
            if port in declarations:
                raise ValueError(
                    f"unbound DATA port {port!r} conflicts with a logical field"
                )
            declarations[port] = {"role": "predicted_observation", "data": port}
        for name, spec in declarations.items():
            if not isinstance(name, str) or not name or not isinstance(spec, Mapping):
                raise ValueError(
                    "each binding needs a logical name and a field declaration"
                )
            field = deepcopy(dict(spec))
            unknown = set(field) - {
                "role",
                "edges",
                "data",
                "labels",
                "generators",
                "units",
                "cardinality",
                "dim",
            }
            if unknown:
                raise ValueError(f"binding {name!r}: unknown fields {sorted(unknown)}")
            role = field.get("role")
            if role not in ("action", "state", "predicted_observation", "monitor"):
                raise ValueError(f"binding {name!r}: unknown role {role!r}")
            edges = field.get("edges", ())
            if not isinstance(edges, (list, tuple)) or (
                edges and len(edges) != horizon
            ):
                raise ValueError(
                    f"binding {name!r}: supply one edge per planning slice"
                )
            domains = set()
            for k, edge in enumerate(edges, 1):
                if edge not in plan.variables:
                    raise ValueError(
                        f"binding {name!r} slice {k}: unknown planning edge {edge!r}"
                    )
                domains.add(plan.variables[edge].domain_key)
            port = field.get("data")
            if role == "action":
                if self.actions or (edges and edges[0] != plan.agent.action):
                    raise ValueError(
                        f"binding {name!r}: action disagrees with decision readout"
                    )
                if port is not None and port != action_port:
                    raise ValueError(
                        f"binding {name!r}: applied action disagrees with AgentSpec"
                    )
                domains.add(plan.variables[plan.agent.action].domain_key)
                self.actions.add(name)
            elif port is not None:
                if (
                    port not in data_ports
                    or port == action_port
                    or port in self.ports.values()
                ):
                    raise ValueError(
                        f"binding {name!r}: conflicting or unknown DATA port {port!r}"
                    )
                domains.add(filt.variables[data_ports[port].variable].domain_key)
                self.ports[name] = port
            elif role == "monitor" or (not edges and role == "predicted_observation"):
                self.host.add(name)
            if name in authored and "labels" not in field:
                field["labels"] = {label: i for i, label in enumerate(authored[name])}
            labels = field.get("labels")
            if labels is not None:
                from cffg.goals.authoring import _ordered_labels

                self.labels[name] = _ordered_labels(labels)
                if name in authored and self.labels[name] != authored[name]:
                    raise ValueError(
                        f"binding {name!r}: authored labels and bound labels disagree"
                    )
                domains.add(("discrete", len(labels)))
            if "cardinality" in field:
                size = index(field["cardinality"])
                if size < 1:
                    raise ValueError(f"binding {name!r}: cardinality must be positive")
                domains.add(("discrete", size))
            if "dim" in field:
                size = index(field["dim"])
                if size < 1:
                    raise ValueError(f"binding {name!r}: dim must be positive")
                domains.add(("gaussian", size))
            if len(domains) > 1:
                raise ValueError(f"binding {name!r}: incompatible domains {domains}")
            self.domains[name] = domain = next(iter(domains), None)
            if domain is not None and domain[0] == "gaussian":
                field.setdefault("dim", domain[1])
            units = field.get("units")
            if units is not None:
                units = (units,) if isinstance(units, str) else units
                if (
                    not isinstance(units, (tuple, list))
                    or not units
                    or not all(isinstance(u, str) and u.strip() for u in units)
                    or (
                        domain is not None
                        and (
                            domain[0] == "discrete" or len(units) not in (1, domain[1])
                        )
                    )
                ):
                    raise ValueError(f"binding {name!r}: incompatible units")
                field["units"] = units[0] if len(units) == 1 else tuple(units)
            if role == "predicted_observation" and edges and "generators" not in field:
                generators = []
                for edge in edges:
                    endpoints = [
                        (factor.name, role) for factor, role in plan_incidence[edge]
                    ]
                    if len(endpoints) != 1 or endpoints[0][1] != "out":
                        break
                    generators.append(endpoints[0])
                if len(generators) == len(edges):
                    field["generators"] = generators
            if "generators" in field:
                generators = field["generators"]
                if role != "predicted_observation" or len(generators) != len(edges):
                    raise ValueError(
                        f"binding {name!r}: need one observation generator per slice"
                    )
                for k, (edge, pair) in enumerate(zip(edges, generators), 1):
                    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                        raise ValueError(
                            f"binding {name!r} slice {k}: invalid generator"
                        )
                    factor = plan.factors.get(pair[0])
                    if (
                        factor is None
                        or pair[1] != "out"
                        or factor.edges.get("out") != edge
                    ):
                        raise ValueError(
                            f"binding {name!r} slice {k}: generator does not produce {edge!r}"
                        )
            self.fields[name] = field
        self.action_port = action_port
        self.action_card = plan.variables[plan.agent.action].cardinality
        self.identity = hashlib.sha256(
            json.dumps(
                sorted(
                    (
                        n,
                        {k: v for k, v in f.items() if k != "labels"},
                        self.labels.get(n),
                    )
                    for n, f in self.fields.items()
                ),
                sort_keys=True,
                allow_nan=False,
            ).encode()
        ).hexdigest()

    def feedback(self, action, observation):
        action = _discrete(action, self.action_card, "applied action")
        if not isinstance(observation, Mapping):
            if (
                len(self.ports) != 1
                or self.domains[next(iter(self.ports))][0] != "discrete"
            ):
                raise ValueError(
                    "multiple or non-categorical sensors need named feedback"
                )
            observation = {next(iter(self.ports)): observation}
        unknown = set(observation) - self.ports.keys() - self.host
        if unknown:
            raise ValueError(f"unknown feedback field(s) {sorted(map(str, unknown))}")
        sample = {name: None for name in self.fields}
        writes = dict.fromkeys(self.sources)
        writes[self.action_port] = action
        for name in self.fields:
            value = action if name in self.actions else observation.get(name)
            if value is None:
                continue
            domain = self.domains[name]
            if domain is not None and domain[0] == "discrete":
                value = _discrete(value, domain[1], name)
            elif name in self.host:
                value = np.asarray(value)
                if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
                    raise ValueError(f"monitor {name!r} needs a finite real reading")
                shape = (domain[1],) if domain is not None else ()
                if value.shape != shape:
                    raise ValueError(f"monitor {name!r} needs shape {shape}")
                value = value.item() if value.ndim == 0 else value.copy()
            if name in self.ports:
                writes[self.ports[name]] = value
            sample[name] = self.labels[name][value] if name in self.labels else value
        excluded = set()
        observed = set()
        for port, sources in self.sources.items():
            (excluded if writes[port] is None else observed).update(sources)
        return writes, sample, tuple(sorted(excluded - observed))

    def baseline(self, values):
        """Translate a supplied boundary reading without inventing an applied action."""
        if values is None:
            return {}, {}
        if not isinstance(values, Mapping):
            raise TypeError("baseline must map observed fields to values")
        writes, sample, _ = self.feedback(0, values)
        writes.pop(self.action_port)
        for name in self.actions:
            sample[name] = None
        return writes, sample
