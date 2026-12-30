"""Resolve the public names of a rolling program against its two native windows."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, is_dataclass
from operator import index

import numpy as np

from cffg.vm.ticks import observation_sources


def _incidence(template):
    adjacency = defaultdict(list)
    for factor in template.factors.values():
        for role, variable in factor.edges.items():
            adjacency[variable].append((factor, role))
    return adjacency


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


def _array(value, shape, dtype, label, *, exact=False):
    raw = np.asarray(value)
    if (raw.shape != shape or raw.dtype.kind not in "fiu"
            or (exact and raw.dtype != dtype)):
        raise ValueError(f"invalid {label} shape or dtype")
    with np.errstate(over="ignore", invalid="ignore"):
        value = raw.astype(dtype)
    if not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite at the execution precision")
    return value


def _reading(value, dim, dtype, label, *, is_range):
    if value is None:
        return None
    if is_range:
        from cffg.kernels.gaussian_interval_kernels import _bounds

        # Check the original pair before casting can erase a positive width.
        _bounds(value, dtype)
    return _array(value, (dim,), dtype, label)


@dataclass(frozen=True)
class _Binding:
    role: str
    edges: tuple
    data: str | None
    generators: tuple
    labels: tuple | None
    units: tuple | None
    domain: tuple | None


def _sequence(value, label):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a sequence")
    return tuple(value)


def _binding(name, record, plan, domains_by_port, selector, authored_labels, continuous):
    from cffg.goals.authoring import _ordered_labels

    if not isinstance(record, Mapping) or set(record) - {
        "role", "edges", "data", "generators", "labels", "units", "dim", "cardinality"
    }:
        raise ValueError(f"invalid binding fields for {name!r}")
    role = record.get("role")
    if role not in ("predicted_observation", "action", "state", "monitor"):
        raise ValueError(f"invalid binding role for {name!r}")
    edges = _sequence(record.get("edges", ()), f"planning edges for {name!r}")
    if any(not isinstance(edge, str) or edge not in plan.variables for edge in edges):
        raise ValueError(f"unknown planning edge for {name!r}")
    if continuous and len(edges) != len(set(edges)):
        raise ValueError(f"repeated planning edge for {name!r}")
    generators = _sequence(record.get("generators", (None,) * len(edges)),
                           f"planning generators for {name!r}")
    if (len(edges) != len(generators)
            or (not continuous and "generators" in record and
                (role != "predicted_observation" or None in generators))
            or any(g is not None and (role != "predicted_observation"
                       or not isinstance(g, (list, tuple)) or len(g) != 2
                       or not all(isinstance(part, str) for part in g)) for g in generators)):
        raise ValueError(f"invalid planning generators for {name!r}")
    for step, (edge, generator) in enumerate(zip(edges, generators, strict=True), 1):
        if generator is not None:
            owner, output = generator
            node = plan.factors.get(owner)
            if node is None or output != "out" or node.edges.get(output) != edge:
                raise ValueError(f"generator for {name!r} at slice {step} does not produce {edge!r}")
    data = record.get("data")
    spec = plan.agent
    if role == "action":
        if edges and edges[0] != spec.action:
            raise ValueError(f"action binding {name!r} must start at the declared action edge")
        if data is not None and data != selector:
            raise ValueError(f"action binding {name!r} disagrees with the declared applied action")
    elif data is not None and (not isinstance(data, str) or data not in domains_by_port):
        raise ValueError(f"conflicting or unknown DATA port {data!r} for {name!r}")
    if continuous and role == "monitor" and edges:
        raise ValueError(f"monitor {name!r} cannot declare planning edges")

    domains = {plan.variables[edge].domain_key for edge in edges}
    if role == "action":
        if continuous:
            # The command is a projection of the planned vector, or a hybrid index.
            family = "discrete" if selector is not None else "gaussian"
            domains = {(family, len(spec.commands))}
        else:
            domains.add(plan.variables[spec.action].domain_key)
    elif data in domains_by_port:
        domains.add(domains_by_port[data])
    for key, family in (("dim", "gaussian"), ("cardinality", "discrete")):
        if key in record:
            try:
                size = index(record[key])
            except TypeError:
                raise ValueError(f"{key} for {name!r} must be a positive integer") from None
            if size < 1 or isinstance(record[key], (bool, np.bool_)):
                raise ValueError(f"{key} for {name!r} must be a positive integer")
            domains.add((family, size))
    labels = record.get("labels")
    if labels is not None:
        labels = _ordered_labels(labels)
        if authored_labels is not None and labels != authored_labels:
            raise ValueError(f"authored labels disagree with the binding order for {name!r}")
    else:
        labels = authored_labels
    if labels is not None:
        if any(type(label) not in (str, int, bool) for label in labels):
            raise ValueError(f"labels for {name!r} must be checkpointable strings or integers")
        if continuous and role == "action" and labels != spec.commands:
            raise ValueError(f"action labels for {name!r} must match declared command order")
        domains.add(("discrete", len(labels)))
    if len(domains) > 1:
        raise ValueError(f"incompatible planning or execution domains for {name!r}")
    domain = next(iter(domains), None)
    units = record.get("units")
    if units is not None:
        units = (units,) if isinstance(units, str) else _sequence(units, f"units for {name!r}")
        if (not units or (domain is not None and
                          (domain[0] != "gaussian" or len(units) not in (1, domain[1])))
                or any(not isinstance(unit, str) or not unit.strip() for unit in units)):
            raise ValueError(f"incompatible units for {name!r}")
    return _Binding(role, edges, data, tuple(None if g is None else tuple(g) for g in generators),
                    labels, units, domain)


def _implicit_sensors(plan, declarations, sensors):
    """Legacy categorical windows allow omitted DATA fields and unique producers."""
    named = {f.get("data") for f in declarations.values()}
    for port in sensors.keys() - named:
        if port in declarations:
            raise ValueError(f"unbound DATA port {port!r} conflicts with a logical field")
        declarations[port] = {"role": "predicted_observation", "data": port}
    incidence = _incidence(plan)
    for field in declarations.values():
        if (field.get("role") != "predicted_observation" or "generators" in field
                or not field.get("edges")):
            continue
        edges = _sequence(field["edges"], "planning edges")
        producers = []
        for edge in edges:
            endpoints = incidence[edge]
            if len(endpoints) != 1 or endpoints[0][1] != "out":
                break
            producers.append((endpoints[0][0].name, "out"))
        if len(producers) == len(edges):
            field["generators"] = producers


class Bindings:
    """One logical feedback map, with native ports and versioned identities."""

    def __init__(self, plan, filt, declarations, horizon=None, rules=(), *, ports=None, dtype=None):
        if (not isinstance(declarations, Mapping)
                or any(not isinstance(n, str) or not n or not isinstance(f, Mapping)
                       for n, f in declarations.items())):
            raise ValueError("bindings must map nonempty logical names to records")
        self.fields = {n: deepcopy(dict(f)) for n, f in declarations.items()}
        self.dtype = dtype
        self.continuous = ports is not None
        sources = observation_sources(filt)
        if self.continuous:
            from cffg.core.gaussian_agent import range_ports

            self.action_port = getattr(filt.agent, "selector_port", None)
            self.ranges = range_ports(filt)
            if len({spec[0] for spec in ports.values()}) != len(ports):
                raise ValueError("observation bindings require distinct DATA ports")
            self.sources = {k: sources[k] for k in ports}
        else:
            self.action_port = filt.agent.action_port
            self.action_card = plan.variables[plan.agent.action].cardinality
            sources.pop(self.action_port, None)
            self.sources = sources
            _implicit_sensors(plan, self.fields, sources)
        domains = {p: filt.variables[filt.ports[p].variable].domain_key for p in self.sources}
        authored = _authored_labels(rules)
        self._fields = {
            n: _binding(n, f, plan, domains, self.action_port, authored.get(n), self.continuous)
            for n, f in self.fields.items()
        }
        actions = [n for n, item in self._fields.items() if item.role == "action"]
        if len(actions) > 1:
            raise ValueError("only one logical field may bind the applied action")
        self.action = next(iter(actions), None)
        self.ports = {n: item.data for n, item in self._fields.items()
                      if item.data is not None and n != self.action}
        if len(self.ports) != len(domains) or set(self.ports.values()) != domains.keys():
            raise ValueError("conflicting bindings must cover each filter DATA port once")
        lengths = {len(item.edges) for item in self._fields.values() if item.edges}
        if horizon is not None:
            lengths.add(horizon)
        if len(lengths) > 1:
            raise ValueError("each planning binding needs one edge per planning slice")
        self.horizon = next(iter(lengths), 0)
        self.domains = {n: item.domain for n, item in self._fields.items()}
        for name, item in self._fields.items():
            field = self.fields[name]
            if self.continuous:
                field["edges"] = item.edges
            if item.labels is not None:
                field["labels"] = {label: i for i, label in enumerate(item.labels)}
            if item.units is not None:
                field["units"] = item.units[0] if len(item.units) == 1 else item.units
            if item.domain is not None and item.domain[0] == "gaussian":
                field["dim"] = item.domain[1]
        if self.continuous:
            self.identity = {n: asdict(item) for n, item in self._fields.items()}
        else:
            # Preserve pre-unification hashes, including authored vs implicit keys.
            records = sorted((n, {k: v for k, v in f.items() if k != "labels"},
                              self._fields[n].labels) for n, f in self.fields.items())
            self.identity = hashlib.sha256(
                json.dumps(records, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()

    def primary_name(self, port):
        return next(n for n, p in self.ports.items() if p == port)

    def _readings(self, readings):
        if not isinstance(readings, Mapping):
            if len(self.ports) != 1:
                raise ValueError("multiple sensors require named feedback")
            name = next(iter(self.ports))
            if not self.continuous and self.domains[name][0] != "discrete":
                raise ValueError("non-categorical sensors need named feedback")
            readings = {name: readings}
        for name in readings:
            if name not in self._fields or name == self.action:
                raise ValueError(f"unknown feedback field {name!r}")
            if name not in self.ports and not _host_only(self._fields[name]):
                raise ValueError(f"field {name!r} has no executed observation binding")
        writes = dict.fromkeys(self.sources)
        sample = {} if self.continuous else dict.fromkeys(self.fields)
        for name, item in self._fields.items():
            value = readings.get(name)
            if name in self.ports:
                if self.continuous:
                    value = _reading(value, item.domain[1], self.dtype, name,
                                     is_range=item.data in self.ranges)
                    sample[name] = _logical_array(value)
                else:
                    if value is not None and item.domain[0] == "discrete":
                        value = _discrete(value, item.domain[1], name)
                    sample[name] = _label(item, value)
                writes[item.data] = value
            elif _host_only(item):
                sample[name] = _monitor_value(name, item, value, self.continuous)
        return writes, sample

    def feedback(self, action, readings):
        writes, sample = self._readings(readings)
        if not self.continuous:
            action = _discrete(action, self.action_card, "applied action")
            writes[self.action_port] = action
        if self.action is not None:
            sample[self.action] = _label(self._fields[self.action], action)
        missing, observed = set(), set()
        for port, sources in self.sources.items():
            (missing if writes[port] is None else observed).update(sources)
        return writes, sample, tuple(sorted(missing - observed))

    def baseline(self, values):
        """A boundary reading owns no action evidence."""
        if values is None:
            return {}, {}
        if not isinstance(values, Mapping):
            raise TypeError("baseline must map observed fields to values")
        return self._readings(values)


def _label(item, value):
    if isinstance(value, np.ndarray) and item.domain[0] == "gaussian":
        return _logical_array(value)
    return value if value is None or item.labels is None else item.labels[value]


def _host_only(item):
    return item.role == "monitor" or (item.role == "predicted_observation" and not item.edges)


def _logical_array(value):
    if value is None:
        return None
    return value.item() if value.size == 1 else value.tolist()


def _monitor_value(name, item, value, continuous):
    if value is None:
        return None
    if item.domain is not None and item.domain[0] == "discrete":
        return _label(item, _discrete(value, item.domain[1], name))
    current = np.asarray(value)
    if not continuous:
        shape = (item.domain[1],) if item.domain is not None else ()
        if current.dtype.kind not in "biuf" or not np.isfinite(current).all():
            raise ValueError(f"monitor {name!r} needs a finite real reading")
        if current.shape != shape:
            raise ValueError(f"monitor {name!r} needs shape {shape}")
        return current.item() if current.ndim == 0 else current.copy()
    width = item.domain[1] if item.domain is not None else 1
    if current.shape not in ((width,), ()) or (current.ndim == 0 and width != 1):
        raise ValueError(f"monitor {name!r} needs {width} real coordinate(s)")
    if current.dtype.kind not in "iuf":
        raise ValueError(f"monitor {name!r} needs a finite scalar or vector")
    if current.dtype.kind == "f":
        with np.errstate(over="ignore"):
            current = current.astype(np.float64)
    if not np.isfinite(current).all():
        raise ValueError(f"monitor {name!r} needs a finite scalar or vector")
    return _logical_array(current)


def declarations(goals, monitors):
    from cffg.goals.timing import TimedGoal, episode

    by_map = []
    for records in (goals, monitors):
        records = {} if records is None else records
        if not isinstance(records, Mapping):
            raise ValueError("goals and monitors must be named mappings")
        normalized = {}
        for name, rule in records.items():
            if not isinstance(name, str) or not name:
                raise ValueError("goal and monitor IDs must be nonempty strings")
            if not isinstance(rule, TimedGoal):
                if not callable(getattr(rule, "each_step", None)):
                    raise ValueError(f"{name!r} requires a sample or timed goal rule")
                rule = rule.each_step(over=episode())
            normalized[name] = rule
        by_map.append(normalized)
    goals, monitors = by_map
    if goals.keys() & monitors.keys():
        raise ValueError("goal and monitor IDs must be distinct")
    for name, timed in goals.items():
        if timed.method not in ("each_step", "at_step"):
            raise ValueError(f"goal {name!r}: {timed.method} needs a qualified joint path model")
    return goals, monitors
