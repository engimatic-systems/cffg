"""Named feedback and planning slices for Gaussian rolling bundles."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from operator import index

import numpy as np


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


def _binding(name, record, plan, ports, selector, authored_labels):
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
    if len(edges) != len(set(edges)):
        raise ValueError(f"repeated planning edge for {name!r}")
    generators = _sequence(record.get("generators", (None,) * len(edges)),
                           f"planning generators for {name!r}")
    if (len(edges) != len(generators)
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
    elif data is not None and (not isinstance(data, str) or data not in ports):
        raise ValueError(f"unknown Gaussian filter DATA port {data!r} for {name!r}")
    if role == "monitor" and edges:
        raise ValueError(f"monitor {name!r} cannot declare planning edges")

    domains = {plan.variables[edge].domain_key for edge in edges}
    if role == "action":
        # The execution domain is the command projection of the planned vector.
        domains = {("discrete" if selector is not None else "gaussian", len(spec.commands))}
    elif data in ports:
        domains.add(("gaussian", ports[data][1]))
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
        if role == "action" and labels != spec.commands:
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
                or any(not isinstance(unit, str) or not unit for unit in units)):
            raise ValueError(f"units disagree with the domain for {name!r}")
    return _Binding(role, edges, data, tuple(None if g is None else tuple(g) for g in generators),
                    labels, units, domain)


class GaussianBindings:
    """Validate one native filtering layout and adapt its logical feedback."""

    def __init__(self, bindings, plan, filt, ports, *, dtype, rules):
        from cffg.agents._rolling_bindings import _authored_labels
        from cffg.vm.ticks import observation_sources

        if (not isinstance(bindings, Mapping)
                or any(not isinstance(name, str) or not name for name in bindings)):
            raise ValueError("bindings must map nonempty logical names to records")
        authored_labels = _authored_labels(rules)
        self._fields = {
            name: _binding(name, bindings[name], plan, ports,
                           getattr(filt.agent, "selector_port", None), authored_labels.get(name))
            for name in sorted(bindings)
        }
        action_names = [name for name, item in self._fields.items() if item.role == "action"]
        if len(action_names) > 1:
            raise ValueError("only one logical field may bind the applied action")
        self.action = next(iter(action_names), None)
        inputs = [item.data for item in self._fields.values()
                  if item.data is not None and item.role != "action"]
        if (len(inputs) != len(set(inputs)) or set(inputs) != set(ports)
                or len({ports[port][0] for port in inputs}) != len(inputs)):
            raise ValueError("observation bindings must cover each Gaussian filter DATA port once")
        from cffg.core.gaussian_agent import range_ports

        self.ranges = range_ports(filt)
        self.ports = ports
        owners = observation_sources(filt)
        self.sources = {port: owners[port] for port in inputs}
        self.dtype = dtype
        horizons = {len(item.edges) for item in self._fields.values() if item.edges}
        if len(horizons) > 1:
            raise ValueError("each planning binding needs one edge per planning slice")
        self.horizon = next(iter(horizons), 0)
        self.domains = {name: item.domain for name, item in self._fields.items()}
        self.fields = {}
        for name, item in self._fields.items():
            field = {"edges": item.edges, "role": item.role}
            if any(pair is not None for pair in item.generators):
                field["generators"] = item.generators
            if item.labels is not None:
                field["labels"] = {label: i for i, label in enumerate(item.labels)}
            if item.units is not None:
                field["units"] = item.units[0] if len(item.units) == 1 else item.units
            if item.domain is not None and item.domain[0] == "gaussian":
                field["dim"] = item.domain[1]
            self.fields[name] = field

    def identity(self):
        return {name: asdict(item) for name, item in self._fields.items()}

    def primary_name(self, port):
        return next(name for name, item in self._fields.items() if item.data == port)

    def readings(self, observations):
        from cffg.agents.gaussian_agent import _reading

        if not isinstance(observations, Mapping):
            raise ValueError("named feedback requires a mapping of observation fields")
        for name in observations:
            if name not in self._fields or name == self.action:
                raise ValueError(f"unknown observation field {name!r}")
            item = self._fields[name]
            if item.data is None and not _host_only(item):
                raise ValueError(f"field {name!r} has no executed observation binding")
        data = dict.fromkeys(self.ports)
        sample = {}
        for name, item in self._fields.items():
            value = observations.get(name)
            if item.data in data:
                dim = self.ports[item.data][1]
                value = _reading(value, dim, self.dtype, name, is_range=item.data in self.ranges)
                data[item.data] = value
                sample[name] = _logical_array(value)
            elif _host_only(item):
                sample[name] = _monitor_value(name, item, value)
        return data, sample

    def sample_action(self, sample, applied):
        if self.action is None:
            return
        labels = self._fields[self.action].labels
        if isinstance(applied, np.ndarray):
            value = _logical_array(applied)
        else:
            value = applied if labels is None else labels[applied]
        sample[self.action] = value

    def missing_sources(self, data):
        observed = set().union(*(self.sources[port] for port in self.ports if data[port] is not None))
        missing = set().union(*(self.sources[port] for port in self.ports if data[port] is None))
        return tuple(sorted(missing - observed))


def _host_only(item):
    return item.role == "monitor" or (item.role == "predicted_observation" and not item.edges)


def _logical_array(value):
    if value is None:
        return None
    return value.item() if value.size == 1 else value.tolist()


def _monitor_value(name, item, value):
    if value is None:
        return None
    if item.domain is not None and item.domain[0] == "discrete":
        try:
            number = index(value)
        except TypeError:
            raise ValueError(f"monitor {name!r} needs a categorical index") from None
        if not 0 <= number < item.domain[1]:
            raise ValueError(f"monitor {name!r}: categorical index {number} is out of range")
        return number if item.labels is None else item.labels[number]
    current = np.asarray(value)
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
