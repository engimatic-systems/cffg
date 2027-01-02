"""Serialized interfaces for a joint Gaussian rolling boundary."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, fields, replace
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cffg.core.ir import BoundaryFactorization, Template


@dataclass(frozen=True)
class RegimeSpec:
    """Name the hidden categorical prior and, in perception, the Markov transition."""

    prior: str
    factorization: BoundaryFactorization
    transition: str | None = None


@dataclass(frozen=True)
class PlanOptions:
    """Finite alternatives for one planning DATA port, in gate order."""

    port: str
    names: tuple[str, ...]
    values: str

    def __post_init__(self):
        if (not isinstance(self.names, tuple) or not self.names
                or not all(isinstance(key, str) and key for key in (self.port, self.values, *self.names))
                or len(set(self.names)) != len(self.names)):
            raise ValueError("planning options need a port, distinct names and a values blob")


@dataclass(frozen=True)
class GaussianPlanSpec:
    """Ordered state and command coordinates include their model-local units."""

    coordinates: tuple[str, ...]
    prior: str
    commands: tuple[str, ...]
    action: str
    indices: tuple[int, ...]
    preview_ports: tuple[str, ...]
    regime: RegimeSpec | None = None
    options: PlanOptions | None = None


@dataclass(frozen=True)
class GaussianFilterSpec:
    """Bind an affine control_port, or add B @ applied using a fixed control_matrix.

    The primary observation port supports the single-vector call form. Other
    Gaussian DATA ports can be exposed by the named rolling bindings.
    """

    coordinates: tuple[str, ...]
    prior: str
    commands: tuple[str, ...]
    posterior: str
    transition: str
    control_matrix: str | None
    observation_port: str
    control_port: str | None = None
    regime: RegimeSpec | None = None


@dataclass(frozen=True)
class HybridPlanSpec:
    """Read a categorical command selecting a mixture directly or through matrix_cat."""

    coordinates: tuple[str, ...]
    prior: str
    commands: tuple[str, ...]
    action: str
    preview_ports: tuple[str, ...]


@dataclass(frozen=True)
class HybridFilterSpec:
    """Condition a switching Gaussian transition on the applied command.

    A matrix_cat between the command and selector resamples a local mode on
    each application. Only the projected Gaussian crosses the boundary.

    The primary observation and any additional named sensors are Gaussian DATA.
    """

    coordinates: tuple[str, ...]
    prior: str
    commands: tuple[str, ...]
    posterior: str
    transition: str
    selector_port: str
    observation_port: str


PLAN_SPECS = (GaussianPlanSpec, HybridPlanSpec)
FILTER_SPECS = (GaussianFilterSpec, HybridFilterSpec)
GAUSSIAN_WINDOW_SPECS = (*PLAN_SPECS, *FILTER_SPECS)
_WINDOW_TYPES = {
    "plan": GaussianPlanSpec,
    "filter": GaussianFilterSpec,
    "hybrid_plan": HybridPlanSpec,
    "hybrid_filter": HybridFilterSpec,
}


def to_document(spec):
    kind = next(name for name, cls in _WINDOW_TYPES.items() if isinstance(spec, cls))
    record = {"version": 2, "window": kind}
    for field in fields(spec):
        value = getattr(spec, field.name)
        if field.name == "regime" and value is not None:
            value = dict(prior=value.prior, transition=value.transition,
                         factorization=value.factorization.value)
        if field.name == "options" and value is not None:
            value = dict(port=value.port, names=list(value.names), values=value.values)
        if value is None and field.name in ("control_matrix", "control_port", "regime", "options"):
            continue
        record[field.name] = list(value) if isinstance(value, tuple) else value
    return record


def from_document(record):
    if type(record["version"]) is not int or record["version"] != 2:
        raise ValueError("unsupported agent version")
    cls = _WINDOW_TYPES.get(record.get("window"))
    if cls in (GaussianPlanSpec, GaussianFilterSpec):
        record = {"regime": None, **record}
    if cls is GaussianPlanSpec:
        record = {"options": None, **record}
    if cls is GaussianFilterSpec:
        controls = {"control_matrix", "control_port"}
        if len(controls.intersection(record)) != 1:
            raise ValueError("Gaussian filter requires one control matrix or control port")
        record = {**dict.fromkeys(controls), **record}
    if cls is None or set(record) != {"version", "window", *(f.name for f in fields(cls))}:
        raise ValueError("invalid Gaussian agent declaration")
    values = {}
    for field in fields(cls):
        value = record[field.name]
        if field.name in {"coordinates", "commands", "indices", "preview_ports"}:
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"Gaussian agent {field.name} must be a sequence")
            value = tuple(value)
        elif field.name == "options":
            if value is not None:
                if (not isinstance(value, dict) or set(value) != {"port", "names", "values"}
                        or not isinstance(value["names"], list)):
                    raise ValueError("invalid planning options")
                value = PlanOptions(value["port"], tuple(value["names"]), value["values"])
        elif field.name == "regime":
            from cffg.core.ir import BoundaryFactorization
            if value is not None:
                if not isinstance(value, dict) or set(value) != {"prior", "transition", "factorization"}:
                    raise ValueError("invalid regime declaration")
                value = RegimeSpec(value["prior"], BoundaryFactorization(value["factorization"]),
                                   value["transition"])
        elif field.name in ("control_matrix", "control_port") and value is None:
            pass
        elif not isinstance(value, str):
            raise ValueError(f"Gaussian agent {field.name} must be a name")
        values[field.name] = value
    return cls(**values)


def scoped(spec, name):
    regime = getattr(spec, "regime", None)
    if regime is not None:
        spec = replace(spec, regime=replace(
            regime, prior=name(regime.prior),
            transition=None if regime.transition is None else name(regime.transition),
        ))
    if isinstance(spec, GaussianPlanSpec) and spec.options is not None:
        options = spec.options
        spec = replace(spec, options=replace(options, port=name(options.port), values=name(options.values)))
    if isinstance(spec, PLAN_SPECS):
        return replace(spec, prior=name(spec.prior), action=name(spec.action),
                       preview_ports=tuple(map(name, spec.preview_ports)))
    if isinstance(spec, GaussianFilterSpec):
        control = ({"control_port": name(spec.control_port)} if spec.control_port is not None
                   else {"control_matrix": name(spec.control_matrix)})
    else:
        control = {"selector_port": name(spec.selector_port)}
    return replace(spec, prior=name(spec.prior), posterior=name(spec.posterior),
                   transition=name(spec.transition), observation_port=name(spec.observation_port),
                   **control)


def _same_equality_class(t: Template, left: str, right: str) -> bool:
    """A bound Gaussian tap fixes every variable connected through equalities."""
    neighbors = defaultdict(list)
    for factor in t.factors.values():
        if factor.type == "equality":
            for a, b in pairwise(factor.edges.values()):
                neighbors[a].append(b)
                neighbors[b].append(a)

    pending = [left]
    seen = {left}
    while pending:
        edge = pending.pop()
        if edge == right:
            return True
        for neighbor in neighbors.get(edge, ()):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return False


def _drives_selector(t, command, selector):
    """A known command either sets the selector or specifies its distribution."""
    return _same_equality_class(t, command, selector) or any(
        f.type == "matrix_cat" and _same_equality_class(t, command, f.edges.get("in"))
        and _same_equality_class(t, selector, f.edges.get("out"))
        for f in t.factors.values()
    )


def range_ports(t: Template) -> frozenset[str]:
    """Return the DATA port names whose payload is a pair of interval endpoints."""
    outputs = {f.edges["out"] for f in t.factors.values() if f.type == "gaussian_range"}
    return frozenset(name for name, port in t.ports.items() if port.variable in outputs)


def _state_path(t, prior, parent):
    """Allow a chain of registered means before the applied affine input."""
    seen = set()
    while parent not in seen:
        if _same_equality_class(t, prior, parent):
            return True
        seen.add(parent)
        upstream = [f.edges.get("in") for f in t.factors.values()
                    if f.type in ("gaussian_nonlinear", "gaussian_linear")
                    and _same_equality_class(t, f.edges.get("out"), parent)]
        if len(upstream) != 1:
            break
        parent = upstream[0]
    return False


def _regime_parameters(t, spec, prior):
    from cffg.core.ir import BoundaryFactorization

    r = spec.regime
    if (not isinstance(r, RegimeSpec) or not isinstance(r.factorization, BoundaryFactorization)
            or not isinstance(r.prior, str)):
        raise ValueError("a hidden regime requires an explicit boundary factorization")
    categorical = t.factors.get(r.prior)
    if categorical is None or categorical.type != "categorical":
        raise ValueError("hidden regime requires a categorical prior")
    edge = categorical.edges.get("out")
    dynamic = list(categorical.param_blobs.values())
    if isinstance(spec, GaussianPlanSpec):
        if r.transition is not None or not _same_equality_class(t, prior.edges.get("selector"), edge):
            raise ValueError("hidden regime prior must select the planning boundary mixture")
        if any(f.type == "gaussian_switched_affine"
               and not _same_equality_class(t, f.edges.get("selector"), edge) for f in t.factors.values()):
            raise ValueError("switched affine plan requires the shared boundary selector")
    else:
        tr = t.factors.get(r.transition) if isinstance(r.transition, str) else None
        if (tr is None or tr.type != "matrix_cat" or tr.edges.get("in") != edge
                or t.variables.get(edge) is None or t.variables.get(tr.edges.get("out")) is None
                or t.variables[edge].cardinality != t.variables[tr.edges["out"]].cardinality
                or not any(f.type in ("gaussian_mixture_linear", "gaussian_switched_affine")
                           and _same_equality_class(t, f.edges.get("selector"), tr.edges["out"])
                           for f in t.factors.values())):
            raise ValueError("hidden regime needs a square matrix_cat driving a mixture selector")
        motor = t.factors.get(spec.transition)
        if (motor is not None and motor.type == "gaussian_switched_affine"
                and not _same_equality_class(t, motor.edges.get("selector"), tr.edges["out"])):
            raise ValueError("switched affine filter requires the destination selector")
        dynamic.extend(tr.param_blobs.values())
    return dynamic


def regime_transition_owner(t: Template) -> str | None:
    """A runtime-conditioned column may belong to exactly one filter learner."""
    spec = t.agent
    if not isinstance(spec, GaussianFilterSpec) or not isinstance(spec.regime, RegimeSpec):
        return None
    name = spec.regime.transition
    factor = t.factors.get(name) if isinstance(name, str) else None
    if factor is None or factor.type != "matrix_cat":
        return None
    blob = factor.param_blobs.get("matrix")
    owners = [n for n, plan in t.learnables.items() if blob in plan.blobs]
    if len(owners) == 1:
        owner = t.learnables[owners[0]]
        if (owner.family == "dirichlet" and owner.blobs == (blob,)
                and owner.sources in (None, (name,))):
            return owners[0]
    return None


def validate_window(t: Template, spec) -> list[str]:
    from cffg.core.ir import PortRole

    errors = []

    def names(items):
        return (isinstance(items, tuple) and bool(items)
                and all(isinstance(item, str) and item for item in items)
                and len(set(items)) == len(items))

    if not names(spec.coordinates) or not names(spec.commands):
        return ["Gaussian agent coordinates and commands require unique, ordered names"]
    if isinstance(spec, GaussianFilterSpec) and (spec.control_matrix is None) == (spec.control_port is None):
        return ["Gaussian filter requires one control matrix or control port"]
    bindings = [getattr(spec, field.name) for field in fields(spec)
                if field.name not in ("coordinates", "commands", "indices", "preview_ports", "regime", "options")
                and not (field.name in ("control_matrix", "control_port") and getattr(spec, field.name) is None)]
    if any(not isinstance(value, str) or not value for value in bindings):
        return ["Gaussian agent bindings must be nonempty model-local names"]
    dim = len(spec.coordinates)
    prior = t.factors.get(spec.prior)
    regime = getattr(spec, "regime", None)
    prior_type = "gaussian_mixture" if regime and isinstance(spec, GaussianPlanSpec) else "gaussian"
    if (prior is None or prior.type != prior_type
            or set(prior.param_blobs) != {"mean", "cov"}
            or getattr(t.variables.get(prior.edges.get("out")), "dim", None) != dim):
        return ["Gaussian agent prior requires one vector Gaussian matching its coordinates"]

    dynamic = list(prior.param_blobs.values())
    if regime is not None:
        try:
            dynamic.extend(_regime_parameters(t, spec, prior))
        except ValueError as error:
            errors.append(str(error))
    planning = isinstance(spec, PLAN_SPECS)
    categorical_ports = set()
    if planning:
        edge = t.variables.get(spec.action)
        if isinstance(spec, GaussianPlanSpec):
            if (not getattr(edge, "dim", None) or not isinstance(spec.indices, tuple)
                    or len(spec.indices) != len(spec.commands)
                    or any(type(i) is not int or not 0 <= i < edge.dim for i in spec.indices)
                    or len(set(spec.indices)) != len(spec.indices)):
                errors.append("Gaussian agent action indices must select distinct Gaussian coordinates")
        else:
            selectors = [f.edges["selector"] for f in t.factors.values()
                         if f.type == "gaussian_mixture_linear" and "selector" in f.edges]
            if (getattr(edge, "dim", None) != 0 or edge.cardinality != len(spec.commands)
                    or not any(_drives_selector(t, spec.action, slot) for slot in selectors)):
                errors.append("hybrid plan action must drive a categorical mixture selector matching the commands")
        if not isinstance(spec.preview_ports, tuple) or (spec.preview_ports and not names(spec.preview_ports)):
            return ["Gaussian agent requires distinct named preview ports"]
        ports = set(spec.preview_ports)
        if isinstance(spec, GaussianPlanSpec) and spec.options is not None:
            opt = spec.options
            if (not isinstance(opt, PlanOptions) or opt.port in ports or opt.values not in t.blobs
                    or any(opt.values in owner.blobs for owner in t.learnables.values())
                    or any(opt.values in f.param_blobs.values() for f in t.factors.values())):
                return ["planning options require a separate DATA port and a dedicated values blob"]
            ports.add(opt.port)
    else:
        edge = t.variables.get(spec.posterior)
        if getattr(edge, "dim", None) != dim:
            errors.append("Gaussian agent posterior must be a vector matching the full boundary")
        transition = t.factors.get(spec.transition)
        if isinstance(spec, GaussianFilterSpec):
            if spec.control_port is not None:
                control = t.ports.get(spec.control_port)
                switched = transition is not None and transition.type == "gaussian_switched_affine"
                if (transition is None or transition.type not in ("gaussian_affine", "gaussian_switched_affine")
                        or (switched and regime is None)
                        or control is None or control.role != PortRole.DATA
                        or spec.control_port == spec.observation_port
                        or transition.edges.get("out") != spec.posterior
                        or set(transition.edges) - ({"selector"} if switched else set()) != {"out", "x0", "x1"}
                        or transition.edges["x1"] != control.variable
                        or getattr(t.variables.get(control.variable), "dim", None) != len(spec.commands)
                        or not _state_path(t, prior.edges["out"], transition.edges["x0"])):
                    errors.append("controlled affine transition requires state x0 and applied DATA x1")
            elif (transition is None or transition.type != "gaussian_linear"
                    or "offset" not in transition.param_blobs or spec.control_matrix not in t.blobs):
                errors.append("Gaussian filter requires an affine transition offset and control matrix blob")
            else:
                dynamic.append(transition.param_blobs["offset"])
                if (transition.edges.get("out") != spec.posterior
                        or getattr(t.variables.get(transition.edges.get("in")), "dim", None) != dim):
                    errors.append("the controlled state transition must produce the declared posterior edge")
        else:
            categorical_ports.add(spec.selector_port)
            errors.extend(_selector_filter_errors(t, spec, prior, transition))
        ports = {spec.observation_port, *categorical_ports}

    data_ports = {name for name, port in t.ports.items() if port.role is PortRole.DATA}
    required_ports = ports == data_ports if planning else ports <= data_ports
    if not required_ports or any(
        not getattr(t.variables.get(t.ports[p].variable), "dim", None)
        for p in data_ports - categorical_ports
    ):
        errors.append(
            "Gaussian plan needs its declared Gaussian preview DATA ports"
            if planning else
            "Gaussian filter needs its declared DATA inputs and Gaussian sensors"
        )
    readout = spec.action if planning else spec.posterior
    if any(t.ports[p].variable == readout for p in data_ports):
        errors.append("Gaussian agent readout cannot be a DATA edge with a cavity predictive")
    elif not planning:
        for port in sorted(data_ports - categorical_ports):
            if _same_equality_class(t, t.ports[port].variable, spec.posterior):
                errors.append(f"Gaussian filter observation {port!r} clamps posterior "
                              f"{spec.posterior!r} through equality and gives it zero carry covariance")
    readers = [blob for factor in t.factors.values() for blob in factor.param_blobs.values()]
    if len(set(dynamic)) != len(dynamic) or any(readers.count(blob) != 1 for blob in dynamic):
        errors.append("Gaussian agent effective offset and boundary prior need dedicated blobs")
    if isinstance(spec, GaussianFilterSpec) and spec.control_matrix in dynamic:
        errors.append("control matrix must be independent of dynamic boundary and offset blobs")
    transition_owner = regime_transition_owner(t)
    if any(set(dynamic).intersection(owner.blobs) for name, owner in t.learnables.items()
           if name != transition_owner):
        errors.append("Gaussian agent runtime inputs overlap a learnable")
    return errors


def _selector_filter_errors(t, spec, prior, transition):
    from cffg.core.ir import PortRole

    if transition is None or transition.type != "gaussian_mixture_linear":
        return ["hybrid filter requires a declared switching Gaussian transition"]
    selector = transition.edges.get("selector")
    source = transition.edges.get("in")
    observation = t.ports.get(spec.selector_port)
    command = observation.variable if observation else None
    choice = t.variables.get(command)
    if (choice is None or observation.role != PortRole.DATA or choice.dim
            or choice.cardinality != len(spec.commands) or not _drives_selector(t, command, selector)
            or spec.selector_port == spec.observation_port):
        return ["hybrid filter must observe the executed command as categorical DATA"]
    if (transition.edges.get("out") != spec.posterior or source is None
            or not _same_equality_class(t, prior.edges["out"], source)):
        return ["the commanded transition must connect the Gaussian prior to the posterior"]
    # A local selector driven only by DATA needs no categorical carry.
    if (any(var.dim == 0 for name, var in t.variables.items() if name not in (selector, command))
            or sum(f.type == "gaussian_mixture_linear" for f in t.factors.values()) != 1):
        return ["a hybrid filter cannot carry a hidden regime with a Gaussian marginal"]
    return []
