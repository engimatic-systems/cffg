"""Versioned boundary declaration for the exact two-clock categorical schedule."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json

import jax.numpy as jnp
import numpy as np

from cffg.compiler import compile_template
from cffg.core import (
    BlobRef, ClockSpec, Component, ConstraintKind, ConstraintSpec, EventSource, FactorSpec, LearnableSpec,
    PortRole, PortSpec, Rate, Template, VariableSpec,
)
from cffg.models.factored import _deterministic_product
from cffg.vm.engine import Engine
from cffg.vm.learn import Learnables
from cffg.core.serialize import structure_hash
from cffg.core.validate import validate


@dataclass(frozen=True)
class HierarchySpec:
    """The two directed messages share one Forney edge, named at both endpoints."""

    parent_template: str
    child_template: str
    parent_port: str
    child_port: str
    child_transition: str
    thickness: int
    version: int = 1
    credit_lag: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version not in (1, 2):
            raise ValueError("unsupported hierarchy declaration version")
        if (type(self.credit_lag) is not int or self.credit_lag < 0
                or (self.version == 1 and self.credit_lag != 1)):
            raise ValueError("invalid hierarchy credit lag")
        if type(self.thickness) is not int or self.thickness < 1:
            raise ValueError("hierarchy temporal thickness must be a positive integer")
        for name in ("parent_template", "child_template", "parent_port", "child_port", "child_transition"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"hierarchy {name} must be a nonempty name")

    def to_json(self):
        data = asdict(self)
        if self.version == 1:
            del data["credit_lag"]
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text):
        fields = json.loads(text)
        if "version" not in fields:
            raise ValueError("unversioned hierarchy declarations are unsupported")
        return cls(**fields)

    def structure_hash(self, parent, child):
        fields = [self.to_json(), structure_hash(parent), structure_hash(child)]
        return sha256(json.dumps(fields).encode()).hexdigest()


def canonical_model(parent_prior, parent_transition, child_prior, child_transition, emission, thickness,
                    *, learn=(), credit_lag=1, clock=None):
    transition = np.asarray(child_transition)
    actions = None
    if transition.ndim == 4:
        regimes, actions, targets, sources = transition.shape
        transition = transition.reshape(regimes * actions, targets, sources)
    if transition.ndim != 3 or min(transition.shape) == 0 or transition.shape[1] != transition.shape[2]:
        raise ValueError("child transition must have shape [regime, destination, source]")
    selectors, x, _ = transition.shape
    r = selectors // actions if actions else selectors
    if np.ndim(emission) != 2:
        raise ValueError("child emission must have shape [observation, state]")
    p_arrays = dict(d=np.full(r, 1/r, dtype=np.result_type(transition.dtype, np.float32)) if parent_prior is None else parent_prior, T=parent_transition)
    c_arrays = dict(d=child_prior, B=transition, A=emission)
    def variables(**cards):
        return {k: VariableSpec(k, int(v)) for k, v in cards.items()}
    def blobs(arrays):
        return {k: BlobRef(k, k + ".npy") for k in arrays}
    parent = Template("slow", variables=variables(old=r, regime=r), factors={
        "initial": FactorSpec("initial", "categorical", {"out": "old"}, param_blobs={"statistic": "d"}),
        "advance": FactorSpec("advance", "matrix_cat", {"out": "regime", "in": "old"}, param_blobs={"matrix": "T"}),
    }, blobs=blobs(p_arrays), ports={"regime": PortSpec("regime", "regime", PortRole.GLUE)})
    child = Template("fast", variables=variables(old=x, new=x, regime=r, observed=np.shape(emission)[0]), factors={
        "initial": FactorSpec("initial", "categorical", {"out": "old"}, param_blobs={"statistic": "d"}),
        "move": FactorSpec("move", "transition_mixture", {"out": "new", "in": "old", "selector": "regime"},
                           param_blobs={"matrices": "B"}),
        "emit": FactorSpec("emit", "matrix_cat", {"out": "observed", "in": "new"}, param_blobs={"matrix": "A"}),
    }, blobs=blobs(c_arrays), ports={"regime": PortSpec("regime", "regime", PortRole.GLUE),
                                     "reading": PortSpec("reading", "observed", PortRole.DATA)})
    if actions:
        child.variables.update(variables(applied=actions, pair=selectors))
        child.ports["applied"] = PortSpec("applied", "applied", PortRole.DATA)
        c_arrays["product"] = _deterministic_product(r, actions, transition.dtype)
        child.blobs["product"] = BlobRef("product", "product.npy")
        child.factors["product"] = FactorSpec(
            "product", "transition_mixture", {"in": "regime", "out": "pair", "selector": "applied"},
            param_blobs={"matrices": "product"})
        child.factors["move"].edges["selector"] = "pair"
        clock = clock or ClockSpec((EventSource("reading", "reading"),), "applied", (
            Component(child.name, sources=("reading",)),
            Component(parent.name, infer=Rate(thickness), after=(child.name,)),
        ))
    child = replace(child, clock=clock)
    for key, template, source in (("T", parent, "advance"), ("B", child, "move"), ("A", child, "emit")):
        if key in learn:
            template.learnables[key] = _owner(key, source)
    spec = HierarchySpec(parent.name, child.name, "regime", "regime", "move", thickness,
                         version=2 if actions or learn else 1, credit_lag=credit_lag)
    return spec, parent, p_arrays, child, c_arrays


def _owner(key, source):
    return LearnableSpec(key, "dirichlet", (key,), (source,), change_hazard=0.)


def _factors(level, template, array_values, kinds):
    try:
        validate(template)
    except ValueError as exc:
        raise ValueError(f"{level} hierarchy template: {exc}") from exc
    if (template.constraints or template.plates or template.agent
            or sorted(f.type for f in template.factors.values()) != sorted(kinds)):
        raise ValueError(f"{level}: unsupported factors, constraints, plates or agent declaration")
    if set(array_values) != set(template.blobs):
        raise ValueError(f"{level}: supply all and only the declared probability arrays")
    if any(f.param_edges for f in template.factors.values()):
        raise ValueError(f"{level}: hierarchy needs fixed categorical factor parameters")
    for name, value in array_values.items():
        a = np.asarray(value)
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"{level} array {name!r} must contain finite nonnegative probabilities")
    return {f.type: f for f in template.factors.values()}


def _port(template, name, role):
    port = template.ports.get(name)
    if port is None or port.role is not role or port.variable not in template.variables:
        raise ValueError(f"{template.name}: missing {role.value} boundary port {name!r}")
    return port.variable


def compile_hierarchy(spec, parent, parent_arrays, child, child_arrays, priors):
    if (parent.name, child.name) != (spec.parent_template, spec.child_template):
        raise ValueError("parent or child template name differs from the hierarchy declaration")
    p = _factors("parent", parent, parent_arrays, ("categorical", "matrix_cat"))
    controlled = bool(child.clock and child.clock.action_port)
    if spec.version == 1 and (controlled or parent.learnables or child.learnables):
        raise ValueError("controlled or learned levels require a v2 hierarchy")
    kinds = ("categorical", "transition_mixture", "matrix_cat")
    c = _factors("child", child, child_arrays, kinds + ("transition_mixture",) * controlled)
    pp, cp = _port(parent, spec.parent_port, PortRole.GLUE), _port(child, spec.child_port, PortRole.GLUE)
    r = parent.variables[pp].cardinality
    if r <= 0 or r != child.variables[cp].cardinality:
        raise ValueError("parent-to-child and child-to-parent boundary cardinalities differ")
    pd, pt = p["categorical"], p["matrix_cat"]
    cd, ct, ce = c["categorical"], child.factors.get(spec.child_transition), c["matrix_cat"]
    if ct is None or ct.type != "transition_mixture":
        raise ValueError("missing fast transition")
    if controlled:
        action = _port(child, child.clock.action_port, PortRole.DATA)
        actions = child.variables[action].cardinality
        product, = (f for f in child.factors.values() if f != ct and f.type == ct.type)
        blob = product.param_blobs["matrices"]
        if (product.edges != {"in": cp, "out": ct.edges["selector"], "selector": action}
                or not np.array_equal(child_arrays[blob], _deterministic_product(r, actions, float))):
            raise ValueError("fast selector must encode the regime and applied primitive in C order")
        if "B" in child_arrays and "B" in priors and np.ndim(priors["B"]) == 4:
            shape = np.shape(child_arrays["B"])
            if np.shape(priors["B"]) != (r, actions, *shape[1:]):
                raise ValueError("controlled prior shape must match the child transition")
            priors = dict(priors, B=np.reshape(priors["B"], shape))
        cp = product.edges["out"]
    if set(priors) != (parent.learnables.keys() | child.learnables.keys()):
        raise ValueError("supply exactly the declared level priors")
    for template, factors in ((parent, {"T": pt}), (child, {"B": ct, "A": ce})):
        for key, owner in template.learnables.items():
            if (key not in factors or owner != _owner(key, factors[key].name)
                    or key not in factors[key].param_blobs.values()):
                raise ValueError("invalid hierarchy learning owner")
    if pt.edges != {"in": pd.edges["out"], "out": pp} or parent.variables[pd.edges["out"]].cardinality != r:
        raise ValueError("parent boundary must expose the destination of the same-cardinality slow transition")
    if (ct.name != spec.child_transition or ct.edges["selector"] != cp or cd.edges["out"] != ct.edges["in"]
            or ce.edges["in"] != ct.edges["out"] or
            child.variables[ct.edges["in"]].cardinality != child.variables[ct.edges["out"]].cardinality):
        raise ValueError("child boundary must select the declared fast transition with a persistent child state")
    if child.clock and any(child.ports[s.port].variable != ce.edges["out"]
                           for s in child.clock.sources if s.port):
        raise ValueError("child clock must bind the emission DATA port")
    if not any(port.variable == ce.edges["out"] and port.role is PortRole.DATA for port in child.ports.values()):
        raise ValueError("child emission requires a terminating observation DATA port")

    # Compile the actual named factors. Reuse the registered packer's parameter
    # address, role order and compiler checks, restoring literal log zero where
    # the generic single-arena encoding uses its finite structural sentinel.
    learners, arenas = [], []

    def packed(level, template, arrays, factors):
        try:
            arena = compile_template(template, arrays=arrays)
        except ValueError as exc:
            raise ValueError(f"{level} hierarchy template: {exc}") from exc
        arenas.append(arena)
        learner = None
        if template.learnables:
            counts = {k: priors[k] for k in template.learnables}
            learner = Learnables(Engine(arena), counts)
        learners.append(learner)
        result = []
        for f in factors:
            addr, = arena.member_of[f.name].parameters
            raw = np.asarray(arrays[addr.blob])
            axis = addr.probability_axis
            dtype = np.dtype(jnp.result_type(raw, jnp.float32))
            eps = np.finfo(dtype).eps
            if learner and addr.blob in learner.plans:
                mean = learner.expected(addr.blob)
                if not np.allclose(raw, mean, rtol=8*eps, atol=0):
                    raise ValueError("hierarchy prior means must match the declared tables")
            if not np.allclose(raw.sum(axis=axis, dtype=np.float64), 1, rtol=0, atol=8*eps):
                raise ValueError(f"{level} factor {f.name!r} has a non-stochastic probability column")
            if np.any((raw > 0) & (raw < np.finfo(dtype).tiny)):
                raise ValueError(f"{level} factor {f.name!r}: positive subnormal probability in runtime dtype {dtype}")
            logs = np.asarray(arena.log_params[addr.key][addr.index])
            if addr.permutation:
                logs = logs.transpose(np.argsort(addr.permutation))
            result.append(jnp.asarray(np.where(raw > 0, logs, -np.inf), dtype=dtype))
        return result

    values = packed("parent", parent, parent_arrays, (pd, pt)) + packed("child", child, child_arrays, (cd, ct, ce))
    return (*values, tuple(learners), arenas[1])


def preference_window(emission, preference, context):
    """One conditional branch with C[observation,parent] and E[parent,regime].

    The forecast supplies the conditional predicted state as the prior
    for each candidate and clamps the regime once in each branch.
    """
    a, c, e = map(np.asarray, (emission, preference, context))
    if any(v.ndim != 2 or 0 in v.shape for v in (a, c, e)) or c.shape != (len(a), len(e)):
        raise ValueError("expected A[outcome,state], C[outcome,parent], E[parent,regime]")
    cards = dict(state=a.shape[1], outcome=len(a), parent=len(e), regime=e.shape[1])
    arrays = dict(A=a, C=c, E=e, d=np.full(a.shape[1], 1/a.shape[1], dtype=np.result_type(a, np.float32)))
    template = Template(
        "conditional",
        variables={k: VariableSpec(k, int(v)) for k, v in cards.items()},
        factors={
            "prior": FactorSpec("prior", "categorical", {"out": "state"}, param_blobs={"statistic": "d"}),
            "sensor": FactorSpec("sensor", "matrix_cat", {"out": "outcome", "in": "state"},
                                 param_blobs={"matrix": "A"}),
            "goal": FactorSpec("goal", "matrix_cat", {"out": "outcome", "in": "parent"},
                               param_blobs={"matrix": "C"}),
            "context": FactorSpec("context", "matrix_cat", {"out": "parent", "in": "regime"},
                                  param_blobs={"matrix": "E"}),
        },
        ports={"regime": PortSpec("regime", "regime", PortRole.DATA)},
        blobs={k: BlobRef(k, k + ".npy") for k in arrays},
        constraints=[
            ConstraintSpec(ConstraintKind.P_SUBSTITUTION, "sensor", (("substituted_role", "out"),)),
            ConstraintSpec(ConstraintKind.MEAN_FIELD, "goal"),
        ],
    )
    return template, arrays
