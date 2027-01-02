"""Lower supported sample goals into native, serializable graph declarations."""

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from math import inf, log

import numpy as np

from cffg.core.goals import GoalSpec
from cffg.core.ir import BlobRef, ConstraintKind, ConstraintSpec, FactorSpec, PortRole
from cffg.core.validate import validate
from cffg.kernels.registry import BUILTIN_KERNELS, kernel_for


@dataclass(frozen=True)
class _BoundRule:
    name: str
    role: str
    objective: str
    generator: tuple[str, str] | None
    labels: tuple | None
    weights: tuple


def _require_builtin(name):
    if kernel_for(name) is not BUILTIN_KERNELS[name]:
        raise ValueError(f"goal lowering requires the registered built-in {name} kernel")


def _combined_prior(base, utilities, dtype):
    """Normalize b_i exp(sum_j u_ji) once, retaining all represented contrasts."""
    scores = []
    for p, column in zip(base, zip(*utilities, strict=True), strict=True):
        if p == 0 or -inf in column:
            scores.append(None)
        else:
            # Cancel arbitrary common offsets before converting integers to float.
            scores.append(sum(map(Fraction, column), Fraction(log(p))))
    live = [s for s in scores if s is not None]
    if not live:
        raise ValueError("empty support after combining the base prior and goals")
    peak = max(live)
    try:
        relative = [-inf if s is None else float(s - peak) for s in scores]
    except OverflowError as error:
        raise ValueError("finite combined log weights exceed representable range") from error
    return GoalSpec.from_utilities(relative).probabilities(dtype)


def _edge_binding(template, edge, ends):
    """Infer only roles available from the wiring of this physical edge."""
    if edge not in template.variables:
        raise ValueError(f"unknown planning edge {edge!r}")
    ports = template.ports_of(edge)
    if any(port.role is PortRole.DATA for port in ports):
        raise ValueError(f"a planning goal cannot consume DATA at {edge!r}")
    sensors = [
        f for f, port in ends if port == "out"
        and f.type in {"matrix_cat", "gaussian_mixture", "gaussian_mixture_linear"}
    ]
    action = edge == getattr(template.agent, "action", None) or any(
        f.type == "transition_mixture" and port == "selector" for f, port in ends
    )
    target = any(port.role is PortRole.GOAL for port in ports) or any(
        f.type in {"categorical", "gaussian"} and port == "out" for f, port in ends
    )
    if len(sensors) > 1 or (sensors and action and target):
        raise ValueError(f"ambiguous generator or role on {edge!r}, supply an explicit binding")
    if sensors and target:
        return {"edge": edge, "role": "predicted_observation", "generator": (sensors[0].name, "out")}
    return {"edge": edge, "role": "action" if action else "state"}


def _bound_rules(template, bindings, goals):
    from cffg.goals import CategoricalRule

    grouped = defaultdict(list)
    for name, rule in goals.items():
        if not isinstance(name, str) or not name:
            raise ValueError("each goal needs a nonempty string ID")
        if not isinstance(rule, CategoricalRule):
            raise ValueError(f"goal {name!r}: expected a single-slice categorical rule")
        binding = bindings.get(rule.name)
        if not isinstance(binding, Mapping):
            raise ValueError(f"goal {name!r}: missing slice binding for {rule.name!r}")
        fields = set(binding) - {"edge", "role", "labels", "generator"}
        if fields:
            raise ValueError(f"goal {name!r}: unknown slice binding fields {fields}")
        edge, role = binding.get("edge"), binding.get("role")
        variable = template.variables.get(edge) if isinstance(edge, str) else None
        if variable is None or variable.family != "discrete":
            raise ValueError(f"goal {name!r}: {edge!r} must name a categorical planning edge")
        if role not in ("predicted_observation", "action", "state"):
            raise ValueError(f"goal {name!r}: unsupported categorical binding role {role!r}")
        observation = role == "predicted_observation"
        objective = rule.objective or ("gfe" if observation else "bfe")
        if objective == "gfe" and not observation:
            raise ValueError(f"goal {name!r}: GFE needs a predicted observation generator")
        generator = binding.get("generator")
        if generator is not None:
            if (not observation or not isinstance(generator, (tuple, list))
                    or len(generator) != 2 or not all(isinstance(v, str) for v in generator)):
                raise ValueError(f"goal {name!r}: generator must be an observation (factor, role)")
            generator = tuple(generator)
        try:
            weights = rule._utilities_for_domain(variable.cardinality, labels=binding.get("labels"))
        except ValueError as error:
            raise ValueError(f"goal {name!r} on {edge!r}: {error}") from error
        labels = binding.get("labels")
        ordered = rule._value.labels if labels is None else tuple(sorted(labels, key=labels.__getitem__))
        grouped[edge].append(_BoundRule(name, role, objective, generator, ordered, weights))
    return grouped


def _observation_owner(template, endpoints, generator, objective):
    _require_builtin("matrix_cat")
    candidates = [(f.name, role) for f, role in endpoints if f.type == "matrix_cat" and role == "out"]
    if generator is None and len(endpoints) != 1:
        raise ValueError("an interior observation edge needs an explicit generator (factor, 'out')")
    if len(candidates) != 1 or (generator is not None and generator != candidates[0]):
        raise ValueError("expected exactly one incident matrix_cat.out generator")
    owner = template.factors[candidates[0][0]]
    if owner.param_edges or "matrix" not in owner.param_blobs:
        raise ValueError("requires a matrix blob, not a parameter edge")
    matrix = owner.param_blobs["matrix"]
    learnable = next((s for s in template.learnables.values() if matrix in s.blobs), None)
    detail = (("substituted_role", "out"),)
    if learnable is not None:
        if learnable.family != "dirichlet" or learnable.change_hazard is not None:
            raise ValueError("a learned sensor requires a stationary Dirichlet owner")
        # A predicted outcome is never evidence, even on the ordinary BP path.
        # Preserve every other reader and any tighter declared source restriction.
        sources = learnable.sources
        if sources is None:
            blobs = set(learnable.blobs)
            sources = sorted(f.name for f in template.factors.values()
                             if not blobs.isdisjoint(f.param_blobs.values()))
        template.learnables[learnable.name] = replace(
            learnable, sources=tuple(name for name in sources if name != owner.name)
        )
        detail = (("parameter_uncertainty", "dirichlet"), *detail)
    bead = ConstraintSpec(ConstraintKind.P_SUBSTITUTION, owner.name, detail)
    constraints = [c for c in template.constraints if c.target == owner.name
                   and c.kind is not ConstraintKind.DELTA]
    if constraints and (objective != "gfe" or any(c != bead for c in constraints)):
        raise ValueError(f"existing constraint on {owner.name!r} conflicts with {objective}")
    if objective == "gfe" and not constraints:
        template.constraints.append(bead)
    elif len(constraints) > 1:
        # Equivalent repeated declarations are legal IR. Emit the owner once.
        template.constraints = [c for c in template.constraints if c != bead] + [bead]


def _base_prior(template, arrays, prior, size):
    if prior is None:
        return np.ones(size)
    source = prior.param_blobs.get("statistic")
    if not source or source not in arrays:
        raise ValueError(f"provide the fixed statistic array for prior {prior.name!r}")
    if any(source in s.blobs for s in template.learnables.values()):
        raise ValueError(f"cannot detach learnable prior {prior.name!r}")
    if any(b.prior == prior.name for b in (*getattr(template.agent, "beliefs", ()),
                                             *template.carries.values())):
        raise ValueError(f"cannot replace rolling belief prior {prior.name!r}")
    base = np.asarray(arrays[source])
    if base.shape != (size,) or base.dtype.kind not in "biuf":
        raise ValueError(f"expected {size} real prior probabilities in {source!r}")
    base = np.asarray(base, dtype=np.float64)
    if not np.isfinite(base).all() or (base < 0).any() or not np.isclose(base.sum(), 1.0, atol=1e-6):
        raise ValueError(f"invalid probability distribution in {source!r}")
    if np.any((base > 0) & (base < np.finfo(base.dtype).tiny)):
        raise ValueError(f"native log packing cannot preserve subnormal base weights in {source!r}")
    return base


def _install(template, arrays, edge, rules, endpoints, name, dtype):
    _require_builtin("categorical")
    roles = {(rule.role, rule.objective) for rule in rules}
    if len(roles) != 1:
        raise ValueError("conflicting roles or objectives on the same edge")
    role, objective = roles.pop()
    if len({rule.labels for rule in rules if rule.labels is not None}) > 1:
        raise ValueError("inconsistent label orders for goals on the same physical edge")
    ports = template.ports_of(edge)
    if any(p.role == PortRole.DATA for p in ports):
        raise ValueError("a planning goal cannot consume a DATA port")
    if any(r in f.param_edges or f.type == "dirichlet" for f, r in endpoints):
        raise ValueError("a parameter carrier cannot be bound as a categorical outcome")
    if role == "predicted_observation":
        generators = {rule.generator for rule in rules if rule.generator is not None}
        if len(generators) > 1:
            raise ValueError("conflicting generator bindings on the same edge")
        if objective == "gfe" and any(c.kind is ConstraintKind.DELTA and c.target == edge
                                      for c in template.constraints):
            raise ValueError("P-substitution requires a predictive observation, not a point-mass constraint")
        _observation_owner(template, endpoints, next(iter(generators), None), objective)
    else:
        for factor, endpoint in endpoints:
            if any(c.kind is ConstraintKind.P_SUBSTITUTION and c.target == factor.name
                   and c.detail_dict().get("substituted_role") == endpoint
                   for c in template.constraints):
                raise ValueError("ordinary goal conflicts with an existing P-substituted output")
    priors = [f for f, r in endpoints if f.type == "categorical" and r == "out"]
    if len(priors) > 1:
        raise ValueError("ambiguous categorical base: two priors face the target edge")
    prior = priors[0] if priors else None
    if prior is None and (len(endpoints) != 1 or len(ports) != 1):
        raise ValueError("fully connected edge needs an existing fixed prior or an explicit goal port")
    if prior is not None and any(c.target == prior.name and c.kind is not ConstraintKind.DELTA
                                 for c in template.constraints):
        raise ValueError(f"the existing categorical prior {prior.name!r} must be unconstrained")
    size = template.variables[edge].cardinality
    base = _base_prior(template, arrays, prior, size)
    arrays[name] = _combined_prior(base, [rule.weights for rule in rules], dtype)
    template.blobs[name] = BlobRef(name, f"{name}.npy")
    if prior is not None:
        template.factors[prior.name] = replace(prior, param_blobs={"statistic": name})
    else:
        del template.ports[ports[0].name]
        template.factors[name] = FactorSpec(name, "categorical", {"out": edge},
                                            param_blobs={"statistic": name})


def lower(template, arrays, *, bindings, goals, dtype=np.float32):
    """Return a private template and arrays with the bound sample goals.

    Each binding declares an edge and its role (predicted_observation, state or
    action). Optional labels map names to indices. An interior observation also
    needs its generator pair (factor name, 'out'). Numeric bindings can
    declare units for a scalar or each coordinate of a vector. Gaussian action
    bindings may specify a full permutation of physical indices in command order.

    A learned terminal sensor retains its Dirichlet owner but cannot supply
    counts. Its GFE matrix blob holds positive concentrations, its BFE blob
    holds probabilities. Write the current posterior through Learnables before
    solving to use raw counts (GFE) or expected logs (BFE), respectively.

    The emitted row is c_i = b_i exp(sum_j u_ji) / Z, with unit base weights
    on a newly attached categorical factor. Gaussian point rules use a
    normalized observation-space likelihood. A full-dimensional goal on a
    mixture output may use the native hybrid GFE composite. Interval bands contribute
    their declared piecewise-constant log weights to the native forest.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("goal probabilities require float32 or float64")
    if not all(isinstance(value, Mapping) for value in (arrays, bindings, goals)):
        raise TypeError("arrays, bindings and goals must be mappings")
    if goals and template.plates:
        raise ValueError("expand_plates(template) before binding goals so all parameter owners are visible")
    validate(template)
    endpoints = defaultdict(list)
    for factor in template.factors.values():
        for port, edge in factor.all_edges().items():
            endpoints[edge].append((factor, port))
    bindings = {
        name: _edge_binding(template, value, endpoints[value]) if isinstance(value, str) else value
        for name, value in bindings.items()
    }
    from .authoring import CategoricalRule
    from .numeric import NumericRegion, NumericRule

    numeric = {name: rule for name, rule in goals.items() if isinstance(rule, NumericRule)}
    for name, rule in goals.items():
        # Naked var.allow() also supports categorical tables. The bound edge
        # supplies its domain; a unit interval potential keeps the base measure.
        if (isinstance(rule, CategoricalRule) and isinstance(rule.region, NumericRegion)
                and rule.region.kind == "whole" and rule._value.labels is None):
            binding = bindings.get(rule.name)
            edge = binding.get("edge") if isinstance(binding, Mapping) else None
            var = template.variables.get(edge) if isinstance(edge, str) else None
            if var is not None and var.family in ("gaussian", "interval"):
                numeric[name] = rule.region.allow(objective=rule.objective)
    grouped = _bound_rules(template, bindings, {k: v for k, v in goals.items() if k not in numeric})
    result = deepcopy(template)
    points = {k: np.array(v, copy=True) for k, v in arrays.items()}
    occupied = set(template.blobs) | set(template.factors) | set(points)
    paths = {blob.path for blob in template.blobs.values()}
    index = 0
    for edge, rules in sorted(grouped.items()):
        while True:
            name = f"categorical_goal_{index}"
            index += 1
            if name not in occupied and f"{name}.npy" not in paths:
                break
        try:
            _install(result, points, edge, rules, endpoints[edge], name, dtype)
        except ValueError as error:
            ids = ", ".join(rule.name for rule in rules)
            raise ValueError(f"goals [{ids}] on {edge!r}: {error}") from error
    if numeric:
        from .finite import install_finite

        numeric = install_finite(result, points, bindings, numeric, dtype)
    if numeric:
        from .native import install_numeric

        install_numeric(result, points, bindings, numeric, dtype)
    validate(result)
    return result, points
