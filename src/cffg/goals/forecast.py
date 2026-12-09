"""Attach finite path predicates to the actual planning variables, using ordinary BP."""

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, floor, inf

import numpy as np

from cffg.core.ir import ConstraintKind, PortRole
from cffg.core.validate import validate

from .authoring import _integer, _ordered_labels
from .finite import FiniteGraph
from .lowering import _combined_prior
from .numeric_units import validate_numeric_units
from .timing import GoalProgress, TimedGoal, _count_summary, _entry_phase

_PATH_METHODS = {"always", "eventually", "enter_and_hold", "per_window"}


def _prefix(progress, name, goal):
    if not isinstance(progress, GoalProgress) or progress.declaration(name) != goal:
        raise ValueError("committed progress belongs to a different goal declaration")
    prefix = progress.prefix(name)
    if not prefix["closed"] and (prefix["ticks"] != progress.ticks or
            (goal.over.length is not None and prefix["ticks"] >= goal.over.length)):
        raise ValueError("committed progress clock disagrees with the live window")
    return prefix


def forecast_cutoffs(goals, progress, horizon):
    """Name the active path goals whose modeled prefix ends before their window."""
    result = {}
    for name, goal in goals.items():
        if isinstance(goal, TimedGoal) and goal.method in _PATH_METHODS:
            prefix = _prefix(progress, name, goal)
            if not prefix["closed"]:
                if goal.over.length is None:
                    result[name] = "open_episode"
                elif goal.over.length - prefix["ticks"] > horizon:
                    result[name] = "window_exceeds_horizon"
    return result


def _check_binding(template, logical, binding):
    if not isinstance(binding, Mapping) or binding.get("role") not in (
        "state", "action", "predicted_observation"
    ):
        raise ValueError(f"{logical!r} needs a role and rolling categorical slice bindings")
    unknown = set(binding) - {"role", "edges", "data", "labels", "generators", "units", "cardinality"}
    if unknown:
        raise ValueError(f"{logical!r} has unsupported discrete forecast fields {unknown}")
    edges = binding.get("edges")
    if not isinstance(edges, (tuple, list)) or not edges:
        raise ValueError(f"{logical!r} needs a nonempty sequence of planning edges")
    generators = binding.get("generators")
    if generators is not None and (binding["role"] != "predicted_observation"
                                   or not isinstance(generators, (tuple, list))
                                   or len(generators) != len(edges)):
        raise ValueError(f"{logical!r} needs one generator per predicted observation slice")
    size = None
    for i, edge in enumerate(edges):
        where = f"{logical!r} slice {i + 1} ({edge!r})"
        v = template.variables.get(edge) if isinstance(edge, str) else None
        if v is None or v.family != "discrete":
            raise ValueError(f"{where} needs a finite categorical planning edge")
        if size is not None and v.cardinality != size:
            raise ValueError(f"{where} changes categorical domain")
        size = v.cardinality
        ends = [(f, r) for f in template.factors.values() for r, e in f.all_edges().items()
                if e == edge]
        if any(p.role == PortRole.DATA for p in template.ports_of(edge)):
            raise ValueError(f"{where} is a DATA port")
        if any(r in f.param_edges or f.type == "dirichlet" for f, r in ends):
            raise ValueError(f"{where} is a parameter carrier")
        for c in template.constraints:
            if c.kind == ConstraintKind.P_SUBSTITUTION and any(
                c.target == f.name and c.detail_dict().get("substituted_role") == r for f, r in ends
            ):
                raise ValueError(f"{where} cannot branch the substituted output of {c.target!r}")
        if binding["role"] == "predicted_observation":
            # A unary categorical can itself generate an open independent sensor.
            # On an interior edge it may instead be the facing preference.
            possible = [(f.name, r) for f, r in ends if r == "out"
                        and (len(ends) == 1 or f.type != "categorical")]
            given = generators[i] if generators is not None else None
            if (given is None and len(possible) != 1) or (given is not None and
                    (not isinstance(given, (tuple, list)) or tuple(given) not in possible)):
                raise ValueError(f"{where} needs an incident observation generator")
    if "cardinality" in binding and _integer(binding["cardinality"], "cardinality") != size:
        raise ValueError(f"{logical!r} declares a cardinality different from its planning slices")
    return len(edges)


def _domains(template, bindings, region, known):
    domains = {}
    for logical in region.names:
        binding = bindings[logical]
        edges = binding["edges"]
        size = template.variables[edges[0]].cardinality
        labels = binding.get("labels")
        ordered = _ordered_labels(labels) if labels is not None else None
        leaves = []
        stack = [region]
        while stack:
            leaf = stack.pop()
            if logical not in leaf.names:
                continue
            stack.extend(getattr(leaf, "children", ()))
            authored = getattr(getattr(leaf, "value", None), "labels", None)
            if authored is not None:
                if ordered is not None and ordered != authored:
                    raise ValueError(f"label maps disagree for {logical!r}")
                ordered = authored
            if hasattr(leaf, "members"):
                leaves.append(leaf)
        domain = range(size) if ordered is None else ordered
        if len(domain) != size:
            raise ValueError(f"label count differs from the cardinality of {logical!r}")
        label_map = None if ordered is None else {label: i for i, label in enumerate(ordered)}
        for leaf in leaves:
            # Resolve membership through the same range and label checks as a
            # hard categorical sample goal, including the stored-index type.
            leaf.allow()._utilities_for_domain(size, labels=label_map)
        for edge in edges:
            role, order = known.get(edge, (binding["role"], None))
            if role != binding["role"] or (order is not None and ordered is not None and order != ordered):
                raise ValueError(f"inconsistent categorical bindings on {edge!r}")
            known[edge] = (role, order if ordered is None else ordered)
        domains[logical] = domain
    return domains


@dataclass(frozen=True)
class _Membership:
    edges: tuple
    truth: tuple

    def lower(self, graph, step):
        return graph.deterministic((graph.tap(self.edges[step]),), self.truth, 2, "predicate")


@dataclass(frozen=True)
class _Logical:
    kind: str
    children: tuple

    def lower(self, graph, step):
        op = np.logical_or if self.kind == "any" else np.logical_and
        table = op.outer([False, True], [False, True])
        result = self.children[0].lower(graph, step)
        for child in self.children[1:]:
            other = child.lower(graph, step)
            result = graph.deterministic((result, other), table, 2, "predicate")
        return result


def _predicate(region, bindings, domains):
    if len(region.names) > 1:
        children = getattr(region, "children", ())
        if not children or region.kind not in ("any", "all"):
            raise ValueError("joint numeric expression needs a qualified categorical predicate")
        return _Logical(region.kind, tuple(_predicate(child, bindings, domains) for child in children))
    logical, = region.names
    truth = tuple(region.truth({logical: value}) for value in domains[logical])
    if any(v is None for v in truth):
        raise ValueError(f"{logical!r} needs additional history to determine the predicate")
    return _Membership(tuple(bindings[logical]["edges"]), truth)


def _count_cap(goal):
    """Counts above the last Boolean threshold have identical future verdicts."""
    if goal.count is None or goal.rule.truth_scores is None:
        return None
    region = goal.rule.region
    if region.kind == "at_least" and abs(region.lo) != inf:
        return max(0, ceil(region.lo))
    last = region.target if region.kind == "near" else region.hi
    if last is not None and abs(last) != inf:
        return max(0, floor(last) + 1)
    return None


def _count_state(goal, count, previous, cap):
    if cap is not None and count >= cap:
        return cap, None
    return count, previous if goal.count.by == "entry" else None


def _next(goal, state, member, tick, cap):
    if goal.method == "eventually":
        return state or member
    if goal.method == "always":
        return state and member
    if goal.method == "enter_and_hold":
        return _entry_phase(state, member, tick, goal.step)
    count, prev = state
    hit = member and (goal.count.by == "sample" or prev is False)
    return _count_state(goal, count + int(hit), member, cap)


def _terminal(goals, states, tail):
    goal = goals[0]
    # Map monitor states to one terminal label. Pending has zero relative
    # utility, separately normalized with the two declared Boolean outcomes.
    partial = tail != 0
    if goal.rule.truth_scores is not None:
        weights = []
        for g in goals:
            yes, no = g.rule.truth_scores
            weights.append([no, yes] + ([0] if partial else []))
        indices = []
        for state in states:
            if goal.count is not None:
                truth, _ = _count_summary(goal, (state,), tail)
            elif goal.method == "enter_and_hold":
                truth = None if partial else state == "holding"
                if state == "failed":
                    truth = False
            elif partial and state != (goal.method == "eventually"):
                truth = None
            else:
                truth = state
            indices.append(2 if truth is None else int(truth))
        return indices, weights

    # A graded count can be settled for one named cost while another is
    # pending. Keep both contributions on the same terminal outcome.
    outcomes = [
        tuple(state[0] if not partial or _count_summary(g, (state,), tail)[1] is not None
              else None for g in goals)
        for state in states
    ]
    labels = set(outcomes)
    if partial:
        labels.add((None,) * len(goals))
    ordered = sorted(labels, key=lambda row: tuple((n is None, n) for n in row))
    positions = {outcome: i for i, outcome in enumerate(ordered)}
    weights = [
        [0 if row[i] is None else g.rule.log_weight({"__count__": row[i]}) for row in ordered]
        for i, g in enumerate(goals)
    ]
    return [positions[outcome] for outcome in outcomes], weights


def _install(graph, goals, prefix, predicate, horizon):
    goal = goals[0]
    length = goal.over.length
    ticks = prefix["ticks"]
    steps = horizon if length is None else min(horizon, length - ticks)
    cap = _count_cap(goal)
    states = prefix["attainable"]
    if goal.count is not None:
        states = tuple(dict.fromkeys(_count_state(goal, n, old, cap) for n, old in states))
    if len(states) != 1:
        raise ValueError("uncertain committed progress needs a joint boundary with world state")
    prior = None
    for k in range(steps):
        membership = predicate.lower(graph, k)
        index = {}
        rows = []
        for member in (False, True):
            row = []
            for old in states:
                dest = _next(goal, old, member, ticks + k + 1, cap)
                row.append(index.setdefault(dest, len(index)))
            rows.append(row)
        states = tuple(index)
        if prior is None:
            prior = graph.deterministic((membership,), [r[0] for r in rows], len(states), "progress")
        else:
            prior = graph.deterministic((membership, prior), rows, len(states), "progress")
    tail = None if length is None else length - ticks - steps
    destinations, utilities = _terminal(goals, states, tail)
    probs = _combined_prior(np.ones(len(utilities[0])), utilities, graph.dtype)
    verdict = graph.deterministic((prior,), destinations, len(probs), "verdict")
    graph.factor("categorical", {"out": verdict}, "statistic", probs, graph.name("preference"))


def lower_forecasts(template, arrays, *, bindings, goals, progress, dtype=np.float32):
    """Return a private native graph and points, preserving the modeled joint path.

    Each named timed goal receives the finite prefix from the matching GoalProgress.
    Identical bound path predicates with the same window and committed boundary
    share deterministic transitions. Their log weights add before normalization.
    Trees admit exact BP; a cycle in the combined graph retains the native solver's
    loopy Bethe semantics. Existing epistemic owners cannot be split on their
    substituted output. Use forecast_cutoffs to disclose open-ended prefixes.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("forecast probabilities require float32 or float64")
    if not all(isinstance(x, Mapping) for x in (arrays, bindings, goals)):
        raise TypeError("arrays, bindings and goals must be mappings")
    if goals and template.plates:
        raise ValueError("expand_plates before temporal forecast binding")
    validate(template)
    t = deepcopy(template)
    points = {name: np.array(blob, copy=True) for name, blob in arrays.items()}
    graph = FiniteGraph(t, points, dtype, namespace="path_goal")
    known = {}
    groups = defaultdict(list)
    for name, goal in goals.items():
        try:
            if not isinstance(name, str) or not name or not isinstance(goal, TimedGoal):
                raise ValueError("expected a named timed declaration")
            if goal.method not in _PATH_METHODS or (goal.method == "per_window") != (goal.count is not None):
                raise ValueError("expected a path predicate or a per_window count")
            if goal.rule.objective == "gfe":
                raise ValueError("a derived path verdict has no registered GFE owner")
            horizons = {_check_binding(template, key, bindings.get(key)) for key in goal.names}
            validate_numeric_units(goal, {key: {**bindings[key], "dim": 1} for key in goal.names})
            if len(horizons) != 1:
                raise ValueError("joint predicate needs aligned chronological slice bindings")
            prefix = _prefix(progress, name, goal)
            if not prefix["closed"]:
                region = goal.rule.region if goal.count is None else goal.count.region
                domains = _domains(template, bindings, region, known)
                predicate = _predicate(region, bindings, domains)
                count_by = goal.count.by if goal.count is not None else None
                boolean = goal.rule.truth_scores is not None
                threshold = goal.rule.region if count_by and boolean else None
                scope = (goal.method, goal.over, goal.step, count_by, boolean, threshold)
                boundary = (prefix["ticks"], prefix["previous_truth"], prefix["attainable"])
                groups[predicate, scope, boundary].append((name, goal))
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError(f"goal {name!r} forecast.joint: {exc}") from exc
    for (predicate, _, _), entries in groups.items():
        names, declarations = zip(*entries, strict=True)
        first = declarations[0]
        horizon = len(bindings[first.names[0]]["edges"])
        try:
            _install(graph, declarations, progress.prefix(names[0]), predicate, horizon)
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError(f"goals {names!r} forecast.joint: {exc}") from exc
    validate(t)
    return t, points
