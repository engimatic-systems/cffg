"""Conditional max-sum traceback and support proofs on discrete Forney forests."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from fractions import Fraction

import jax.numpy as jnp
import numpy as np

from cffg.vm.execution.parameters import constraint_parameters
from cffg.vm.execution.support import host_log_support
from cffg.vm.matching import conditional_assignments, has_injection
from cffg.kernels.runtime import discrete_potential, parameters
from cffg.vm.runtime_types import FailureDiagnostic, MapCertificate, RunStatus, SupportWitness, _replace


@dataclass(frozen=True)
class Trace:
    assignment: dict[str, int]
    # None denotes empty support. Finite scores are sums of exact stored log entries.
    energy: Fraction | None


@dataclass(frozen=True)
class _Node:
    name: str
    edges: tuple[str, ...]
    kind: str
    payload: object


def discrete_graph(arena, state):
    slots = {s: name for name, edge in arena.edges.items() for s in (edge.slot0, edge.slot1)}
    return slots, list(_nodes(arena, state, slots))


def _nodes(arena, state, slots):
    for group in arena.groups:
        equality = group.type == "equality"
        if not equality:
            joint = np.asarray(discrete_potential(group, parameters(group, state.params)))
            if np.any(np.isnan(joint) | np.isposinf(joint)):
                raise ArithmeticError("invalid tree potential")
        for i, name in enumerate(group.members):
            edges = tuple(slots[int(s)] for s in group.scatter[i])
            yield _Node(name, edges, "equality" if equality else "dense",
                        None if equality else joint[i])
    for group in arena.constraint_groups:
        edges = tuple(slots[int(s)] for s in group.scatter)
        values = constraint_parameters(group, state.params)
        if any(p is not None and not np.isfinite(p).all() for p in values):
            raise ArithmeticError("invalid constraint parameter")
        yield _Node(group.members[0], edges, group.type, values)


def allowed_labels(arena, state, slots, nodes):
    """Cut known labels, including observations broadcast by equality trees."""
    mask, evidence = np.asarray(state.clamp_mask), np.asarray(state.clamp_evidence)
    allowed = {}
    for name, edge in arena.edges.items():
        start = arena.message_starts[edge.slot0]
        sl = slice(start, start + edge.card)
        allowed[name] = ~mask[sl] | evidence[sl]
    messages = np.asarray(state.messages)
    for slot in arena.data_slots.values():
        name = slots[slot]
        start = arena.message_starts[slot]
        if not mask[start]:
            row = messages[start:start + arena.edges[name].card]
            if np.any(np.isnan(row) | np.isposinf(row)):
                raise ArithmeticError("invalid tree observation")
            allowed[name] &= host_log_support(row)
    equalities = defaultdict(list)
    for node in nodes:
        if node.kind == "equality":
            for name in node.edges:
                equalities[name].append(node.edges)
    fixed = deque(name for name, values in allowed.items() if values.sum() == 1)
    while fixed:
        name = fixed.popleft()
        for group in equalities[name]:
            for other in group:
                if np.any(allowed[other] & ~allowed[name]):
                    allowed[other] &= allowed[name]
                    if allowed[other].any():
                        fixed.append(other)
    return allowed


def _forest(nodes, allowed=None):
    neighbors = defaultdict(list)
    for node in nodes:
        active = node.edges if allowed is None else [name for name in node.edges if allowed[name].sum() > 1]
        if len(set(active)) != len(active):
            return None  # Two roles of this factor form a self-loop.
        for name in active:
            neighbors[name].append(node)
    parent = {}
    order = []
    for root in nodes:
        if root.name in parent:
            continue
        parent[root.name] = None
        stack = [root]
        while stack:
            node = stack.pop()
            order.append(node)
            for edge in node.edges:
                if edge == parent[node.name]:
                    continue
                for other in neighbors[edge]:
                    if other is node:
                        continue
                    if other.name in parent:
                        return None
                    parent[other.name] = edge
                    stack.append(other)
    return order, parent


def _retain(best, key, cost, labels):
    current = best.get(key)
    if current is None or (cost, labels) < current:
        best[key] = (cost, labels)


def _structured(node, terms, parent):
    """Minimize by matching or running count without expanding a joint table."""
    if node.kind == "alldifferent":
        return conditional_assignments(terms, node.edges.index(parent) if parent is not None else None)
    limit = int(np.asarray(node.payload.threshold))
    rows = {(0, None): (0, ())}
    for edge, costs in zip(node.edges, terms, strict=True):
        following = {}
        for (used, key), (cost, path) in rows.items():
            for label, extra in costs.items():
                updated = used + label
                if updated > limit:
                    continue
                index = updated, label if edge == parent else key
                _retain(following, index, cost + extra, path + (label,))
        rows = following
    best = {}
    for (used, key), (cost, path) in rows.items():
        if node.kind != "exactly_k" or used == limit:
            _retain(best, key, cost, path)
    return best


def _reduce(node, terms, parent, *, weighted=True):
    if node.kind == "dense":
        rows = zip(*np.nonzero(host_log_support(node.payload)))
    elif node.kind == "table":
        rows = np.asarray(node.payload.table)
    elif node.kind == "equality":
        rows = ((label,) * len(terms) for label in terms[0])
    else:
        return _structured(node, terms, parent)
    index = node.edges.index(parent) if parent is not None else None
    best = {}
    for row in rows:
        labels = tuple(map(int, row))
        if any(v not in costs for costs, v in zip(terms, labels, strict=True)):
            continue
        cost = sum(costs[v] for costs, v in zip(terms, labels, strict=True))
        if weighted and node.kind == "dense":
            cost -= Fraction.from_float(float(node.payload[labels]))
        _retain(best, None if index is None else labels[index], cost, labels)
    return best


def _support_witness(arena, state):
    # Restrict the proof to graphs fully represented by _nodes. Never
    # materialize an exponential table for a compact kernel.
    if (arena.n_gslots or arena.n_efslots or arena.dirichlet_groups or arena.gfe_groups
            or arena.gfe_tm_groups or arena.hybrid_gfe_groups or len(arena.delta_pairs)
            or np.any(state.clamp_mask)
            or any(g.mode != "bp" or (g.kernel and g.kernel.binding.supported is not None)
                   for g in arena.groups)):
        return None
    slots, nodes = discrete_graph(arena, state)
    forest = _forest(nodes)
    if forest is None:
        return None
    order, parent = forest
    allowed = allowed_labels(arena, state, slots, ())
    observations = {}
    for port, slot in arena.data_slots.items():
        edge = slots[slot]
        row = allowed[edge]
        if row.all():
            continue
        if row.sum() != 1:
            return None  # Not a valid DATA binding.
        observations[edge] = port, int(row.argmax())

    # A child matters only if it removes an otherwise allowed label.
    # Keep backpointers so a deep tree needs no copied path prefixes.
    bare = {k: dict.fromkeys(map(int, np.flatnonzero(row)), 0) for k, row in allowed.items()}
    terms = bare.copy()
    sources, children = {}, {}
    for node in reversed(order):
        edge = parent[node.name]
        children[node.name] = [sources[k] for k in node.edges if k in sources]
        live = _reduce(node, [terms[k] for k in node.edges], edge, weighted=False)
        if not live:
            pending, factors, data = [node], [], []
            if children[node.name] and not _reduce(
                node, [bare[k] for k in node.edges], None, weighted=False
            ):
                children[node.name] = []
            while pending:
                part = pending.pop()
                factors.append(part.name)
                data.extend(observations[k] for k in part.edges if k in observations)
                pending.extend(children[part.name])
            kind = "local" if len(factors) == 1 else "joint"
            return SupportWitness(kind, tuple(sorted(factors)), tuple(sorted(data)))
        if edge is not None and len(live) < len(bare[edge]):
            sources[edge] = node
            terms[edge] = dict.fromkeys(live, 0)
    return SupportWitness("trajectory")


def explain_support(arena, result):
    """Keep termination evidence intact even when a proof is unavailable."""
    if result.failure is None or result.failure.reason not in ("empty_support", "empty_tree_support"):
        return result
    try:
        witness = _support_witness(arena, result.state)
    except (ArithmeticError, KeyError, ValueError):
        return result
    failure = result.failure
    if witness is not None and witness.kind == "local" and failure.factor is None:
        failure = replace(failure, factor=witness.factors[0])
    if failure.factor is None:
        for plan in arena.constraint_groups:
            if plan.type == "alldifferent":
                indices = arena.message_indices(plan.gather, plan.cards[0])
                if not bool(has_injection(host_log_support(np.asarray(result.state.messages)[indices]))):
                    failure = replace(failure, factor=plan.name)
                    break
    return replace(result, failure=failure, support_witness=witness)


def traceback(arena, state) -> Trace | None:
    """Minimize stored negative log factors independently of the message gauge.

    None denotes a heuristic graph. Empty support is a distinct forest result.
    Factor traversal follows compiled group order, then role order and ascending
    label tuples within each conditional tie. No recursion depends on tree depth.
    """
    if arena.semiring != "max" or len(arena.delta_pairs):
        return None
    slots, nodes = discrete_graph(arena, state)
    allowed = allowed_labels(arena, state, slots, nodes)
    forest = _forest(nodes, allowed)
    if forest is None:
        return None
    order, parent = forest
    scores = {name: dict.fromkeys(map(int, np.flatnonzero(row)), 0) for name, row in allowed.items()}
    choices = {}
    optimum = Fraction(0)
    for node in reversed(order):
        edge = parent[node.name]
        best = _reduce(node, [scores[name] for name in node.edges], edge)
        if not best:
            return Trace({}, None)
        choices[node.name] = best
        if edge is None:
            optimum += best[None][0]
        else:
            scores[edge] = {k: pair[0] for k, pair in best.items()}
    assignment = {}
    for node in order:
        edge = parent[node.name]
        _, labels = choices[node.name][None if edge is None else assignment[edge]]
        assignment.update(zip(node.edges, labels, strict=True))
    return Trace(assignment, optimum)


def refresh_support(engine, state):
    """Discard stale inferred zeros only when current inputs prove feasibility."""
    if not engine._state_is_finite(state):
        return state
    try:
        live = traceback(engine.arena, state)
    except ArithmeticError:
        return state
    if live is None or live.energy is None:
        return state
    mask = np.asarray(state.clamp_mask)
    reset = np.zeros(mask.shape, bool)
    for edge in engine.arena.edges.values():
        for slot in (edge.slot0, edge.slot1) if edge.interior else (edge.slot0,):
            start = engine.arena.message_starts[slot]
            reset[start:start + edge.card] = True
    uniform = engine._state_lifecycle._initial_messages(state.params).astype(state.messages.dtype)
    messages = jnp.where(reset & ~mask, uniform, state.messages)
    return _replace(state, messages=messages)


def certificate(engine, state):
    """Rescore the public decode through the ledger, including all live clamps."""
    trace = traceback(engine.arena, state)
    if trace is None:
        return None
    if trace.energy is None:
        return MapCertificate({}, np.inf, np.inf, np.nan, False, empty_support=True)
    labels = engine.decode(state)
    score = engine.score_assignment(state, labels)
    energy = score.energy
    if not np.isfinite(energy):
        return MapCertificate(labels, float(trace.energy), energy, energy, False)
    actual = sum(Fraction.from_float(value) for value in score.factor_energies.values())
    gap = actual - trace.energy
    return MapCertificate(labels, float(trace.energy), energy, float(gap), gap == 0)


def checked_objective(engine, state):
    try:
        proof = certificate(engine, state)
        if proof is None:
            return engine.objective(state)
        if not proof.optimal or engine.objective(state) != proof.assignment_energy:
            return np.inf
        return proof.assignment_energy
    except (ArithmeticError, ValueError, KeyError):
        return np.nan


def certify_result(engine, result, *, zero_budget):
    """Stationarity and optimality are independent, including on exhaustion."""
    try:
        proof = certificate(engine, result.state)
    except (ArithmeticError, ValueError, KeyError):
        proof = MapCertificate({}, np.nan, np.nan, np.nan, False)
    if proof is None:
        return result
    result = replace(result, map_certificate=proof)
    if proof.empty_support:
        if result.status is RunStatus.DIVERGED:
            return result
        failure = FailureDiagnostic("empty_tree_support", None, "traceback", result.iterations)
        return replace(result, status=RunStatus.INFEASIBLE, failure=failure)
    if result.status is RunStatus.INFEASIBLE and proof.optimal:
        # Inferred zeros can outlive a DATA rebind. Only the messages lack support.
        if zero_budget:
            failure = FailureDiagnostic("iteration_budget", None, "soft", 0)
            return replace(result, status=RunStatus.BUDGET_EXHAUSTED, failure=failure, free_energies=())
        failure = replace(result.failure, reason="empty_message_support")
        return replace(result, status=RunStatus.DIVERGED, failure=failure, residual=np.inf)
    if not proof.optimal and result.status is not RunStatus.BUDGET_EXHAUSTED:
        failure = FailureDiagnostic("invalid_map_assignment", None, "traceback", result.iterations)
        return replace(result, status=RunStatus.DIVERGED, failure=failure, residual=np.inf)
    return result
