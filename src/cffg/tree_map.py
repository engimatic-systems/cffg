"""Conditional max-sum traceback on discrete Forney forests (D21)."""

from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from cffg.execution.parameters import constraint_parameters
from cffg.execution.support import host_log_support
from cffg.kernel_runtime import discrete_potential, parameters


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


def _support(arena, state, slots, nodes):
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


def _forest(nodes, allowed):
    neighbors = defaultdict(list)
    for node in nodes:
        active = [name for name in node.edges if allowed[name].sum() > 1]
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
    """Minimize by used-label mask or running count. Never expand a joint table."""
    distinct = node.kind == "alldifferent"
    limit = None if distinct else int(np.asarray(node.payload.threshold))
    rows = {(0, None): (0, ())}
    for edge, costs in zip(node.edges, terms, strict=True):
        following = {}
        for (used, key), (cost, path) in rows.items():
            for label, extra in costs.items():
                if distinct:
                    bit = 1 << label
                    if used & bit:
                        continue
                    updated = used | bit
                else:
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


def _reduce(node, terms, parent):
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
        if node.kind == "dense":
            cost -= Fraction.from_float(float(node.payload[labels]))
        _retain(best, None if index is None else labels[index], cost, labels)
    return best


def traceback(arena, state) -> Trace | None:
    """Minimize stored negative log factors independently of the message gauge.

    None denotes a heuristic graph. Empty support is a distinct forest result.
    Factor traversal follows compiled group order, then role order and ascending
    label tuples within each conditional tie. No recursion depends on tree depth.
    """
    if arena.semiring != "max" or len(arena.delta_pairs):
        return None
    slots = {s: name for name, edge in arena.edges.items() for s in (edge.slot0, edge.slot1)}
    nodes = list(_nodes(arena, state, slots))
    allowed = _support(arena, state, slots, nodes)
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
