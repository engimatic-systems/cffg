"""Branch-and-bound search for D17's deterministic causal commitment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import fsum, inf, isfinite, log
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from cffg.models.contingent import rollout_distributions


class SearchStatus(str, Enum):
    OPTIMAL = "optimal"
    PARTIAL = "partial"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INFEASIBLE = "infeasible"


class BranchStatus(str, Enum):
    COMMITTED = "COMMITTED"
    UNREACHABLE = "UNREACHABLE"
    UNEXPANDED = "UNEXPANDED"


class BranchLookupError(LookupError):
    def __init__(self, status):
        self.status = status
        super().__init__(status.value)


@dataclass(frozen=True)
class SearchBranch:
    status: BranchStatus
    action: int | None = None


@dataclass(frozen=True)
class _Node:
    lower: float
    upper: float
    action: int | None
    children: dict[int, _Node]
    frontier: np.ndarray | None = None


@dataclass(frozen=True)
class ContingentSearchResult:
    status: SearchStatus
    branches: Mapping[tuple[int, ...], SearchBranch]
    expected_loss: float | None
    loss_bounds: tuple[float, float]
    expanded_actions: int
    dominated_actions: int
    _model: ContingentSearch
    _frontier: Mapping[tuple[int, ...], np.ndarray]
    _remaining: int

    def branch(self, history=()):
        history = tuple(history)
        if len(history) >= self._remaining:
            raise ValueError("history exceeds the policy horizon")
        for i, reading in enumerate(history):
            if type(reading) is bool or not isinstance(reading, (int, np.integer)) or not 0 <= reading < len(self._model.goals):
                raise ValueError("invalid observation category")
            parent = self.branches.get(history[:i])
            if parent and parent.status is BranchStatus.UNEXPANDED:
                return parent
        if self.status in (SearchStatus.BUDGET_EXHAUSTED, SearchStatus.INFEASIBLE):
            raise ValueError(f"policy has no committed actions ({self.status.value})")
        return self.branches.get(history, SearchBranch(BranchStatus.UNREACHABLE))

    def action(self, history=()):
        branch = self.branch(history)
        if branch.status is not BranchStatus.COMMITTED:
            raise BranchLookupError(branch.status)
        return branch.action

    def replan_from(self, history, *, max_nodes=100_000):
        """Solve an unexpanded history at its realized probability of one."""
        history = tuple(history)
        if history not in self._frontier:
            raise ValueError("replanning requires the first UNEXPANDED history")
        return self._model._solve(self._frontier[history], self._remaining - len(history),
                                  prune_prob_tol=0.0, max_nodes=max_nodes)


class _Exhausted(Exception):
    pass


class ContingentSearch:
    """A finite controlled hidden-state model with the build_contingent_rollout axes.

    depth counts future readings before the final action; depth=3 chooses
    four actions. All actions have the uniform complete-policy prior of D17.
    """

    def __init__(self, *, d, A, Bs, c, depth, dtype=np.float64):
        if type(depth) is not int or not 0 <= depth <= 6:
            raise ValueError("depth must be an integer from zero to six")
        self.depth = depth
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("dtype must be float32 or float64")
        d, A, Bs, c = map(np.asarray, (d, A, Bs, c))
        if (d.ndim != 1 or not d.size or c.ndim != 1 or not c.size or A.shape != (c.size, d.size)
                or Bs.ndim != 3 or not Bs.shape[0] or Bs.shape[1:] != (d.size, d.size)):
            raise ValueError("expected d[S], A[O,S], Bs[U,S,S], c[O]")

        self.initial, self.sensor, self.transitions, self.goals = rollout_distributions(d, A, Bs, c, dtype)
        self._cost = np.full(c.shape, np.inf)
        positive = self.goals > 0
        self._cost[positive] = -np.log(self.goals[positive])
        self._minimum = float(self._cost.min())
        self._maximum = float(self._cost.max())
        for array in (self.initial, self.sensor, self.transitions, self.goals, self._cost):
            array.flags.writeable = False

    def solve(self, *, prune_prob_tol=0.0, max_nodes=100_000):
        return self._solve(self.initial, self.depth + 1, prune_prob_tol, max_nodes)

    def _solve(self, initial, remaining, prune_prob_tol, max_nodes):
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("max_nodes must be a positive integer")
        if not isfinite(prune_prob_tol) or not 0 <= prune_prob_tol <= 1:
            raise ValueError("prune_prob_tol must be between zero and one")
        threshold = log(prune_prob_tol) if prune_prob_tol > 0 else -inf
        count = dominated = 0

        def visit(belief, horizon, log_reach):
            nonlocal count, dominated
            if log_reach < threshold:
                return _Node(horizon * self._minimum, horizon * self._maximum, None, {}, belief)
            best = None
            for action, transition in enumerate(self.transitions):
                if count == max_nodes:
                    raise _Exhausted
                count += 1
                predicted = transition @ belief
                joint = self.sensor * predicted
                support = (self.sensor > 0) & ((transition > 0) @ (belief > 0))
                if np.any(support & (joint == 0)):
                    raise FloatingPointError("a possible observation/state became numerically unresolved")
                probabilities = joint.sum(axis=1)
                live = np.flatnonzero(probabilities)
                if np.isinf(self._cost[live]).any():
                    continue
                cost = float(probabilities[live] @ self._cost[live])
                lows, highs, children = [cost], [cost], {}
                suffix_mass = np.cumsum(probabilities[live][::-1])[::-1]
                readings = live if horizon > 1 else ()
                for pos, o in enumerate(readings):
                    # Each unvisited descendant pays at least the cheapest event cost.
                    lower = fsum(lows) + suffix_mass[pos] * (horizon - 1) * self._minimum
                    if best is not None and isfinite(best.upper):
                        slack = 32 * np.finfo(float).eps * horizon * max(1., lower, best.upper)
                        if lower > best.upper + slack:
                            dominated += 1
                            break
                    p = probabilities[o]
                    child = visit(joint[o] / p, horizon - 1, log_reach + log(p))
                    if child.lower == inf:
                        break
                    children[int(o)] = child
                    lows.append(p * child.lower)
                    highs.append(p * child.upper)
                else:
                    candidate = _Node(fsum(lows), fsum(highs), action, children)
                    if best is None or candidate.lower < best.lower:
                        best = candidate
            return best if best is not None else _Node(inf, inf, None, {})

        try:
            root = visit(initial, remaining, 0.0)
        except _Exhausted:
            return ContingentSearchResult(SearchStatus.BUDGET_EXHAUSTED, MappingProxyType({}), None,
                                          (remaining * self._minimum, inf), count, dominated, self,
                                          MappingProxyType({}), remaining)
        branches, frontier = {}, {}

        def collect(node, history):
            if node.frontier is not None:
                branches[history] = SearchBranch(BranchStatus.UNEXPANDED)
                frontier[history] = node.frontier
            elif node.action is not None:
                branches[history] = SearchBranch(BranchStatus.COMMITTED, node.action)
                for reading, child in node.children.items():
                    collect(child, (*history, reading))

        collect(root, ())
        status = SearchStatus.PARTIAL if frontier else SearchStatus.OPTIMAL
        if root.lower == inf:
            status = SearchStatus.INFEASIBLE
        return ContingentSearchResult(status, MappingProxyType(branches),
                                      None if frontier else root.upper, (root.lower, root.upper),
                                      count, dominated, self, MappingProxyType(frontier), remaining)
