"""Exact two-pass calibration over elimination bags with sorted axis IDs."""

from itertools import combinations
from math import fsum, prod

import numpy as np


def _eliminate(cards, scopes):
    """Deterministic min-fill. Only scopes, never dense tables, during planning."""
    neighbors = {i: set() for i in range(len(cards))}

    def connect(scope):
        for i, j in combinations(scope, 2):
            neighbors[i].add(j)
            neighbors[j].add(i)

    def cost(i):
        rest = neighbors[i]
        missing = sum(len(rest - neighbors[j]) - 1 for j in rest)
        return missing, cards[i] * prod(cards[j] for j in rest), i

    for scope in scopes:
        connect(scope)
    while neighbors:
        i = min(neighbors, key=cost)
        rest = neighbors.pop(i)
        yield i, tuple(sorted(rest | {i})), tuple(sorted(rest))
        connect(rest)
        for j in rest:
            neighbors[j].remove(i)


def _lift(values, scope, bag):
    return values.reshape(tuple(values.shape[scope.index(i)] if i in scope else 1 for i in bag))


def _reduce(values, bag, scope):
    axes = tuple(i for i, v in enumerate(bag) if v not in scope)
    if values.dtype == bool:
        return np.any(values, axis=axes)
    return np.logaddexp.reduce(values, axis=axes)


def _normalize(values):
    if values.dtype == bool:
        return values
    shifted = values - values.max()
    return shifted - np.logaddexp.reduce(shifted.ravel())


class Junction:
    """Each separator is owned by its child. A scalar root joins independent trees."""

    def __init__(self, cards, scopes):
        self.cards = cards
        plan = list(_eliminate(cards, scopes))
        self.rank = {v: i for i, (v, _, _) in enumerate(plan)}
        self.bags = [b for _, b, _ in plan] + [()]
        self.separators = [s for _, _, s in plan]
        self.children = [[] for _ in self.bags]
        for child, sep in enumerate(self.separators):
            self.children[self.owner(sep)].append(child)
        self.largest = max(self.bags, key=self.size)
        # Count visits at the containing bag, including prefix/suffix products,
        # both directions of each separator and each local factor projection.
        self.work = (sum(self.size(b) * (2 + 4 * len(c)) for b, c in zip(self.bags, self.children, strict=True))
                     + sum(2 * self.size(self.bags[self.owner(s)]) for s in scopes))
        self.storage = (sum(self.size(s) for s in scopes) + 2 * sum(map(self.size, self.separators))
                        + sum(self.size(s) * (4 + len(c)) for s, c in zip(self.bags, self.children, strict=True)))

    def size(self, scope):
        return prod(self.cards[i] for i in scope)

    def owner(self, scope):
        return min((self.rank[i] for i in scope), default=len(self.rank))

    def marginal(self, beliefs, scope):
        i = self.owner(scope)
        return _reduce(beliefs[i], self.bags[i], scope)

    def calibrate(self, tables, *, support=False):
        """Boolean AND/ANY first, then log product/logsumexp on the same tree.

        Keep prefix products for distributing sibling evidence. Dividing a
        posterior by a message would lose exactly the zero support we need.
        """
        combine = np.logical_and if support else np.add
        local = [[] for _ in self.bags]
        for scope, values in tables:
            local[self.owner(scope)].append((scope, np.isfinite(values) if support else values))
        up, prefix, inside, offsets = {}, {}, [], []
        for i, bag in enumerate(self.bags):
            shape = tuple(self.cards[v] for v in bag)
            x = np.ones(shape, bool) if support else np.zeros(shape)
            for scope, values in local[i]:
                # Strip large common log scales before adding smaller evidence.
                if not support:
                    offsets.append(float(values.max()))
                    values = values - offsets[-1]
                x = combine(x, _lift(values, scope, bag))
            for child in self.children[i]:
                prefix[child] = x
                x = combine(x, _lift(up[child], self.separators[child], bag))
            inside.append(x)
            if i < len(self.separators):
                msg = _reduce(x, bag, self.separators[i])
                if not support:
                    offsets.append(float(msg.max()))
                    msg = msg - offsets[-1]
                up[i] = msg

        if support and not inside[-1]:
            return None, None
        log_z = None if support else fsum([*offsets, float(inside[-1])])
        down = {len(self.rank): np.asarray(True if support else 0.)}
        for i in reversed(range(len(self.bags))):
            bag, outside = self.bags[i], down.pop(i)
            inside[i] = _normalize(combine(inside[i], outside))
            for child in reversed(self.children[i]):
                sep = self.separators[child]
                msg = _reduce(combine(prefix.pop(child), outside), bag, sep)
                down[child] = _lift(_normalize(msg), sep, self.bags[child])
                outside = combine(outside, _lift(up.pop(child), sep, bag))
        return inside, log_z
