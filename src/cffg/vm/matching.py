"""Polynomial bipartite matching for support and exact tree traceback."""

from collections import defaultdict
from math import lcm

import jax
import jax.numpy as jnp


@jax.jit
def has_injection(support):
    """Grow a matching one row at a time by alternating-path searches."""
    n, k = support.shape

    def insert(i, assigned):
        occupied = jnp.zeros(k + 1, bool).at[assigned + 1].set(True)[1:]

        def search(args):
            _, active, parent = args
            paths = active[:, None] & support
            fresh = paths.any(axis=0) & (parent == -1)
            parent = jnp.where(fresh, jnp.argmax(paths, axis=0).astype(jnp.int32), parent)
            free = fresh & ~occupied
            end = jnp.where(free.any(), jnp.argmax(free).astype(jnp.int32), -1)
            return end, (assigned >= 0) & fresh[assigned], parent

        end, _, parent = jax.lax.while_loop(
            lambda args: (args[0] < 0) & args[1].any(), search,
            (jnp.int32(-1), jnp.arange(n) == i, jnp.full(k, -1, jnp.int32)),
        )

        def augment(args):
            column, matching = args
            row = parent[column]
            return matching[row], matching.at[row].set(column)

        return jax.lax.while_loop(lambda args: args[0] >= 0, augment, (end, assigned))[1]

    result = jax.lax.fori_loop(0, n, insert, jnp.full(n, -1, jnp.int32))
    return (result >= 0).all()


def _minimum(costs):
    """Sparse rectangular Hungarian search. Missing arcs have infinite cost."""
    row_price = [0] * len(costs)
    col_price = defaultdict(int)
    owner = {}
    for root in range(len(costs)):
        # A dummy column starts the alternating tree at the new row.
        owner[None] = root
        column = None
        seen, slack, parent = set(), {}, {}
        while column in owner:
            seen.add(column)
            i = owner[column]
            for j, weight in costs[i].items():
                if j in seen:
                    continue
                reduced = weight - row_price[i] - col_price[j]
                if j not in slack or reduced < slack[j]:
                    slack[j], parent[j] = reduced, column
            if not slack:
                return None
            column = min(slack, key=slack.get)
            change = slack.pop(column)
            for j in seen:
                row_price[owner[j]] += change
                col_price[j] -= change
            for j in slack:
                slack[j] -= change
        while column is not None:
            previous = parent[column]
            owner[column] = owner[previous]
            column = previous
    labels = [None] * len(costs)
    del owner[None]
    for label, i in owner.items():
        labels[i] = label
    return tuple(labels)


def conditional_assignments(terms, parent):
    """Cheapest injection for each parent label, preserving exact lexicographic ties."""
    if not all(terms):
        return {}
    # One unit of scaled cost dominates the whole label tuple in this radix.
    radix = 1 + max(max(row) for row in terms)
    scale = lcm(*(v.denominator for row in terms for v in row.values()))
    stride = radix ** len(terms)
    costs = [
        {j: int(weight * scale) * stride + j * radix**(len(terms) - i - 1)
         for j, weight in row.items()}
        for i, row in enumerate(terms)
    ]
    result = {}
    for key in (terms[parent] if parent is not None else (None,)):
        rows = costs.copy()
        if parent is not None:
            rows[parent] = {key: costs[parent][key]}
        labels = _minimum(rows)
        if labels is not None:
            total = sum(row[v] for row, v in zip(terms, labels, strict=True))
            result[key] = total, labels
    return result
