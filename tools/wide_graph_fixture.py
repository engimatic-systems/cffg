"""Synthetic categorical windows with the Wren model's two shared controls.

The 51-block profile preserves cardinalities, parent wiring, and five
control-dependent transitions. Tables are deterministic synthetic data.
Additional blocks repeat static sensors. No chatbot package or assets are
needed to reconstruct either window.
"""

from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from cffg.core.ir import ConstraintKind, ConstraintSpec, PortRole
from cffg.models.factored import _Graph, _deterministic_product


@dataclass(frozen=True)
class Block:
    card: int
    dynamic: bool = False
    probe: bool = True
    parents: tuple[int, ...] = ()


_CARDS = (9, 3, 5, 16, 5, 3, 4, 10, 9, 3, 3, 3, 3, 5, 3, 3, 3,
          4, 3, 4, 3, 8, 9, 14, 7, 6, 6, 6, 4, 4, 12, 3, 3, 4, 10,
          5, 12, 10, 5, 3, 5, 8, 13, 6, 6, 10, 11, 7, 14, 4, 5)
_DYNAMIC = {*range(13), *range(17, 21), 31, 49}
_PASSIVE = {5, 17, 18, 19, 20, 42}
_PARENTS = {22: (21,), 26: (22,), 41: (21,), 42: (34, 41)}
_RESPONSES = {4: ("move", "class"), 17: ("move", "class"),
              18: ("move", "domain", "before0"), 19: ("move", "class"),
              20: ("move", "before0")}
_SIGNALS = ((4, 5), (5, 3), (19, 4), (18, 3), (17, 4), (20, 3))


def blocks(size=51):
    if size < 51:
        raise ValueError("the reference profile requires at least 51 blocks")
    base = tuple(Block(k, i in _DYNAMIC, i not in _PASSIVE, _PARENTS.get(i, ()))
                 for i, k in enumerate(_CARDS))
    return base + tuple(Block(_CARDS[i % len(_CARDS)])
                        for i in range(size - len(base)))


def edit_sequence(profile):
    """Twenty revisions; each batch adds/removes a block, state, and dependency."""
    for index in (13, 14, 15, 16):
        added = profile + (Block(3, probe=False),)
        changed = list(added)
        changed[index] = replace(changed[index], card=changed[index].card + 1)
        yield added
        yield tuple(changed)
        changed[index] = replace(changed[index], parents=(21,))
        yield tuple(changed)
        changed[index] = replace(changed[index], card=profile[index].card)
        yield tuple(changed[:-1])
        yield profile


def _channel(rows, cols):
    # Positive columns with state-dependent peaks, including unequal domains.
    weights = np.ones((rows, cols))
    weights[np.arange(cols) % rows, np.arange(cols)] += rows
    return weights / weights.sum(axis=0)


def wide_window(profile, *, planning):
    graph = _Graph("wide-plan" if planning else "wide-perception")
    cards = {"move": 8, "probe": 1 + sum(b.probe for b in profile),
             "domain": 7, "class": 4, "before0": profile[0].card}
    cards.update({f"state{i}": b.card for i, b in enumerate(profile)})
    goals = []
    probe_index = 0

    def factor(name, kind, edges, **parameters):
        graph.factor(name, kind, {r: (n, cards[n]) for r, n in edges.items()},
                     param_blobs={r: graph.blob(name + "/" + r, v)
                                  for r, v in parameters.items()})

    def prior(name, net, *, tilted=False):
        weights = np.linspace(1, 2 if tilted else 1, cards[net])
        factor(name, "categorical", {"out": net}, statistic=weights / weights.sum())

    def sensor(name, net, matrix, *, goal):
        cards[name] = len(matrix)
        factor(name, "matrix_cat", {"out": name, "in": net}, matrix=matrix)
        if goal:
            prior(name + "/goal", name, tilted=name.startswith("signal"))
            goals.append(ConstraintSpec(ConstraintKind.P_SUBSTITUTION, name,
                                        (("substituted_role", "out"),)))
        else:
            graph.port(name, name, cards[name], PortRole.DATA)

    @cache
    def product(nets):
        if len(nets) == 1:
            return nets[0]
        left, right = product(nets[:-1]), nets[-1]
        name = "/".join(("joint", *nets))
        cards[name] = cards[left] * cards[right]
        factor(name, "transition_mixture", {"out": name, "in": left, "selector": right},
               matrices=_deterministic_product(cards[left], cards[right], np.float64))
        return name

    for name in ("move", "probe"):
        if planning:
            prior(name + "/habit", name)
        else:
            graph.port(name, name, cards[name], PortRole.DATA)
    for name in ("class", "domain"):
        table = np.eye(cards[name])[:, np.arange(cards["probe"]) % cards[name]]
        factor(name, "matrix_cat", {"out": name, "in": "probe"}, matrix=table)

    for i, block in enumerate(profile):
        if planning and not (block.probe or i in _RESPONSES or i == 0):
            continue
        k, state, before = block.card, f"state{i}", f"before{i}"
        cards[state] = cards[before] = k
        if block.dynamic:
            prior(before + "/prior", before, tilted=True)
            if i in _RESPONSES:
                selector = product(_RESPONSES[i])
                transitions = np.stack([np.roll(_channel(k, k), j % k, axis=0)
                                        for j in range(cards[selector])])
                factor(state, "transition_mixture", {"out": state, "in": before, "selector": selector},
                       matrices=transitions)
            else:
                factor(state, "matrix_cat", {"out": state, "in": before}, matrix=_channel(k, k))
        elif block.parents and not planning:
            parent = product(tuple(f"state{p}" for p in block.parents))
            factor(state, "matrix_cat", {"out": state, "in": parent}, matrix=_channel(k, cards[parent]))
        else:
            prior(state + "/prior", state, tilted=True)
        if not planning and not block.dynamic:
            prior(state + "/evidence", state)
        source = state
        channel = _channel(k + 1, k)
        if block.probe:
            probe_index += 1
            asked = f"asked{i}"
            cards[asked] = 2
            pick = np.zeros((2, cards["probe"]))
            pick[0] = 1
            pick[:, probe_index] = (0, 1)
            factor(asked, "matrix_cat", {"out": asked, "in": "probe"}, matrix=pick)
            source = product((asked, state))
            named = _channel(k, k)
            channel = np.concatenate([np.vstack((np.full(k, 1 - rate), rate * named))
                                      for rate in (0.15, 0.85)], axis=1)
        if block.probe or not planning:
            sensor(f"disclosure{i}", source, channel, goal=planning)
    for i, card in _SIGNALS:
        if not planning or i != 5:
            sensor(f"signal{i}", f"state{i}", _channel(card, profile[i].card), goal=planning)
    template, _ = graph.materialize()
    template.constraints.extend(goals)
    product.cache_clear()
    return template, graph.arrays
