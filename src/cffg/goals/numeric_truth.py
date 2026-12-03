"""Evaluate shared categorical and scalar predicates under missing observations."""

from collections import defaultdict
from math import inf


def _leaves(regions):
    for region in regions:
        children = getattr(region, "children", ())
        if children:
            yield from _leaves(children)
        else:
            yield region


def category_domains(regions):
    domains = {}
    for atom in _leaves(regions):
        value = getattr(atom, "value", None)
        labels = getattr(value, "labels", None)
        if labels is not None:
            if value.name in domains and domains[value.name] != labels:
                raise ValueError(f"conflicting label maps for logical variable {value.name!r}")
            domains[value.name] = labels
    return domains


def _category_patterns(uses, labels):
    masks = [frozenset(atom.members) for atom in uses]
    for label in labels:
        yield tuple(label in mask for mask in masks)


def scalar_name(atom):
    if getattr(atom, "kind", None) in ("between", "at_least", "at_most", "near"):
        if not isinstance(atom.target, tuple) and getattr(atom.value, "labels", None) is None:
            return getattr(atom.value, "name", None)
    return None


def _scalar_patterns(uses):
    # Odd positions are the cuts themselves. Even positions are the open cells,
    # including the two unbounded tails. Comparison never rounds a cut or midpoint.
    cuts = set()
    for atom in uses:
        if atom.kind == "near":
            cuts.add(atom.target)
        else:
            cuts.update(cut for cut in (atom.lo, atom.hi) if cut not in (-inf, inf))
    position = {cut: 2 * i + 1 for i, cut in enumerate(sorted(cuts))}
    last = 2 * len(cuts)
    ranges = []
    for atom in uses:
        if atom.kind == "near":
            lo = hi = position[atom.target]
        else:
            lo = 0 if atom.lo == -inf else position[atom.lo] + (atom.closed not in ("left", "both"))
            hi = last if atom.hi == inf else position[atom.hi] - (atom.closed not in ("right", "both"))
        ranges.append((lo, hi))
    for cell in range(last + 1):
        yield tuple(lo <= cell <= hi for lo, hi in ranges)


def joint_truth(root, sample, previous):
    """Use one consistent completion per missing categorical or named scalar input."""
    domains = category_domains((root,))

    def evaluate(region, assigned):
        if id(region) in assigned:
            return assigned[id(region)]
        children = getattr(region, "children", ())
        if not children:
            if hasattr(region, "members"):
                name = region.value.name
                if sample.get(name) is None and name in domains:
                    return True if set(domains[name]).issubset(region.members) else None
            return region.truth(sample, previous=previous)
        decisive = region.kind == "any"
        unknown = []
        for child in children:
            result = evaluate(child, assigned)
            if result is None:
                unknown.append(child)
            elif result == decisive:
                return decisive
        if not unknown:
            return not decisive

        groups = defaultdict(list)
        for leaf in _leaves(unknown):
            if id(leaf) in assigned:
                continue
            if hasattr(leaf, "members"):
                name = leaf.value.name
                if name in domains and sample.get(name) is None:
                    groups["category", name].append(leaf)
            else:
                name = scalar_name(leaf)
                if name is not None:
                    raw = leaf.value.sample_values(sample)
                    if raw is None or raw == (None,):
                        groups["scalar", name].append(leaf)
        for (kind, name), uses in groups.items():
            if len(uses) < 2:
                continue
            patterns = (_scalar_patterns(uses) if kind == "scalar"
                        else _category_patterns(uses, domains[name]))
            seen = set()
            answers = set()
            for pattern in patterns:
                if pattern in seen:
                    continue
                seen.add(pattern)
                evidence = dict(zip(map(id, uses), pattern, strict=True))
                answer = evaluate(region, assigned | evidence)
                if answer is None:
                    return None
                answers.add(answer)
                if len(answers) == 2:
                    return None
            return answers.pop()
        return None

    return evaluate(root, {})
