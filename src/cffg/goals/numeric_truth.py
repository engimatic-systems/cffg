"""Evaluate Boolean sample predicates with shared, partially observed categories."""

from collections import defaultdict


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


def joint_truth(root, sample, previous):
    """Cofactor only repeated categorical inputs whose missing values can affect truth."""
    domains = category_domains((root,))

    def evaluate(region, assigned):
        children = getattr(region, "children", ())
        if not children:
            if hasattr(region, "members"):
                name = region.value.name
                if name in assigned:
                    return assigned[name] in region.members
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

        # With independent unknown leaves, the three-valued result is exact.
        # Raw numeric inputs have no declared finite set of completions.
        atoms = defaultdict(list)
        numeric = set()
        for leaf in _leaves(unknown):
            if hasattr(leaf, "members"):
                name = leaf.value.name
                if name in domains and name not in assigned and sample.get(name) is None:
                    atoms[name].append(leaf)
            else:
                numeric.update(leaf.names)
        for name, uses in atoms.items():
            if len(uses) < 2 or name in numeric:
                continue
            # Different labels with the same membership pattern give identical branches.
            masks = tuple(frozenset(atom.members) for atom in uses)
            seen = set()
            answers = set()
            for label in domains[name]:
                signature = tuple(label in mask for mask in masks)
                if signature in seen:
                    continue
                seen.add(signature)
                answer = evaluate(region, {**assigned, name: label})
                if answer is None:
                    return None
                answers.add(answer)
                if len(answers) == 2:
                    return None
            return answers.pop()
        return None

    return evaluate(root, {})
