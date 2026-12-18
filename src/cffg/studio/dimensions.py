"""Identify shared variable dimensions through factor roles and tied array axes."""

from collections import defaultdict

from cffg.core.factor_axes import PARAMETER_AXES
from cffg.core.ir import FACTOR_TYPES


_RESIZE_AXES = {
    **{kind: roles for kind, roles in PARAMETER_AXES.items()
       if not any("parents" in axes for axes in roles.values())},
    "recurrence_link": {
        "weights": ("in", "out-1", "drive"),
        "offsets": ("in", "out-1"),
    },
}


def dependencies(template, variable, recipe_axes):
    groups = defaultdict(set)
    blobs = {}
    for factor in template.factors.values():
        if FACTOR_TYPES[factor.type].symmetric_domain:
            groups["factor", factor.name].update(factor.edges.values())
        for role, blob in factor.param_blobs.items():
            spec = _RESIZE_AXES.get(factor.type, {}).get(role)
            if spec is None:
                continue
            dims = []
            for i, r in enumerate(spec):
                edge = factor.edges[r.removesuffix("-1")]
                groups["array", blob, i].add(edge)
                dims.append((edge, int(r.endswith("-1"))))
            blobs[blob] = dims
    for name, axis in recipe_axes.items():
        if name in template.variables:
            groups["recipe", axis].add(name)
    names = {variable}
    while True:
        count = len(names)
        for adjacent in groups.values():
            if names.intersection(adjacent):
                names.update(adjacent)
        if count == len(names):
            return names, blobs
