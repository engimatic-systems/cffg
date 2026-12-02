"""Check affine arithmetic against the units supplied at binding time."""

from collections.abc import Mapping

from .numeric_values import _Expression, nonnegative_index


def _compatible(left, right):
    if left is not None and right is not None and left != right:
        raise ValueError(f"incompatible units {left!r} and {right!r}")
    return left if left is not None else right


def _units(field, name):
    dim = field.get("dim")
    if dim is not None:
        dim = nonnegative_index(dim)
        if dim == 0:
            raise ValueError(f"binding {name!r}: dim must be positive")
    declared = field.get("units")
    if isinstance(declared, (list, tuple)):
        if not declared or (dim is not None and len(declared) != dim):
            raise ValueError(f"binding {name!r}: unit count differs from the domain dimension")
        if not all(isinstance(unit, str) and unit.strip() for unit in declared):
            raise ValueError(f"binding {name!r}: units must be nonempty strings")
        return tuple(declared)
    if declared is not None and not (isinstance(declared, str) and declared.strip()):
        raise ValueError(f"binding {name!r}: units must be a string or a sequence of strings")
    # A homogeneous field can have a still-unresolved dimension.
    return declared if dim is None else (declared,) * dim


def _expression_units(value, fields):
    if not isinstance(value, _Expression):
        return _units(fields.get(value.name, {}), value.name)
    if value.kind == "constant":
        return (None,)
    inputs = [_expression_units(v, fields) for v in value.inputs]
    first = inputs[0]
    if value.kind in ("scale", "delta"):
        return first
    if value.kind == "index":
        if isinstance(first, tuple):
            if value.parameter >= len(first):
                raise ValueError("coordinate index outside the bound dimension")
            return (first[value.parameter],)
        return (first,)
    if value.kind == "vector":
        if any(isinstance(u, tuple) and len(u) != 1 for u in inputs):
            raise ValueError("vector stacks scalar values")
        return tuple(u[0] if isinstance(u, tuple) else u for u in inputs)
    left, right = inputs
    if not isinstance(left, tuple) and not isinstance(right, tuple):
        return _compatible(left, right)
    if not isinstance(left, tuple):
        left = (left,) * len(right)
    if not isinstance(right, tuple):
        right = (right,) * len(left)
    if len(left) != len(right):
        raise ValueError("added quantities must have matching dimensions")
    return tuple(_compatible(a, b) for a, b in zip(left, right, strict=True))


def validate_numeric_units(rule, fields):
    """Check known units without assuming a unit for an unspecified measurement."""
    from .numeric import NumericRegion, NumericRule
    from .timing import TimedGoal

    if not isinstance(fields, Mapping):
        raise TypeError("fields must map logical names to binding metadata")
    if isinstance(rule, TimedGoal):
        source = rule.count.region if rule.count is not None else rule.rule
        validate_numeric_units(source, fields)
    elif isinstance(rule, NumericRule):
        if rule.region is None:
            _expression_units(rule.value, fields)
        else:
            validate_numeric_units(rule.region, fields)
            if rule.kind in ("quadratic", "linear_distance"):
                units = _expression_units(rule.region._distance_value(), fields)
                if isinstance(units, tuple):
                    common = None
                    for unit in units:
                        common = _compatible(common, unit)
    elif isinstance(rule, NumericRegion):
        if rule.value is not None:
            _expression_units(rule.value, fields)
        for child in rule.children:
            validate_numeric_units(child, fields)
