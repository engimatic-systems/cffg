"""Sample values, affine arithmetic and linear maps for graph lowering."""

from dataclasses import dataclass
from fractions import Fraction
from math import inf
from operator import index

import numpy as np


def number(value, name, *, infinite=False):
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (float, int) or value != value or (not infinite and abs(value) == inf):
        raise ValueError(f"{name} requires a real {'number' if infinite else 'finite number'}")
    return value


def components(value, name, *, missing=False):
    raw = np.asarray(value, dtype=object)
    if raw.ndim > 1 or raw.size == 0:
        raise ValueError(f"{name} requires a scalar or nonempty vector")
    return tuple(None if missing and item is None else number(item, name) for item in raw.flat)


def nonnegative_index(i):
    if isinstance(i, (bool, np.bool_)):
        raise ValueError("coordinate indices must be nonnegative integers")
    try:
        i = index(i)
    except TypeError as exc:
        raise ValueError("coordinate indices must be nonnegative integers") from exc
    if i < 0:
        raise ValueError("coordinate indices must be nonnegative integers")
    return i


def exact(value):
    """Keep affine sums exact before subtraction of a potentially large origin."""
    if isinstance(value, float):
        return int(value) if value.is_integer() else Fraction(value)
    return value


def _load(sample):
    def read(name):
        raw = sample.get(name)
        if raw is None:
            return None
        return tuple(exact(v) for v in components(raw, name, missing=True))
    return read


@dataclass
class _Linear:
    """One affine coordinate with only its nonzero input coefficients."""
    terms: dict
    offset: int | float = 0

    def __mul__(self, scale):
        return _Linear({k: v * scale for k, v in self.terms.items()}, self.offset * scale)

    def __add__(self, other):
        if not isinstance(other, _Linear):
            return _Linear(self.terms, self.offset + other)
        terms = dict(self.terms)
        for k, v in other.terms.items():
            terms[k] = terms.get(k, 0) + v
        return _Linear(terms, self.offset + other.offset)

    __radd__ = __add__


class ValueOps:
    __slots__ = ()
    __array_priority__ = 1000

    def __getitem__(self, coordinate):
        return _Expression("index", (self,), nonnegative_index(coordinate))

    def __add__(self, other):
        return _Expression("add", (self, _operand(other)))

    __radd__ = __add__

    def __sub__(self, other):
        return self + -_operand(other)

    def __rsub__(self, other):
        return _operand(other) + -self

    def __mul__(self, scale):
        return _Expression("scale", (self,), number(scale, "affine multiplier"))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def delta(self):
        """Difference from the immediately preceding sample of this expression."""
        if self.requires_previous:
            raise ValueError("a second delta requires more than one previous sample")
        return _Expression("delta", (self,))

    @property
    def requires_previous(self):
        return False

    def near(self, target):
        from .numeric import point
        return point(self, target)

    def between(self, lo, hi, *, closed="left"):
        from .numeric import interval
        return interval(self, lo, hi, closed=closed)

    def at_least(self, bound):
        from .numeric import interval
        return interval(self, bound, inf, kind="at_least", closed="left")

    def at_most(self, bound):
        from .numeric import interval
        return interval(self, -inf, bound, kind="at_most", closed="right")

    def allow(self, *, objective=None):
        from .numeric import NumericRegion
        return NumericRegion("whole", value=self).allow(objective=objective)

    def minimize(self, *, nats_per_unit, objective=None):
        from .numeric import direct
        return direct(self, "minimize", nats_per_unit, objective)

    def maximize(self, *, nats_per_unit, objective=None):
        from .numeric import direct
        return direct(self, "maximize", nats_per_unit, objective)

    def sample_values(self, sample, *, previous=None):
        """Evaluate in coordinate order. Missing coordinates or history remain unknown."""
        return self._evaluate(_load(sample), None if previous is None else _load(previous))

    def affine(self, dimensions, *, exact=False):
        """Return ordered output rows as a matrix per variable and a separate offset."""
        sizes = {name: nonnegative_index(dimensions[name]) for name in self.names if name in dimensions}
        if any(sizes.get(name, 0) == 0 for name in self.names):
            raise ValueError("provide a positive dimension for each affine input")
        def load(name):
            return tuple(_Linear({(name, i): 1}) for i in range(sizes[name]))
        rows = self._evaluate(load, None)
        if rows is None or any(row is None for row in rows):
            raise ValueError("delta requires a previous sample and has no single-slice affine map")
        dtype = object if exact else np.float64
        matrices = {name: np.zeros((len(rows), d), dtype=dtype) for name, d in sizes.items()}
        offset = np.empty(len(rows), dtype=dtype)
        for i, row in enumerate(rows):
            if isinstance(row, _Linear):
                offset[i] = row.offset
                for (name, j), weight in row.terms.items():
                    matrices[name][i, j] = weight
            else:
                offset[i] = row
        if not exact and not all(np.isfinite(a).all() for a in (*matrices.values(), offset)):
            raise ValueError("affine coefficients exceed float64 range")
        return matrices, offset


def _operand(value):
    return value if isinstance(value, ValueOps) else _Expression("constant", (), number(value, "affine constant"))


def _add(left, right):
    if len(left) != len(right):
        raise ValueError("added quantities must have matching dimensions")
    return tuple(None if a is None or b is None else a + b for a, b in zip(left, right, strict=True))


@dataclass(frozen=True, slots=True)
class _Expression(ValueOps):
    kind: str
    inputs: tuple
    parameter: int | float | None = None

    @property
    def names(self):
        return tuple(dict.fromkeys(name for value in self.inputs for name in value.names))

    @property
    def requires_previous(self):
        return self.kind == "delta" or any(v.requires_previous for v in self.inputs)

    def _evaluate(self, load, previous):
        if self.kind == "constant":
            return (exact(self.parameter),)
        if self.kind == "delta":
            if previous is None:
                return None
            now = self.inputs[0]._evaluate(load, previous)
            old = self.inputs[0]._evaluate(previous, None)
            if now is None or old is None:
                return None
            return _add(now, tuple(None if v is None else -v for v in old))
        args = [value._evaluate(load, previous) for value in self.inputs]
        if self.kind == "vector":
            if any(a is not None and len(a) != 1 for a in args):
                raise ValueError("vector stacks scalar values")
            return tuple(None if a is None else a[0] for a in args)
        if any(a is None for a in args):
            return None
        if self.kind == "add":
            return _add(*args)
        if self.kind == "scale":
            scale = exact(self.parameter)
            return tuple(None if v is None else v * scale for v in args[0])
        if self.parameter >= len(args[0]):
            raise ValueError("coordinate index outside the bound dimension")
        return (args[0][self.parameter],)


def vector(*values):
    """Stack scalar sample values in the given order."""
    if not values or any(not isinstance(v, ValueOps) for v in values):
        raise ValueError("vector requires one or more scalar sample values")
    return _Expression("vector", values)
