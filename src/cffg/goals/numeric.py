"""Truth and log weights of numeric sample goals, before graph normalization."""

from dataclasses import dataclass, field
from math import hypot, inf, isfinite

import numpy as np

from .numeric_truth import category_domains, joint_truth, scalar_name
from .numeric_units import validate_numeric_units
from .numeric_values import components, exact, number
from .timing import SampleRegionTiming, SampleRuleTiming


def _objective(value):
    if value is not None and (not isinstance(value, str) or value not in ("gfe", "bfe")):
        raise ValueError("objective must be None, 'bfe', or 'gfe'")


def _scale(value):
    value = number(value, "scale")
    if value <= 0:
        raise ValueError("a scale must be positive")
    return value


def _cost(value):
    value = number(value, "fixed cost")
    if value < 0:
        raise ValueError("a cost must be nonnegative")
    return value


def _scalar(values):
    if values is None:
        return None
    if len(values) != 1:
        raise ValueError("a scalar goal requires one coordinate")
    return values[0]


def point(value, target):
    coords = components(target, "point target")
    target = coords[0] if np.ndim(target) == 0 else coords
    return NumericRegion("near", value=value, target=target)


def interval(value, lo, hi, *, closed, kind="between"):
    lo = number(lo, "lower bound", infinite=True)
    hi = number(hi, "upper bound", infinite=True)
    if closed not in ("left", "right", "both", "neither"):
        raise ValueError("closed must be 'left', 'right', 'both', or 'neither'")
    if lo > hi or lo == inf or hi == -inf or (lo == hi and closed != "both"):
        raise ValueError("empty interval")
    return NumericRegion(kind, value=value, lo=lo, hi=hi, closed=closed)


def _combine(kind, regions):
    from .authoring import _Region

    if not regions or not all(isinstance(r, (NumericRegion, _Region)) for r in regions):
        raise ValueError("combine one or more sample regions of the same scope")
    category_domains(regions)
    return NumericRegion(kind, children=regions)


def any_of(*regions):
    """Take the union of the supplied sample regions."""
    return _combine("any", regions)


def all_of(*regions):
    """Require simultaneous membership in the supplied sample regions."""
    return _combine("all", regions)


@dataclass(frozen=True, slots=True)
class NumericRegion(SampleRegionTiming):
    kind: str
    value: object | None = None
    target: tuple | int | float | None = None
    lo: int | float | None = None
    hi: int | float | None = None
    closed: str | None = None
    children: tuple = ()

    @property
    def names(self):
        if self.value is not None:
            return self.value.names
        return tuple(dict.fromkeys(name for child in self.children for name in child.names))

    def _point_differences(self, values):
        target = self.target if isinstance(self.target, tuple) else (self.target,)
        if len(values) != len(target):
            raise ValueError("sample and point target dimensions differ")
        return tuple(None if v is None else v - exact(t) for v, t in zip(values, target, strict=True))

    def truth(self, sample, *, previous=None):
        """Resolve truth with three-valued Boolean operations on available readings.

        Repeated finite categorical inputs share one completion across all terms.
        Named scalar bands and points share exact endpoints and open cells.
        Coupled affine or historical terms can remain unknown.
        """
        if self.children:
            return joint_truth(self, sample, previous)
        if self.kind == "whole":
            if hasattr(self.value, "read"):
                self.value.read(sample)
            else:
                self.value.sample_values(sample, previous=previous)
            return True
        values = self.value.sample_values(sample, previous=previous)
        if self.kind == "near":
            if values is None:
                return None
            d = self._point_differences(values)
            if any(v is not None and v != 0 for v in d):
                return False
            return None if None in d else True
        x = _scalar(values)
        if x is None:
            return True if self.lo == -inf and self.hi == inf and scalar_name(self) is not None else None
        lower = x > self.lo or (x == self.lo and self.closed in ("left", "both"))
        upper = x < self.hi or (x == self.hi and self.closed in ("right", "both"))
        return lower and upper

    def _distance_value(self):
        if self.kind in ("near", "between", "at_least", "at_most"):
            return self.value
        if self.kind == "any":
            values = []
            for child in self.children:
                if not isinstance(child, NumericRegion) or isinstance(child.target, tuple):
                    break
                values.append(child._distance_value())
            else:
                if all(v == values[0] for v in values):
                    return values[0]
        raise ValueError("distance requires a point, scalar band or a union on the same scalar")

    def _distances(self, values):
        if self.kind == "any":
            return tuple(d for c in self.children for d in c._distances(values))
        if self.kind == "near":
            differences = self._point_differences(values)
            if len(differences) == 1:
                return differences
            return (hypot(*differences),)
        x = _scalar(values)
        if x < self.lo:
            return (x - exact(self.lo),)
        if x > self.hi:
            return (x - exact(self.hi),)
        return (0,)

    def allow(self, *, objective=None):
        return NumericRule("allow", objective=objective, region=self)

    def penalize(self, *, nats, objective=None):
        return NumericRule("penalize", _cost(nats), objective, region=self)

    def prefer(self, *, sd=None, cov=None, loss=None, nats_per_unit=None, miss_cost=None,
               objective=None):
        linear = loss is not None or nats_per_unit is not None
        if sum((sd is not None, cov is not None, linear, miss_cost is not None)) != 1:
            raise ValueError("choose exactly one preference form")
        if miss_cost is not None:
            return NumericRule("miss", _cost(miss_cost), objective, region=self)
        self._distance_value()
        if linear:
            if loss != "linear" or nats_per_unit is None:
                raise ValueError("linear distance requires loss='linear' and nats_per_unit")
            return NumericRule("linear_distance", _scale(nats_per_unit), objective, region=self)
        if cov is not None:
            if self.kind != "near" or not isinstance(self.target, tuple):
                raise ValueError("covariance requires a vector point target")
            matrix, cholesky = _covariance(cov, len(self.target))
            return NumericRule("mahalanobis", matrix, objective, region=self, _cholesky=cholesky)
        if np.ndim(sd) == 0:
            return NumericRule("quadratic", _scale(sd), objective, region=self)
        scales = tuple(_scale(item) for item in components(sd, "asymmetric scales"))
        if len(scales) != 2 or isinstance(self.target, tuple):
            raise ValueError("asymmetric sd requires (below, above) for a scalar region")
        return NumericRule("asymmetric", scales, objective, region=self)


def _covariance(cov, dim):
    source = np.asarray(cov)
    if source.dtype.kind not in "fiu" or source.shape != (dim, dim):
        raise ValueError("covariance must be a real square matrix matching the target")
    matrix = np.asarray(source, dtype=np.float64)
    if not np.all(np.isfinite(matrix)) or not np.array_equal(matrix, matrix.T):
        raise ValueError("covariance must be finite and symmetric")
    if np.any(matrix.diagonal() <= 0):
        raise ValueError("covariance must be positive definite")
    deviations = np.sqrt(matrix.diagonal())
    with np.errstate(over="ignore", invalid="ignore"):
        correlation = matrix / deviations[:, None] / deviations[None, :]
    if not np.isfinite(correlation).all() or np.any(abs(correlation) > 1 + dim * np.finfo(float).eps):
        raise ValueError("covariance must be positive definite")
    eps = np.finfo(source.dtype if source.dtype.kind == "f" else float).eps
    if np.linalg.eigvalsh(correlation)[0] <= dim * eps:
        raise ValueError("covariance must be positive definite at its input precision")
    factor = np.linalg.cholesky(correlation)
    return tuple(map(tuple, matrix.tolist())), tuple(map(tuple, factor.tolist()))


def direct(value, kind, scale, objective):
    return NumericRule(kind, _scale(scale), objective, value=value)


@dataclass(frozen=True, slots=True)
class NumericRule(SampleRuleTiming):
    """A sample log weight in nats; the graph lowering owns its normalizer."""
    kind: str
    parameter: object = None
    objective: str | None = None
    region: NumericRegion | None = None
    value: object | None = None
    _cholesky: tuple = field(default=(), repr=False)

    def __post_init__(self):
        _objective(self.objective)

    @property
    def names(self):
        return self.region.names if self.region is not None else self.value.names

    @property
    def truth_scores(self):
        if self.kind == "allow":
            return (0, -inf)
        if self.kind == "miss":
            return (0, -self.parameter)
        if self.kind == "penalize":
            return (-self.parameter, 0)
        return None

    def log_weight(self, sample, *, previous=None):
        """Evaluate the relative log weight. Unknown measurements yield None."""
        scores = self.truth_scores
        if scores is not None:
            outcome = self.region.truth(sample, previous=previous)
            if outcome is None:
                return scores[0] if scores[0] == scores[1] else None
            return scores[0 if outcome else 1]
        expr = self.region._distance_value() if self.region is not None else self.value
        values = expr.sample_values(sample, previous=previous)
        if values is None or None in values:
            return None
        if self.kind in ("maximize", "minimize"):
            result = _scalar(values) * exact(self.parameter)
            result = result if self.kind == "maximize" else -result
        elif self.region.kind == "near" and isinstance(self.region.target, tuple):
            diff = self.region._point_differences(values)
            if self.kind == "linear_distance":
                return -_finite(hypot(*(d * exact(self.parameter) for d in diff)))
            if self.kind == "mahalanobis":
                scales = np.sqrt(np.diag(self.parameter)).tolist()
                # Divide before converting a difference of opposite, large coordinates.
                scaled = [float(d / exact(s)) for d, s in zip(diff, scales, strict=True)]
                norm = hypot(*np.linalg.solve(self._cholesky, scaled))
            else:
                norm = hypot(*(d / exact(self.parameter) for d in diff))
            result = (-0.5 * norm) * norm
        else:
            distances = self.region._distances(values)
            distance = min(map(abs, distances))
            if self.kind == "linear_distance":
                result = -distance * exact(self.parameter)
            else:
                scale = self.parameter
                if self.kind == "asymmetric":
                    # Equidistant boundaries use the least costly nearest point.
                    scale = max(scale[int(d > 0)] for d in distances if abs(d) == distance)
                z = distance / exact(scale)
                result = (-0.5 * z) * z
        return _finite(result)


def _finite(value):
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("finite goal log weight exceeds float64 range") from error
    if not isfinite(result):
        raise ValueError("finite goal log weight exceeds float64 range")
    return result
