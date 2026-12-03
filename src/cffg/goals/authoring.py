"""Author categorical sample goals in nats, independently of the inference runtime."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import inf
from operator import index

import numpy as np

from cffg.core.goals import GoalSpec
from .numeric import NumericRegion, NumericRule
from .numeric_values import ValueOps
from .timing import SampleRegionTiming, SampleRuleTiming

def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def _ordered_labels(labels):
    if not isinstance(labels, Mapping) or not labels:
        raise ValueError("labels must be a nonempty mapping from labels to stored indices")
    missing = object()
    ordered = [missing] * len(labels)
    for label, stored in labels.items():
        i = _integer(stored, "label index")
        if not 0 <= i < len(labels) or ordered[i] is not missing:
            raise ValueError("labels must cover each stored index exactly once")
        ordered[i] = label
    return tuple(ordered)


def _utility(value):
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (int, float) or not value < inf:
        raise ValueError("utilities must be finite numbers or negative infinity")
    return value


def _cost(value):
    value = _utility(value)
    if value < 0:
        raise ValueError("a cost must be finite and nonnegative")
    return value


@dataclass(frozen=True, slots=True)
class _Value(ValueOps):
    name: str
    labels: tuple | None

    def allow(self, *, objective=None):
        """Give every outcome zero log penalty."""
        return CategoricalRule(self, objective, region=NumericRegion("whole", value=self),
                               truth_scores=(0, -inf))

    @property
    def names(self):
        return (self.name,)

    def read(self, sample):
        reading = sample.get(self.name)
        if reading is not None and self.labels is not None and reading not in self.labels:
            raise ValueError(f"unknown label {reading!r} for {self.name!r}")
        return reading

    def _evaluate(self, load, previous):
        if self.labels is not None:
            raise ValueError(f"categorical variable {self.name!r} has no numeric coordinates")
        return load(self.name)

    def one_of(self, members):
        """Select a nonempty set of labels, or integer indices for an unlabeled variable."""
        if isinstance(members, (str, bytes)):
            raise ValueError("one_of needs a collection of labels")
        try:
            members = tuple(dict.fromkeys(members))
        except TypeError as error:
            raise ValueError("one_of needs an iterable of hashable labels") from error
        if not members:
            raise ValueError("one_of needs at least one member")
        if self.labels is not None:
            unknown = set(members).difference(self.labels)
            if unknown:
                raise ValueError(f"unknown label {next(iter(unknown))!r} for {self.name!r}")
        return _Region(self, members)

    def prefer_values(self, utilities, *, otherwise, objective=None):
        """Set log weights for individual labels and a default for the rest."""
        if not isinstance(utilities, Mapping):
            raise ValueError("utilities must map labels to log weights")
        entries = tuple((label, _utility(value)) for label, value in utilities.items())
        return CategoricalRule(self, objective, entries, _utility(otherwise))

    def prefer_bands(self, values, *, cuts, utilities, objective=None):
        """Score coordinates in stored index order. A cut belongs to the upper band."""
        ordered = GoalSpec.from_bands(values, cuts=cuts, utilities=utilities)
        return CategoricalRule(self, objective, _ordered=ordered)


@dataclass(frozen=True, slots=True)
class _Region(SampleRegionTiming):
    value: _Value
    members: tuple

    @property
    def names(self):
        return (self.value.name,)

    def truth(self, sample, *, previous=None):
        reading = self.value.read(sample)
        if reading is None:
            return True if self.value.labels is not None and len(self.members) == len(self.value.labels) else None
        return reading in self.members

    def _rule(self, inside, outside, objective):
        entries = tuple((label, inside) for label in self.members)
        return CategoricalRule(self.value, objective, entries, outside, region=self,
                               truth_scores=(inside, outside))

    def allow(self, *, objective=None):
        """Admit exactly the listed outcomes."""
        return self._rule(0, -inf, objective)

    def prefer(self, *, miss_cost, objective=None):
        """Charge a fixed cost for an outcome outside this region."""
        return self._rule(0, -_cost(miss_cost), objective)

    def penalize(self, *, nats, objective=None):
        """Charge a fixed cost for an outcome inside this region."""
        return self._rule(-_cost(nats), 0, objective)


@dataclass(frozen=True, slots=True)
class CategoricalRule(SampleRuleTiming):
    """Immutable declaration produced by a value or region scoring method."""

    _value: _Value
    objective: str | None
    _entries: tuple = ()
    _otherwise: int | float = 0
    _ordered: GoalSpec | None = None
    region: object | None = None
    truth_scores: tuple | None = None

    def __post_init__(self):
        if self.objective is not None and (
            not isinstance(self.objective, str) or self.objective not in ("bfe", "gfe")
        ):
            raise ValueError("objective must be None, 'bfe', or 'gfe'")
        if self._value.labels is not None:
            self._utilities_for_domain(len(self._value.labels))
        elif self._otherwise == -inf and all(value == -inf for _, value in self._entries):
            raise ValueError("a goal needs at least one finite utility")

    @property
    def name(self):
        """Logical variable name used by the template binding."""
        return self._value.name

    @property
    def names(self):
        return (self.name,)

    def log_weight(self, sample, *, previous=None):
        """Score a logical label, or its stored index when no label map is declared."""
        if self.region is not None:
            member = self.region.truth(sample, previous=previous)
            if member is None:
                yes, no = self.truth_scores
                return yes if yes == no else None
            return self.truth_scores[0 if member else 1]
        reading = self._value.read(sample)
        if reading is None:
            if self._ordered is not None:
                weights = self._ordered.utilities
            elif self._value.labels is not None:
                weights = self._utilities_for_domain(len(self._value.labels))
            else:
                weights = (self._otherwise, *(u for _, u in self._entries))
            return weights[0] if all(u == weights[0] for u in weights) else None
        if self._ordered is not None:
            i = (_integer(reading, "outcome index") if self._value.labels is None
                 else self._value.labels.index(reading))
            if not 0 <= i < len(self._ordered.utilities):
                raise ValueError(f"outcome index {i} is out of range for {self.name!r}")
            return self._ordered.utilities[i]
        return dict(self._entries).get(reading, self._otherwise)

    def _utilities_for_domain(self, cardinality, *, labels=None):
        """Resolve original utilities in stored order, preserving exact integer differences."""
        width = _integer(cardinality, "cardinality")
        if width < 1:
            raise ValueError("cardinality must be positive")
        ordered_labels = self._value.labels
        if labels is not None:
            bound = _ordered_labels(labels)
            if ordered_labels is not None and ordered_labels != bound:
                raise ValueError(f"authored and bound label maps disagree for {self.name!r}")
            ordered_labels = bound
        if ordered_labels is not None and len(ordered_labels) != width:
            raise ValueError("label count differs from the variable cardinality")
        if self._ordered is not None:
            if len(self._ordered.utilities) != width:
                raise ValueError("coordinate count differs from the variable cardinality")
            return self._ordered.utilities

        positions = None if ordered_labels is None else {
            label: i for i, label in enumerate(ordered_labels)
        }
        values = [self._otherwise] * width
        for label, utility in self._entries:
            if positions is None:
                i = _integer(label, "outcome index without a label map")
                if not 0 <= i < width:
                    raise ValueError(f"outcome index {i} is out of range for {self.name!r}")
            else:
                try:
                    i = positions[label]
                except KeyError as error:
                    raise ValueError(f"unknown label {label!r} for {self.name!r}") from error
            values[i] = utility
        if all(value == -inf for value in values):
            raise ValueError("a goal needs at least one finite utility")
        return tuple(values)

    def probabilities(self, *, dtype="float32"):
        """Return normalized preference weights in stored label order, preserving exclusions."""
        if self._ordered is not None:
            return self._ordered.probabilities(dtype)
        if self._value.labels is None:
            raise ValueError("standalone probabilities require a complete label map or band coordinates")
        utilities = self._utilities_for_domain(len(self._value.labels))
        return GoalSpec.from_utilities(utilities).probabilities(dtype)


def var(name, *, labels=None):
    """Name a sample variable. Optional categorical labels map outcomes to stored indices."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("variable name must be a nonempty string")
    return _Value(name, None if labels is None else _ordered_labels(labels))


def specialize_domains(declaration, fields, domains=None):
    """Resolve measured categorical labels once for scoring and shared missing values."""
    from .timing import TimedGoal

    def bound(value, members=()):
        field = fields.get(value.name, {})
        domain = (domains or {}).get(value.name)
        size = domain[1] if domain and domain[0] == "discrete" else field.get("cardinality")
        mapping = field.get("labels")
        labels = value.labels
        if mapping is not None:
            ordered = _ordered_labels(mapping)
            if labels is not None and labels != ordered:
                raise ValueError(f"authored and bound label maps disagree for {value.name!r}")
            labels = ordered
        if size is not None:
            size = _integer(size, "cardinality")
            if size <= 0 or (labels is not None and len(labels) != size):
                raise ValueError(f"invalid bound cardinality for {value.name!r}")
            if labels is None:
                for member in members:
                    if not 0 <= _integer(member, "outcome index") < size:
                        raise ValueError(f"outcome index out of range for {value.name!r}")
                labels = tuple(range(size))
        return value if labels is value.labels else replace(value, labels=labels)

    def specialize(item):
        if isinstance(item, TimedGoal):
            if item.count is not None:
                count = replace(item.count, region=specialize(item.count.region))
                return replace(item, count=count)
            return replace(item, rule=specialize(item.rule))
        if isinstance(item, CategoricalRule):
            value = bound(item._value, (name for name, _ in item._entries))
            region = specialize(item.region) if item.region is not None else None
            return replace(item, _value=value, region=region)
        if isinstance(item, _Region):
            return bound(item.value, item.members).one_of(item.members)
        if isinstance(item, NumericRegion):
            if item.children:
                children = tuple(specialize(c) for c in item.children)
                from .numeric_truth import category_domains
                category_domains(children)
                return replace(item, children=children)
            if item.kind == "whole" and isinstance(item.value, _Value):
                return replace(item, value=bound(item.value))
        if isinstance(item, NumericRule) and item.region is not None:
            return replace(item, region=specialize(item.region))
        return item

    return specialize(declaration)
