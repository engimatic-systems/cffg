"""Author categorical sample goals in nats, independently of the inference runtime."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import inf
from operator import index

import numpy as np

from cffg.core.goals import GoalSpec

__all__ = ["CategoricalRule", "lower", "var"]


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
class _Value:
    name: str
    labels: tuple | None

    def allow(self, *, objective=None):
        """Give every outcome zero log penalty."""
        return CategoricalRule(self, objective)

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
class _Region:
    value: _Value
    members: tuple

    def _rule(self, inside, outside, objective):
        entries = tuple((label, inside) for label in self.members)
        return CategoricalRule(self.value, objective, entries, outside)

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
class CategoricalRule:
    """Immutable declaration produced by a value or region scoring method."""

    _value: _Value
    objective: str | None
    _entries: tuple = ()
    _otherwise: int | float = 0
    _ordered: GoalSpec | None = None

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
        """Normalize in stored order, with exact hard exclusions at the requested precision."""
        if self._ordered is not None:
            return self._ordered.probabilities(dtype)
        if self._value.labels is None:
            raise ValueError("standalone probabilities require a complete label map or band coordinates")
        utilities = self._utilities_for_domain(len(self._value.labels))
        return GoalSpec.from_utilities(utilities).probabilities(dtype)


def var(name, *, labels=None):
    """Name a categorical variable. Optional labels map each outcome to its stored index."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("variable name must be a nonempty string")
    return _Value(name, None if labels is None else _ordered_labels(labels))


def lower(template, arrays, *, bindings, goals, dtype=np.float32):
    """Lower named sample goals into a template and its parameter arrays."""
    from cffg.goals.lowering import lower as lower_template

    return lower_template(template, arrays, bindings=bindings, goals=goals, dtype=dtype)
